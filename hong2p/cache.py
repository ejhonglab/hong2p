"""Caches that can be read without Python (or with other versions of it, pandas, etc).

Pickles of pandas / xarray objects can often only be loaded with library versions close
to those that wrote them. `write_cache` writes the usual pickle, and the same data
alongside it in a format that does not have that problem:

- DataFrame / DataArray: netCDF4 (`<name>.nc`, which is also valid HDF5). The values are
  in the variable `data`, with one variable per index level / coordinate.
- anything JSON can represent (e.g. dict of parameters): JSON (`<name>.json`)

`read_cache` prefers the latter, and converts pickles that do not have one yet.

This module only imports numpy, pandas, xarray and netCDF4 (and nothing else from
hong2p), so that it can also be run in a minimal environment with old versions of them,
to convert pickles current versions can not load. See `old_pickle_instructions`.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import pickle
import sys
from typing import Any, Dict, List, Optional, Tuple, Union
import warnings

import numpy as np
import pandas as pd


format_name: str = 'hong2p-cache'
format_version: int = 1

# portable files are considered current if no more than this much older than the pickle
# (modification times can be rounded when copied between filesystems)
mtime_tolerance_s: float = 2.0

# minimal environment that can load pickles from my old Python 3.8 environment
old_python: str = '3.8'
old_requirements: Tuple[str, ...] = (
    'numpy==1.23.5', 'pandas==1.5.0', 'xarray==0.19.0', 'netCDF4==1.6.5'
)

_missing_type_names = ('float', 'NoneType', 'NaTType', 'NAType')


class UnsupportedCacheData(ValueError):
    """Raised if data can not be represented in the portable formats"""


class CacheReadError(IOError):
    """Raised if a pickle can not be loaded in the current environment"""


def _is_missing(x: Any) -> bool:
    return x is None or x is pd.NaT or x is getattr(pd, 'NA', None) or (
        isinstance(x, (float, np.floating)) and np.isnan(x)
    )


def _encode(values) -> Tuple[np.ndarray, str]:
    """Returns (array of a type netCDF supports, name of encoding `_decode` needs).
    """
    values = np.asarray(values)
    kind = values.dtype.kind

    if kind in 'iuf':
        return values, str(values.dtype)

    if kind == 'b':
        return values.astype('u1'), 'bool'

    if kind == 'M':
        # ISO 8601
        # (np.asarray because it returns a str for scalars)
        as_str = np.asarray(np.datetime_as_string(values))
        # e.g. 'datetime64[ns]'
        return as_str.astype(object), str(values.dtype).lstrip('<>=')

    if kind == 'U':
        return values.astype(object), 'str'

    if kind != 'O':
        raise UnsupportedCacheData(f'dtype {values.dtype}')

    flat = list(values.ravel())
    types = {type(x) for x in flat}

    if len(flat) > 0:
        if all(issubclass(t, str) for t in types):
            return values, 'str'

        if all(issubclass(t, (bool, np.bool_)) for t in types):
            return values.astype('u1'), 'bool'

        if all(issubclass(t, pd.Timestamp) for t in types) and pd.NaT not in flat:
            return _encode(
                np.array([x.to_datetime64() for x in flat]).reshape(values.shape)
            )

    # e.g. strings and NaN. each element is separately written as JSON.
    encoded = np.empty(len(flat), dtype=object)
    for i, x in enumerate(flat):
        if _is_missing(x):
            x = None
        elif isinstance(x, np.generic):
            x = x.item()

        if type(x) not in (str, bool, int, float, type(None)):
            raise UnsupportedCacheData(f'element of type {type(x)}')

        encoded[i] = json.dumps(x)

    return encoded.reshape(values.shape), 'json'


def _decode(values: np.ndarray, encoding: str) -> np.ndarray:
    values = np.asarray(values)

    if encoding == 'bool':
        return values.astype(bool)

    if encoding == 'str':
        return values.astype(object)

    if encoding == 'json':
        decoded = np.empty(values.size, dtype=object)
        for i, x in enumerate(values.ravel()):
            x = json.loads(x)
            decoded[i] = np.nan if x is None else x
        return decoded.reshape(values.shape)

    return values.astype(encoding)


def _write_var(ds, name: str, dims: Tuple[str, ...], values, compress: bool = False
    ) -> None:
    encoded, encoding = _encode(values)
    dtype = str if encoded.dtype == object else encoded.dtype

    # (strings of variable length can not be compressed, and scalars neither)
    kws = dict(zlib=True, complevel=1, shuffle=True) if (
        compress and dtype is not str and len(dims) > 0 and encoded.size > 0) else {}

    var = ds.createVariable(name, dtype, dims, **kws)
    var.set_auto_maskandscale(False)
    var.setncattr('encoding', encoding)

    if len(dims) == 0:
        var[...] = encoded.item() if dtype is str else encoded
    elif encoded.size > 0:
        var[...] = encoded


def _read_var(ds, name: str) -> np.ndarray:
    var = ds.variables[name]
    var.set_auto_maskandscale(False)
    return _decode(var[...], var.getncattr('encoding'))


def _index_levels(index: pd.Index) -> List[np.ndarray]:
    return [np.asarray(index.get_level_values(i)) for i in range(index.nlevels)]


def _write_dataframe(ds, df: pd.DataFrame) -> Dict[str, Any]:
    if df.shape[1] == 0 or len(set(df.dtypes)) != 1:
        raise UnsupportedCacheData('DataFrame columns do not all have one dtype')

    if df.dtypes.iloc[0].kind not in 'iufb':
        raise UnsupportedCacheData(f'DataFrame of dtype {df.dtypes.iloc[0]}')

    layout = dict()
    for dim, index in (('row', df.index), ('column', df.columns)):
        ds.createDimension(dim, len(index))
        layout[dim] = []
        for i, values in enumerate(_index_levels(index)):
            name = index.names[i]
            if name is not None and not isinstance(name, str):
                raise UnsupportedCacheData(f'index level name {name!r}')

            var_name = f'{dim}_{i if name is None else name}'
            layout[dim].append(dict(name=name, variable=var_name))
            _write_var(ds, var_name, (dim,), values)

        layout[f'{dim}_is_multiindex'] = isinstance(index, pd.MultiIndex)

    _write_var(ds, 'data', ('row', 'column'), df.values, compress=True)
    return layout


def _read_dataframe(ds, layout: Dict[str, Any]) -> pd.DataFrame:
    indexes = []
    for dim in ('row', 'column'):
        # via lists, so current pandas picks same dtypes it would for new data
        # (e.g. for strings)
        levels = [pd.Index(x) if x.dtype != object else pd.Index(list(x))
            for x in (_read_var(ds, level['variable']) for level in layout[dim])
        ]
        names = [level['name'] for level in layout[dim]]

        if layout[f'{dim}_is_multiindex']:
            index = pd.MultiIndex.from_arrays(levels, names=names)
        else:
            index = levels[0].rename(names[0])

        indexes.append(index)

    return pd.DataFrame(_read_var(ds, 'data'), index=indexes[0], columns=indexes[1])


def _write_dataarray(ds, arr) -> Dict[str, Any]:
    multiindexes = dict()
    for dim in arr.dims:
        ds.createDimension(dim, arr.sizes[dim])

        index = arr.indexes.get(dim)
        if isinstance(index, pd.MultiIndex):
            multiindexes[dim] = list(index.names)

    coords = []
    written = set()
    for dim, names in multiindexes.items():
        index = arr.indexes[dim]
        for name, values in zip(names, _index_levels(index)):
            _write_var(ds, name, (dim,), values)
            written.add(name)
            coords.append(name)

        # the coordinate of tuples, with same name as the dimension
        written.add(dim)

    for name, coord in arr.coords.items():
        if name in written:
            continue
        if name == 'data':
            raise UnsupportedCacheData("coordinate named 'data'")

        _write_var(ds, name, coord.dims, coord.values)
        coords.append(name)

    _write_var(ds, 'data', arr.dims, arr.values, compress=True)

    try:
        attrs = json.loads(json.dumps(dict(arr.attrs)))
    except TypeError as err:
        raise UnsupportedCacheData(f'attrs: {err}') from err

    if arr.name is not None and not isinstance(arr.name, str):
        raise UnsupportedCacheData(f'name {arr.name!r}')

    return dict(name=arr.name, attrs=attrs, coords=coords, multiindexes=multiindexes)


def _read_dataarray(ds, layout: Dict[str, Any]):
    import xarray as xr

    coords = {
        name: (ds.variables[name].dimensions, _read_var(ds, name))
        for name in layout['coords']
    }
    arr = xr.DataArray(_read_var(ds, 'data'), dims=ds.variables['data'].dimensions,
        coords=coords, name=layout['name'], attrs=layout['attrs']
    )
    if len(layout['multiindexes']) > 0:
        arr = arr.set_index(layout['multiindexes'])

    return arr


def _is_dataarray(data: Any) -> bool:
    # (if not already imported, data can not be a DataArray)
    xr = sys.modules.get('xarray')
    return xr is not None and isinstance(data, xr.DataArray)


def _write_nc(data, path: Path) -> None:
    import netCDF4

    with netCDF4.Dataset(path, 'w', format='NETCDF4') as ds:
        if isinstance(data, pd.DataFrame):
            kind = 'DataFrame'
            layout = _write_dataframe(ds, data)
        else:
            kind = 'DataArray'
            layout = _write_dataarray(ds, data)

        ds.setncattr('format', format_name)
        ds.setncattr('format_version', format_version)
        ds.setncattr('kind', kind)
        ds.setncattr('layout', json.dumps(layout))
        ds.setncattr('description', f'pandas/xarray {kind}, written by hong2p.cache. '
            "values are in the variable 'data'. other variables label its dimensions "
            "(which, is in the JSON 'layout'). attribute 'encoding' of each variable "
            "has original type: bool is stored as 0/1, datetime64 as ISO 8601 strings, "
            "and 'json' means each element is JSON (null if missing)."
        )
        ds.setncattr('written_with', f'python {sys.version.split()[0]}, '
            f'pandas {pd.__version__}, numpy {np.__version__}'
        )


def _read_nc(path: Path):
    import netCDF4

    with netCDF4.Dataset(path, 'r') as ds:
        if getattr(ds, 'format', None) != format_name:
            raise IOError(f'{path} was not written by hong2p.cache')

        version = int(ds.getncattr('format_version'))
        if version > format_version:
            raise IOError(f'{path} has {version=}, but this hong2p only supports up to '
                f'{format_version}. update hong2p.'
            )

        layout = json.loads(ds.getncattr('layout'))
        if ds.getncattr('kind') == 'DataFrame':
            return _read_dataframe(ds, layout)

        return _read_dataarray(ds, layout)


def _same_values(a, b) -> bool:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return False

    if a.dtype.kind in 'iufb' and b.dtype.kind in 'iufb':
        return np.array_equal(a, b) or np.array_equal(a.astype(float),
            b.astype(float), equal_nan=True
        )

    if a.dtype.kind == 'M' or b.dtype.kind == 'M':
        return np.array_equal(a.astype('datetime64[ns]'), b.astype('datetime64[ns]'))

    return all((_is_missing(x) and _is_missing(y)) or x == y
        for x, y in zip(a.ravel(), b.ravel())
    )


def same_data(a: Any, b: Any) -> bool:
    """Returns whether `a` and `b` have same values, labels, and names.

    Does not consider how pandas / xarray represent them (e.g. object vs string dtype,
    None vs NaN), which varies across versions.
    """
    if isinstance(a, pd.DataFrame):
        return isinstance(b, pd.DataFrame) and _same_values(a.values, b.values) and all(
            list(x.names) == list(y.names) and
            all(_same_values(i, j) for i, j in zip(_index_levels(x), _index_levels(y)))
            for x, y in ((a.index, b.index), (a.columns, b.columns))
        )

    if _is_dataarray(a):
        return (_is_dataarray(b) and a.dims == b.dims and a.name == b.name and
            a.dtype == b.dtype and dict(a.attrs) == dict(b.attrs) and
            _same_values(a.values, b.values) and set(a.coords) == set(b.coords) and
            all(a[k].dims == b[k].dims and _same_values(a[k].values, b[k].values)
                for k in a.coords if not isinstance(a.indexes.get(k), pd.MultiIndex)
            )
        )

    return a == b


def portable_cache_path(pickle_path: Union[str, Path], data: Any = None
    ) -> Optional[Path]:
    """Returns path of the netCDF / JSON for the pickle at `pickle_path`.

    Args:
        data: if passed, used to determine which of the two. otherwise, returns
            whichever exists (or None).
    """
    pickle_path = Path(pickle_path)
    nc = pickle_path.with_suffix('.nc')
    js = pickle_path.with_suffix('.json')

    if data is not None:
        return nc if isinstance(data, pd.DataFrame) or _is_dataarray(data) else js

    for path in (nc, js):
        if path.exists():
            return path

    return None


def cache_exists(pickle_path: Union[str, Path]) -> bool:
    """Returns whether a pickle, or its portable version, exists."""
    pickle_path = Path(pickle_path)
    return pickle_path.exists() or portable_cache_path(pickle_path) is not None


def cache_mtime(pickle_path: Union[str, Path]) -> Optional[float]:
    """Returns when cached data was calculated (or None if there is no such cache)."""
    paths = [Path(pickle_path), portable_cache_path(pickle_path)]
    mtimes = [x.stat().st_mtime for x in paths if x is not None and x.exists()]
    return max(mtimes) if len(mtimes) > 0 else None


def write_portable(data: Any, pickle_path: Union[str, Path], *, check: bool = True
    ) -> Path:
    """Writes netCDF / JSON version of `data`, next to `pickle_path`.

    Args:
        check: whether to read it back, and compare to `data`

    Returns path written. Raises `UnsupportedCacheData` (leaving any existing file
    as-is) if `data` can not be represented, or does not survive the round trip.
    """
    path = portable_cache_path(pickle_path, data)

    # so that an interrupted write never leaves a partial file at `path`
    temp_path = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        if path.suffix == '.nc':
            _write_nc(data, temp_path)
            read = _read_nc
        else:
            try:
                temp_path.write_text(json.dumps(data, indent=4))
            except (TypeError, ValueError) as err:
                raise UnsupportedCacheData(str(err)) from err

            read = _read_json

        if check and not same_data(data, read(temp_path)):
            raise UnsupportedCacheData(f'{path.name} would not match input')

        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()

    return path


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _write_portable_or_warn(data: Any, pickle_path: Path, **kwargs) -> Optional[Path]:
    try:
        return write_portable(data, pickle_path, **kwargs)

    # OSError in case we have read-only access (e.g. to data on NAS). should not prevent
    # using the data.
    except (UnsupportedCacheData, OSError, ImportError) as err:
        warnings.warn(f'could not write portable version of {pickle_path}: {err}')
        return None


def write_cache(data: Any, pickle_path: Union[str, Path], *, to_pickle=None) -> None:
    """Writes `data` to a pickle, and to netCDF / JSON alongside it.

    Args:
        pickle_path: must end with '.p'

        to_pickle: function to write the pickle, called with `(data, pickle_path)`.
            defaults to `pickle.dump`.
    """
    pickle_path = Path(pickle_path)
    assert pickle_path.suffix == '.p', f"{pickle_path} should end with '.p'"

    if to_pickle is None:
        pickle_path.write_bytes(pickle.dumps(data, protocol=4))
    else:
        to_pickle(data, pickle_path)

    if _write_portable_or_warn(data, pickle_path) is None:
        # otherwise, old data could be read from it later
        for suffix in ('.nc', '.json'):
            old = pickle_path.with_suffix(suffix)
            if old.exists():
                old.unlink()


def old_pickle_instructions(pickle_path: Union[str, Path]) -> str:
    """Returns how to convert a pickle that the current environment can not load.
    """
    pickle_path = Path(pickle_path)
    # -I so that modules in the same directory as this one (e.g. hong2p/types.py) are
    # not imported instead of those they share a name with
    convert = f'{Path(__file__).resolve()} {pickle_path.resolve().parent}'

    if int(pd.__version__.split('.')[0]) >= 2:
        return (
            f'It was probably written by an older Python / pandas. To convert it, make a '
            f'Python {old_python} environment (if you do not have python{old_python}, '
            f'`uv venv --python {old_python} --seed ~/venv-old-pickles` downloads it, '
            'and replaces the first line):\n'
            f'  python{old_python} -m venv ~/venv-old-pickles\n'
            f"  ~/venv-old-pickles/bin/pip install {' '.join(old_requirements)}\n"
            'and then run this, which converts all pickles in the same directory:\n'
            f'  ~/venv-old-pickles/bin/python -I {convert}'
        )

    # old pandas 1.5 (Python 3.8)
    return (
        'It was probably written by a newer Python / pandas. To convert it, run this '
        "with the Python of a current environment (see al_analysis's README for how to "
        'make one):\n'
        f'  <path to al_analysis>/venv/bin/python -I {convert}'
    )


def _load_pickle(path: Path) -> Any:
    """Raises CacheReadError, with instructions, if pickle can't be loaded.
    """
    # so DataArrays are recognized by `_is_dataarray`
    try:
        import xarray
    except ImportError:
        pass

    try:
        try:
            data = pickle.loads(path.read_bytes())
        except (ImportError, AttributeError, TypeError):
            # supports some DataFrames from older pandas, that pickle.loads does not
            data = pd.read_pickle(path)

        # some objects only fail when used
        if _is_dataarray(data):
            data.coords, data.indexes
        return data

    except OSError:
        raise

    except Exception as err:
        raise CacheReadError(f'{path} could not be loaded with Python '
            f'{sys.version.split()[0]} and pandas {pd.__version__} '
            f'({type(err).__name__}: {err}).\n{old_pickle_instructions(path)}'
        ) from err


def convert_pickle(pickle_path: Union[str, Path]) -> Path:
    """Writes netCDF / JSON version of an existing pickle, and returns its path.

    It gets the modification time of the pickle, as that is used to determine whether
    cached data is current.
    """
    pickle_path = Path(pickle_path)
    stat = pickle_path.stat()
    path = write_portable(_load_pickle(pickle_path), pickle_path)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    return path


def _portable_is_current(pickle_path: Path) -> bool:
    path = portable_cache_path(pickle_path)
    if path is None:
        return False

    return not pickle_path.exists() or (
        path.stat().st_mtime >= pickle_path.stat().st_mtime - mtime_tolerance_s
    )


def read_cache(pickle_path: Union[str, Path], *, convert: bool = True) -> Any:
    """Returns data saved by `write_cache` (or an older pickle).

    Uses the netCDF / JSON version, unless there isn't one, or the pickle is newer.

    Args:
        convert: whether to write the netCDF / JSON version if the pickle was used

    Raises `CacheReadError` if only a pickle this environment can't load is available,
    saying how to convert it.
    """
    pickle_path = Path(pickle_path)

    if _portable_is_current(pickle_path):
        path = portable_cache_path(pickle_path)
        return _read_nc(path) if path.suffix == '.nc' else _read_json(path)

    stat = pickle_path.stat()
    data = _load_pickle(pickle_path)
    if convert:
        path = _write_portable_or_warn(data, pickle_path)
        if path is not None:
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    return data


def _convert_for_cli(path: Path) -> Tuple[Path, Optional[str], str]:
    try:
        convert_pickle(path)
        return path, None, ''
    except CacheReadError as err:
        return path, 'could not be loaded', str(err)
    # so one bad file does not prevent converting the rest
    except Exception as err:
        return path, 'could not be converted', f'{type(err).__name__}: {err}'


def main() -> None:
    parser = argparse.ArgumentParser(description='Converts pickles (*.p) to netCDF / '
        'JSON files alongside them. Pickles are kept, and those already converted are '
        'skipped.'
    )
    parser.add_argument('paths', nargs='+', type=Path, help='pickles, or directories '
        'to (recursively) search for them'
    )
    parser.add_argument('-j', '--jobs', type=int, default=4,
        help='how many to convert at once (default: %(default)s)'
    )
    args = parser.parse_args()

    pickles = []
    for path in args.paths:
        pickles.extend(sorted(path.rglob('*.p')) if path.is_dir() else [path])

    todo = [x for x in pickles if not _portable_is_current(x)]
    print(f'{len(pickles)} pickles. {len(pickles) - len(todo)} already converted.')

    failures = []
    if len(todo) > 0:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(_convert_for_cli, x) for x in todo]
            for future in as_completed(futures):
                path, problem, details = future.result()
                if problem is not None:
                    failures.append((path, problem, details))
                    print(f'{path} {problem}')

    print(f'converted {len(todo) - len(failures)}')
    if len(failures) > 0:
        print(f'{len(failures)} failed. first error:\n{failures[0][2]}')
        sys.exit(1)


if __name__ == '__main__':
    main()
