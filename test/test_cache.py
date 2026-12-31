"""Tests of `hong2p.cache`, which writes caches as netCDF / JSON, alongside pickles."""

import json
import os
import pickle
import subprocess
import sys

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from hong2p import cache


def response_df() -> pd.DataFrame:
    """Like al_analysis's `ij_trial_df_cache.p`"""
    index = pd.MultiIndex.from_tuples(
        [('diags', False, 'a @ -3', 0), ('diags', False, 'a @ -3', 1),
         ('kiwi', True, 'b @ -2', 0)
        ], names=['panel', 'is_pair', 'odor1', 'repeat']
    )
    columns = pd.MultiIndex.from_product(
        [[pd.Timestamp('2023-04-26')], [2], ['diagnostics1'], ['DM3', 'DL5']],
        names=['date', 'fly_num', 'thorimage_id', 'roi']
    )
    data = np.array([[1 / 3, np.nan], [-1e-300, 0.1 + 0.2], [np.inf, -0.0]])
    return pd.DataFrame(data, index=index, columns=columns)


def roi_masks() -> xr.DataArray:
    """Like al_analysis's `full_rois.p` (with some missing suffixes)"""
    data = np.random.default_rng(0).random((2, 4, 5, 3)) > .5
    return xr.DataArray(data, dims=['z', 'y', 'x', 'roi'], name='rois',
        attrs={'a': 1, 'b': [1, 2]}, coords={
            'roi_num': ('roi', [0, 1, 2]),
            'roi_name': ('roi', ['DM3', 'DM3', 'x']),
            'suffix': ('roi', np.array([np.nan, '1', 'b'], dtype=object)),
            'date': np.datetime64('2023-04-26', 'ns'),
            'panel': 'diags', 'is_pair': False,
            'x': np.arange(5),
        }
    ).set_index(roi=['roi_num', 'roi_name', 'suffix'])


def traces() -> pd.DataFrame:
    df = pd.DataFrame(np.arange(6, dtype='float32').reshape(3, 2), columns=['a', 'b'])
    df.index.name = 'frame'
    df.columns.name = 'roi'
    return df


params = {'stat': 'mean', 'n_volumes': 2, 'baseline': None, 'x': .1, 'y': False}


@pytest.mark.parametrize('data, suffix', [
    (response_df(), '.nc'), (roi_masks(), '.nc'), (traces(), '.nc'), (params, '.json')
], ids=['response_df', 'roi_masks', 'traces', 'params'])
def test_roundtrip(tmp_path, data, suffix):
    path = tmp_path / 'x.p'
    assert not cache.cache_exists(path)
    assert cache.cache_mtime(path) is None

    cache.write_cache(data, path)
    assert sorted(x.name for x in tmp_path.iterdir()) == sorted(['x.p', f'x{suffix}'])

    # should work without pickle
    path.unlink()
    assert cache.cache_exists(path)
    data2 = cache.read_cache(path)
    assert cache.same_data(data, data2)

    if isinstance(data, pd.DataFrame):
        # exact, including types
        pd.testing.assert_frame_equal(data, data2, check_exact=True)

    elif suffix == '.nc':
        assert data2.dtype == data.dtype
        assert isinstance(data2.indexes['roi'], pd.MultiIndex)
        assert data2.sel(roi=data2.roi_name == 'x').shape == (2, 4, 5, 1)


def test_readable_with_only_netcdf(tmp_path):
    """Values and labels should be available without anything from hong2p."""
    path = tmp_path / 'x.p'
    cache.write_cache(response_df(), path)
    with netCDF4.Dataset(path.with_suffix('.nc')) as ds:
        assert ds['data'].dimensions == ('row', 'column')
        assert np.array_equal(np.ma.getdata(ds['data'][:]), response_df().values,
            equal_nan=True
        )
        assert list(ds['row_odor1'][:]) == ['a @ -3', 'a @ -3', 'b @ -2']
        assert list(ds['column_roi'][:]) == ['DM3', 'DL5']
        assert ds['column_date'][0].startswith('2023-04-26T00:00:00')


def test_converts_pickle(tmp_path):
    """Should convert existing pickles when read, keeping their modification time."""
    path = tmp_path / 'x.p'
    path.write_bytes(pickle.dumps(response_df()))
    os.utime(path, (1e9, 1e9))

    cache.read_cache(path, convert=False)
    assert cache.portable_cache_path(path) is None

    assert cache.same_data(cache.read_cache(path), response_df())
    nc = path.with_suffix('.nc')
    assert nc.stat().st_mtime == cache.cache_mtime(path) == 1e9

    # current netCDF should be preferred
    changed = response_df() + 1
    cache.write_portable(changed, path)
    assert cache.same_data(cache.read_cache(path), changed)

    # ...unless pickle is newer (e.g. written by older code)
    os.utime(nc, (1e9, 1e9))
    path.write_bytes(pickle.dumps(response_df()))
    assert cache.same_data(cache.read_cache(path), response_df())
    # (and should have been converted again)
    path.unlink()
    assert cache.same_data(cache.read_cache(path), response_df())


def test_unsupported_data(tmp_path):
    """Should still write (and read) pickle, and not leave old data in other file."""
    path = tmp_path / 'x.p'
    cache.write_cache(response_df(), path)

    mixed = pd.DataFrame({'a': [1, 2], 'b': ['x', 'y']})
    with pytest.warns(UserWarning, match='could not write portable'):
        cache.write_cache(mixed, path)

    assert [x.name for x in tmp_path.iterdir()] == ['x.p']
    with pytest.warns(UserWarning, match='could not write portable'):
        assert cache.read_cache(path).equals(mixed)


# loads an attribute of a module that does not exist (as pandas.core.indexes.numeric does
# not in pandas >=2)
unloadable = b'cpandas.core.indexes.not_a_module\nInt64Index\n.'

def test_unloadable_pickle(tmp_path):
    path = tmp_path / 'x.p'
    path.write_bytes(unloadable)
    with pytest.raises(cache.CacheReadError) as err:
        cache.read_cache(path)

    # should say which environment to use, and what to run in it
    assert '/bin/python -I ' in str(err.value)
    assert str(tmp_path) in str(err.value)


def test_cli(tmp_path):
    """Runs as in the instructions: as a script, without anything else from hong2p."""
    (tmp_path / 'a').mkdir()
    (tmp_path / 'a/x.p').write_bytes(pickle.dumps(response_df()))
    (tmp_path / 'y.p').write_bytes(pickle.dumps(params))

    def run():
        return subprocess.run([sys.executable, '-I', cache.__file__, str(tmp_path)],
            stdout=subprocess.PIPE, universal_newlines=True
        )

    out = run()
    assert out.returncode == 0 and 'converted 2' in out.stdout, out.stdout
    assert (tmp_path / 'a/x.nc').exists()
    assert json.loads((tmp_path / 'y.json').read_text()) == params

    out = run()
    assert out.returncode == 0 and '2 already converted' in out.stdout, out.stdout

    (tmp_path / 'z.p').write_bytes(unloadable)
    out = run()
    assert out.returncode == 1 and 'z.p could not be loaded' in out.stdout, out.stdout
