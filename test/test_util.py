#!/usr/bin/env python3

import re
import warnings

import pytest
import numpy as np
import pandas as pd

from hong2p import util
from hong2p.util import subset_same_in_all_dicts, is_scalar


def test_is_scalar():
    # showing that old approaches in is_scalar (just checking isinstance before)
    # would not work
    def check_python_checks_fails(xs, t):
        for x in xs:
            # NOTE: isinstance(<np-scalar-float>, float) is actually True
            # but same does not work for bool/int (idk why)
            if not (isinstance(x, np.float64) and (t == float or float in t)):
                assert not isinstance(x, t)

            if type(t) is tuple:
                ts = t
            else:
                ts = (t,)

            for t in ts:
                assert type(x) != t
                assert type(x) is not t
                if not (isinstance(x, np.float64) and t == float):
                    assert not isinstance(x, t)

    arr = np.array([1.0, 0.0])
    bool_arr = arr.astype(bool)
    bool_list = [x for x in bool_arr]
    check_python_checks_fails(bool_list, bool)

    not_scalar = [False, True] + bool_list + ['a', None, arr, pd.Series(arr),
        bool_arr.dtype
    ]
    for x in not_scalar:
        assert not is_scalar(x)

    float_list = list(arr)
    # so that checks against np.float64 make sense in check_python_checks_fail
    assert all(isinstance(x, np.float64) for x in float_list)
    check_python_checks_fails(float_list, (int, float))
    check_python_checks_fails(float_list, float)

    int_arr = arr.astype(int)
    int_list = list(int_arr)
    check_python_checks_fails(int_list, (int, float))
    check_python_checks_fails(int_list, int)

    should_be_scalar = [0, 1, 0.5] + float_list + int_list + [arr.dtype, int_arr.dtype]
    for x in should_be_scalar:
        assert is_scalar(x)


def test_subset_same_in_all_dicts():
    common = {'a': 1}
    ds = [
        common,
        {'b': 0, **common},
        {'b': 2, **common},
    ]
    for xs in [ds, [ds[0]], ds[1:]]:
        assert subset_same_in_all_dicts(xs) == common

    assert subset_same_in_all_dicts([common, {'b': 1}]) == dict()


def test_moved_to_pandas_deprecated():
    import hong2p.pandas

    # Only calling the aliases should warn, not accessing / importing them.
    with warnings.catch_warnings():
        warnings.simplefilter('error')

        for name in util._moved_to_pandas:
            assert hasattr(util, name)
            assert name in dir(util)
            assert getattr(util, name).__wrapped__ is getattr(hong2p.pandas, name)

        from hong2p.util import num_null

    df = pd.DataFrame({'a': [1.0, np.nan]})
    match = re.escape('hong2p.pandas.num_null')
    with pytest.warns(FutureWarning, match=match) as record:
        assert num_null(df) == 1

    # Checking stacklevel attributes warning to caller, rather than to util.py
    assert len(record) == 1 and record[0].filename == __file__

    with pytest.raises(AttributeError):
        util.not_a_real_attribute


def test_const_ranges():
    rs = util.const_ranges([])
    assert rs == []

    rs = util.const_ranges([], include_val=True)
    assert rs == []

    rs = util.const_ranges([0])
    assert rs == [(0, 0)]

    rs = util.const_ranges([0, 1])
    assert rs == [(0, 0), (1, 1)]

    rs = util.const_ranges([0, 1, 1])
    assert rs == [(0, 0), (1, 2)]

    rs = util.const_ranges([0, 0, 1])
    assert rs == [(0, 1), (2, 2)]

    rs = util.const_ranges(['a'], include_val=True)
    assert rs == [('a', 0, 0)]

    rs = util.const_ranges(['a', 'a', 'b'], include_val=True)
    assert rs == [('a', 0, 1), ('b', 2, 2)]

    vs = ['a', 'a', 'b', 'b', 'a', 'a']
    rs = util.const_ranges(vs, include_val=True)
    assert rs == [('a', 0, 1), ('b', 2, 3), ('a', 4, 5)]
    rs = util.const_ranges(vs)
    assert rs == [(0, 1), (2, 3), (4, 5)]


def test_write_tiff(tmp_path):
    import tifffile

    # single plane, and volumetric
    for shape, axes in (((2, 4, 5), 'TYX'), ((2, 3, 4, 5), 'TZYX')):
        movie = np.arange(np.prod(shape), dtype='<u2').reshape(shape)
        tiff_path = tmp_path / f'{axes}_movie'
        util.write_tiff(tiff_path, movie)

        with tifffile.TiffFile(tiff_path) as tiff:
            # little-endian input should be converted to big-endian (for MATLAB
            # imread_big)
            assert tiff.byteorder == '>'
            assert tiff.series[0].axes == axes
            assert np.array_equal(tiff.asarray(), movie)


def test_load_stimfile(tmp_path, monkeypatch):
    import pickle
    from pathlib import Path

    monkeypatch.setenv(util.STIMFILE_DIR_ENV_VAR, str(tmp_path))
    data = {'odor_list': ['a', 'b']}
    stimfile = tmp_path / 'stim.p'
    stimfile.write_bytes(pickle.dumps(data))

    # relative to stimfile_root(), absolute str, and absolute Path
    for p in ('stim.p', str(stimfile), stimfile):
        assert util.load_stimfile(p) == data

    with pytest.raises(ValueError):
        util.load_stimfile('missing.p')


def test_equals_float_seqs():
    x = [np.float64(0.0020470390512931803), 1.0]
    y = [np.float64(0.0020470390512931807), 1.0]
    assert not util.equals(x, y)
    assert util.equals(x, y, check_float_with_allclose=True)
    assert util.equals(tuple(x), np.array(y), check_float_with_allclose=True)

    assert not util.equals(x, [y[0], 1.1], check_float_with_allclose=True)
    assert not util.equals(x, y[:1], check_float_with_allclose=True)
    assert not util.equals(x, y[0], check_float_with_allclose=True)


def test_equals_nested():
    arr = np.array([1.0, 2.0])

    kws = dict(allow_complex_type_seqs=True, _warn=False)
    assert util.equals([[arr]], [[arr.copy()]], **kws)
    assert not util.equals([[arr]], [[arr + 1]], **kws)

    with pytest.raises(ValueError):
        util.equals([[arr]], [[arr.copy()]])


def test_data_root_env_vars(tmp_path, monkeypatch):
    """Tests which directory is used, for each combination of the environment variables.
    """
    old_nas = tmp_path / 'nas'
    tensor = tmp_path / 'tensor'
    local = tmp_path / 'local'
    for d in (old_nas / 'mb_team', tensor / 'Tom/2p_data', tensor / 'MB_other', local):
        d.mkdir(parents=True)

    def data_root(**env):
        # set_data_root / data_root cache
        monkeypatch.setattr(util, '_data_root', None)
        for var in (util.DATA_ROOT_ENV_VAR, util.NAS_PREFIX_ENV_VAR):
            monkeypatch.delenv(var, raising=False)
        for var, path in env.items():
            monkeypatch.setenv(var, str(path))
        return util.data_root()

    assert data_root(HONG_NAS=old_nas) == old_nas / 'mb_team'
    assert data_root(HONG_NAS=tensor) == tensor / 'Tom/2p_data'

    # HONG_NAS should not change anything if HONG2P_DATA is set
    assert data_root(HONG2P_DATA=local) == local
    assert data_root(HONG2P_DATA=local, HONG_NAS=tensor) == local

    for env in (dict(), dict(HONG_NAS=local),
        dict(HONG2P_DATA=tmp_path / 'missing', HONG_NAS=tensor)):

        with pytest.raises(IOError):
            data_root(**env)
