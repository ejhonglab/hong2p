
import numpy as np
import pandas as pd
import pytest

from hong2p import thor
from .test_thor_xml import _layout_xml


SAMPLE_S = 0.001
FRAME_S = 0.05
# from _layout_xml: 3 planes and 1 flyback frame
N_PER_VOLUME = 4
VOLUME_S = FRAME_S * N_PER_VOLUME


def _thorsync_df(odor_onsets_s, n_volumes, *, first_frame_s=2.0, trigger_high_until_s=None
    ) -> pd.DataFrame:
    """Returns simulated ThorSync data of one recording, with 1s odor pulses.

    Acquisition trigger starts just before the first frame, and stops during a last,
    incomplete, volume (which ThorImage doesn't save).
    """
    n_pulses = n_volumes * N_PER_VOLUME + 2
    end_s = first_frame_s + n_pulses * FRAME_S
    time_s = np.arange(0, end_s + 2, SAMPLE_S)

    scope_pin = (time_s > first_frame_s - 0.01) & (time_s < end_s)
    if trigger_high_until_s is not None:
        scope_pin |= time_s < trigger_high_until_s

    in_frames = (time_s >= first_frame_s) & (time_s < end_s)
    frame_out = in_frames & (((time_s - first_frame_s) % FRAME_S) < 0.9 * FRAME_S)

    odor = np.zeros_like(time_s)
    for onset_s in odor_onsets_s:
        odor[(time_s >= onset_s) & (time_s < onset_s + 1)] = 5.0

    return pd.DataFrame({thor.time_col: time_s, 'scope_pin': scope_pin,
        'frame_out': frame_out, 'olf_disp_pin': odor
    })


def _assign(monkeypatch, df, n_volumes, *, n_channels=1, **kwargs):
    xml = _layout_xml()
    monkeypatch.setattr(thor, 'load_thorimage_metadata',
        lambda *args, **kwargs: (20.0, (8, 6), 3, n_channels, 1, None, xml)
    )
    monkeypatch.setattr(thor, 'get_thorimage_xmlroot', lambda *args: xml)
    monkeypatch.setattr(thor, 'get_thorimage_n_frames',
        lambda *args, **kwargs: n_volumes * N_PER_VOLUME
    )
    return [tuple(int(i) for i in x)
        for x in thor.assign_frames_to_odor_presentations(df, None, **kwargs)
    ]


def test_trigger_high_at_start(monkeypatch):
    n_volumes = 60
    onsets_s = [4.07, 8.07, 12.07]

    expected = _assign(monkeypatch, _thorsync_df(onsets_s, n_volumes), n_volumes)

    df = _thorsync_df(onsets_s, n_volumes, trigger_high_until_s=0.5)
    # so that the test is of the case we want (which used to raise this error)
    with pytest.raises(thor.OnsetOffsetNumMismatch):
        thor.get_col_onset_offset_indices(df, 'scope_pin')

    with pytest.warns(UserWarning, match='already high at start'):
        assert _assign(monkeypatch, df, n_volumes) == expected


def _add_pulses(df, first_s, n_pulses):
    """Adds `frame_out` pulses to `df`, spaced as those `_thorsync_df` makes."""
    t = df[thor.time_col] - first_s
    df.loc[(t >= 0) & (t < n_pulses * FRAME_S) & ((t % FRAME_S) < 0.9 * FRAME_S),
        'frame_out'
    ] = True


def test_scan_restarts_after_acquisition(monkeypatch):
    n_volumes = 60
    onsets_s = [4.07, 8.07, 12.07]
    # acquisition ends 14.1s into this
    df = _thorsync_df(onsets_s, n_volumes)
    expected = _assign(monkeypatch, df, n_volumes)

    # From less than a volume, to enough pulses to otherwise be counted as volumes.
    for n_pulses in range(1, 3 * N_PER_VOLUME):
        restarted = df.copy()
        _add_pulses(restarted, 15.0, n_pulses)
        with pytest.warns(UserWarning, match=f'ignoring {n_pulses} frame_out pulses'):
            assert _assign(monkeypatch, restarted, n_volumes) == expected

    # Trigger also goes high again, and stays high until the end.
    df.loc[df[thor.time_col] > 14.9, 'scope_pin'] = True
    _add_pulses(df, 15.0, 5)
    with pytest.raises(thor.OnsetOffsetNumMismatch):
        thor.get_col_onset_offset_indices(df, 'scope_pin')

    with pytest.warns(UserWarning, match='still high at end'):
        assert _assign(monkeypatch, df, n_volumes) == expected


def test_trailing_frames(monkeypatch):
    n_volumes = 60
    onsets_s = [4.07, 8.07, 12.07]
    df = _thorsync_df(onsets_s, n_volumes)
    expected = _assign(monkeypatch, df, n_volumes)

    # `_thorsync_df` has 2 trailing pulses already
    end_s = 2.0 + (n_volumes * N_PER_VOLUME + 2) * FRAME_S
    # Both channels are acquired in the same pulse.
    for n_channels in (1, 2):
        for n_trailing in range(2 * N_PER_VOLUME + 1):
            curr = df.copy()
            if n_trailing < 2:
                curr.loc[curr[thor.time_col] >= end_s - (2 - n_trailing) * FRAME_S - 1e-6,
                    'frame_out'
                ] = False
            else:
                _add_pulses(curr, end_s, n_trailing - 2)

            assert expected == _assign(monkeypatch, curr, n_volumes,
                n_channels=n_channels
            )

        # Too few frames, and more trailing ones than we'd expect.
        for wrong_n_volumes in (n_volumes + 1, n_volumes - 2):
            with pytest.raises(AssertionError, match='frame_out pulses'):
                _assign(monkeypatch, df, wrong_n_volumes, n_channels=n_channels)


def _set_thorimage_metadata(monkeypatch, xml, n_frames):
    """Like in `_assign`, but with number of planes and flyback frames from `xml`."""
    xy, z, c = thor.get_thorimage_dims(xml)
    n_flyback = thor.get_thorimage_n_flyback_xml(xml)
    monkeypatch.setattr(thor, 'load_thorimage_metadata',
        lambda *args, **kwargs: (20.0, xy, z, c, n_flyback, None, xml)
    )
    monkeypatch.setattr(thor, 'get_thorimage_n_frames', lambda *args, **kwargs: n_frames)


def test_averaged_single_plane(monkeypatch):
    """Single plane recordings can still have ZStage steps, from an earlier stack."""
    n_frames = 60
    onsets_s = [4.07, 8.07, 12.07]
    df = _thorsync_df(onsets_s, n_frames)
    # Same number of pulses averaged for each frame as there would be in a volume.
    xml = _layout_xml(fast_z=False, average_num=N_PER_VOLUME)
    _set_thorimage_metadata(monkeypatch, xml, n_frames)

    # middle of the averaged pulses
    expected_s = 2.0 + VOLUME_S * np.arange(n_frames) + 1.95 * FRAME_S
    assert np.allclose(thor.get_frame_times(df, None), expected_s, atol=2 * SAMPLE_S)

    frames = thor.assign_frames_to_odor_presentations(df, None)
    assert [o for _, o, _ in frames] == list(np.searchsorted(expected_s, onsets_s))


def test_averaged_extra_frame(monkeypatch):
    """ThorImage sometimes saves one more frame, for blocks with certain pulse numbers."""
    n = 60
    # Trigger ends during a last incomplete frame. The 1st block has one pulse more than
    # a multiple of the number averaged, and the 2nd two more.
    first = _thorsync_df([4.07, 8.07, 12.07], n)
    second = first.copy()
    last_pulse_s = 2.0 + (n * N_PER_VOLUME + 1) * FRAME_S - 1e-6
    first.loc[first[thor.time_col] >= last_pulse_s, 'frame_out'] = False
    first.loc[first[thor.time_col] >= last_pulse_s - 1.5 * FRAME_S, 'scope_pin'] = False
    df = _concat_blocks(first, second)

    xml = _layout_xml(fast_z=False, average_num=N_PER_VOLUME)

    _set_thorimage_metadata(monkeypatch, xml, 2 * n - 1)
    without = thor.get_frame_times(df, None)
    assert np.sum(without < last_pulse_s) == n - 1

    _set_thorimage_metadata(monkeypatch, xml, 2 * n)
    with pytest.warns(UserWarning, match='1 more frame'):
        with_extra = thor.get_frame_times(df, None)
    assert np.sum(with_extra < last_pulse_s) == n
    assert np.array_equal(np.delete(with_extra, n - 1), without)

    # Not known to happen for more than one frame per block.
    _set_thorimage_metadata(monkeypatch, xml, 2 * n + 1)
    with pytest.raises(AssertionError, match='Unclear which frames of 2 block'):
        thor.get_frame_times(df, None)


def test_planes_without_flyback(monkeypatch):
    n_volumes = 60
    df = _thorsync_df([4.07, 8.07, 12.07], n_volumes)
    # as in anatomical stacks
    xml = _layout_xml(fast_z=False)
    xml.find('Streaming').set('enable', '0')

    # The first of these would otherwise have the right number of frames.
    for n_frames in (n_volumes * N_PER_VOLUME, 10):
        _set_thorimage_metadata(monkeypatch, xml, n_frames)
        with pytest.raises(AssertionError, match='3 planes .* no flyback frames'):
            thor.assign_frames_to_odor_presentations(df, None)


def test_trigger_never_ends(monkeypatch):
    n_volumes = 60
    df = _thorsync_df([4.07, 8.07, 12.07], n_volumes)
    expected = _assign(monkeypatch, df, n_volumes)

    # ThorSync stopped while trigger was still high, but after all frames.
    df.loc[df[thor.time_col] > 3, 'scope_pin'] = True
    with pytest.warns(UserWarning, match='using that final period'):
        assert _assign(monkeypatch, df, n_volumes) == expected


def test_thorsync_stopped_early(monkeypatch):
    n_volumes = 60
    df = _thorsync_df([4.07, 8.07, 12.07], n_volumes)
    # 160 whole pulses, and with the last time point either in or between pulses
    for end_s in (10.02, 9.998):
        curr = df[df[thor.time_col] < end_s].reset_index(drop=True)
        with pytest.warns(UserWarning, match='still high at end'):
            with pytest.raises(AssertionError, match='still acquiring .* 160 .*last 80 '):
                _assign(monkeypatch, curr, n_volumes)


def _concat_blocks(*dfs):
    """Returns ThorSync data of `dfs` one after another (each a block)."""
    dfs = [x.copy() for x in dfs]
    for prev, curr in zip(dfs, dfs[1:]):
        curr[thor.time_col] += prev[thor.time_col].iloc[-1] + SAMPLE_S
    return pd.concat(dfs, ignore_index=True)


def test_last_block_stopped_early(monkeypatch):
    onsets_s = [4.07, 8.07]
    first = _thorsync_df(onsets_s, 60)
    expected = _assign(monkeypatch, first, 60)

    # 30 volumes, without any pulses after them, or after trigger
    last = _thorsync_df([4.07], 60)
    stop_s = 2.0 + 30 * VOLUME_S - 1e-6
    last.loc[last[thor.time_col] >= stop_s, ['frame_out', 'scope_pin']] = False

    last_frames = [tuple(60 + i for i in x) for x in _assign(monkeypatch, last, 30)]
    assert last_frames[-1][-1] == 89

    df = _concat_blocks(first, last)
    assert _assign(monkeypatch, df, 90) == expected + last_frames

    # Frames (e.g. from a trigger much shorter than `min_block_duration_s`) without any
    # odor can not be assigned to a trial, but still have times.
    short = _thorsync_df([], 5)
    with pytest.warns(UserWarning, match='shorter than min_block_duration_s'):
        with pytest.raises(AssertionError, match='no odor.* to skip them, pass '):
            _assign(monkeypatch, _concat_blocks(first, short), 65)

    with pytest.warns(UserWarning, match='no odor'):
        assert _assign(monkeypatch, _concat_blocks(first, short), 65,
            check_all_frames_assigned=False
        ) == expected


def test_missing_frames_not_ignored(monkeypatch):
    """Extra pulses at the end must not make up for some missing before it."""
    n_volumes = 60
    df = _thorsync_df([4.07, 8.07, 12.07], n_volumes)

    # Without checking for gaps, only the one missing pulse would leave enough others
    # that the later volumes would each get a wrong frame, without an error.
    for n_missing in (1, 2, N_PER_VOLUME):
        for n_extra in (0, n_missing, 3 * N_PER_VOLUME):
            curr = df.copy()
            t = curr[thor.time_col]
            curr.loc[(t >= 6 - 1e-6) & (t < 6 + n_missing * FRAME_S - 1e-6),
                'frame_out'
            ] = False
            _add_pulses(curr, 15.0, n_extra)
            with pytest.raises(AssertionError, match='irregular frame_out pulses'):
                _assign(monkeypatch, curr, n_volumes)


def test_all_frames_assigned(monkeypatch):
    n_volumes = 60
    # Floating point error used to leave the first frame unassigned for some of these.
    for first_frame_s in np.arange(1, 4, 0.1):
        onsets_s = first_frame_s + np.array([3.11, 7.11, 11.11])

        df = _thorsync_df(onsets_s, n_volumes, first_frame_s=first_frame_s)
        frames = _assign(monkeypatch, df, n_volumes)

        assert frames[0][0] == 0
        assert frames[-1][-1] == n_volumes - 1
        assert all(e + 1 == s for (_, _, e), (s, _, _) in zip(frames, frames[1:]))

        # time of each volume is the middle of its (non-flyback) frames
        volume_s = first_frame_s + VOLUME_S * np.arange(n_volumes) + 1.45 * FRAME_S
        assert [o for _, o, _ in frames] == list(np.searchsorted(volume_s, onsets_s))


def test_4v_signals(monkeypatch):
    """Signals from rigs where they only reach ~4V should be handled the same as 5V ones.
    """
    n_volumes = 60
    df = _thorsync_df([4.07, 8.07, 12.07], n_volumes)
    df['scope_pin'] = df.scope_pin * 5.0
    expected = _assign(monkeypatch, df, n_volumes)

    df[['scope_pin', 'olf_disp_pin']] *= 0.8
    with pytest.warns(UserWarning, match='using threshold of 2.5V'):
        assert _assign(monkeypatch, df, n_volumes) == expected
