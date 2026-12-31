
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


def _assign(monkeypatch, df, n_volumes, *, n_channels=1):
    xml = _layout_xml()
    monkeypatch.setattr(thor, 'load_thorimage_metadata',
        lambda *args, **kwargs: (20.0, (8, 6), 3, n_channels, 1, None, xml)
    )
    monkeypatch.setattr(thor, 'get_thorimage_n_frames',
        lambda *args, **kwargs: n_volumes * N_PER_VOLUME
    )
    return [tuple(int(i) for i in x)
        for x in thor.assign_frames_to_odor_presentations(df, None)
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


def test_only_trigger_never_ends(monkeypatch):
    df = _thorsync_df([4.07, 8.07, 12.07], 60)
    df.loc[df[thor.time_col] > 3, 'scope_pin'] = True
    with pytest.raises(thor.OnsetOffsetNumMismatch):
        _assign(monkeypatch, df, 60)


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
