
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


def _assign(monkeypatch, df, n_volumes):
    xml = _layout_xml()
    monkeypatch.setattr(thor, 'load_thorimage_metadata',
        lambda *args, **kwargs: (20.0, (8, 6), 3, 1, 1, None, xml)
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

    # only an initial offset should be dropped
    df.loc[df.index[-1], 'scope_pin'] = True
    with pytest.raises(thor.OnsetOffsetNumMismatch):
        _assign(monkeypatch, df, n_volumes)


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
