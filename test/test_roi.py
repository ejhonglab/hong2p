
from io import BytesIO
from zipfile import ZipFile

import ijroi
import numpy as np
import pytest

from hong2p.roi import extract_traces, extract_traces_bool_masks, ijrois2masks


N_FRAMES = 5
# Different size for each dimension, so that mixing any up should fail.
Z, Y, X = 3, 14, 16

# (name, plane, (top, bottom), (left, right)). First two are one glomerulus, outlined in
# two planes.
ROIS = [
    ('DM2', 0, (2, 6), (3, 9)),
    ('DM2', 2, (2, 6), (3, 9)),
    ('VA6', 1, (9, 12), (8, 14)),
]


def _write_roiset(path, rois):
    with ZipFile(path, 'w') as zf:
        for i, (name, z, (top, bottom), (left, right)) in enumerate(rois):
            f = BytesIO()
            ijroi.write_roi(np.array([
                [top, left], [top, right], [bottom, right], [bottom, left]
            ]), f, name)
            data = bytearray(f.getvalue())
            # `write_roi` always writes 1 for this (ImageJ's position, starting from 1)
            data[56:60] = (z + 1).to_bytes(4, 'big')
            zf.writestr(f'{i}.roi', bytes(data))


def _movie(rois):
    """Returns movie, and the trace of each ROI in it, of shape (N_FRAMES, len(rois)).

    Pixels in (and just around) each outline have the value of the trace, so that it does
    not matter which pixels on the outline are counted as inside. Others are noise.
    """
    rng = np.random.default_rng(0)
    movie = rng.integers(1000, 2000, size=(N_FRAMES, Z, Y, X)).astype(np.uint16)
    traces = rng.integers(0, 1000, size=(N_FRAMES, len(rois)))
    for i, (_, z, (top, bottom), (left, right)) in enumerate(rois):
        movie[:, z, (top - 1):(bottom + 2), (left - 1):(right + 2)] = (
            traces[:, i, np.newaxis, np.newaxis]
        )
    return movie, traces


def _check_masks(masks, rois):
    """`masks` should be of shape (Z, Y, X, len(rois))"""
    assert masks.shape == (Z, Y, X, len(rois))
    assert masks.dtype == bool
    for i, (_, z, (top, bottom), (left, right)) in enumerate(rois):
        inside = np.zeros((Z, Y, X), dtype=bool)
        inside[z, (top + 1):bottom, (left + 1):right] = True
        assert masks[..., i][inside].all()

        or_on_outline = np.zeros((Z, Y, X), dtype=bool)
        or_on_outline[z, top:(bottom + 1), left:(right + 1)] = True
        assert not masks[..., i][~ or_on_outline].any()


def test_volumetric_masks_and_traces(tmp_path):
    path = tmp_path / 'RoiSet.zip'
    _write_roiset(path, ROIS)
    ijrois = ijroi.read_roi_zip(path, points_only=False)
    movie, expected = _movie(ROIS)

    masks = ijrois2masks(ijrois, movie.shape[1:])
    _check_masks(masks, ROIS)
    assert np.array_equal(extract_traces_bool_masks(movie, masks), expected)
    assert np.allclose(extract_traces(movie, masks), expected)

    labelled = ijrois2masks(ijrois, movie.shape[1:], as_xarray=True)
    assert np.array_equal(labelled.values, masks)
    assert list(labelled.roi_name.values) == [name for name, *_ in ROIS]
    assert list(labelled.roi_z.values) == [z for _, z, *_ in ROIS]

    with pytest.raises(ValueError, match='out of bounds'):
        ijrois2masks(ijrois, (Z - 1, Y, X))


def test_single_plane_masks_and_traces(tmp_path):
    rois = [(name, 0, *outline) for name, _, *outline in ROIS[1:]]
    path = tmp_path / 'RoiSet.zip'
    _write_roiset(path, rois)
    ijrois = ijroi.read_roi_zip(path)

    movie, expected = _movie(rois)
    movie = movie[:, 0]

    masks = ijrois2masks(ijrois, movie.shape[1:])
    assert masks.shape == (Y, X, len(rois))
    in_volume = np.zeros((Z, *masks.shape), dtype=bool)
    in_volume[0] = masks
    _check_masks(in_volume, rois)

    assert np.array_equal(extract_traces_bool_masks(movie, masks), expected)
    assert np.allclose(extract_traces(movie, masks), expected)
