"""Checks on a synthetic epidermis whose answer is known."""
import numpy as np
import pytest
import tifffile
from scipy import ndimage as ndi

from epidermis3d.axis import BasalSurface, collagen_depth
from epidermis3d.io import load_stack
from epidermis3d.measure import compaction_histogram, measure
from epidermis3d.segment import match, segment_classical

VOXEL = (0.5, 0.25, 0.25)
SHAPE = (60, 200, 200)                      # 30 x 50 x 50 um


def surface_z(y, x):
    return 22 + 0.04 * x - 0.02 * y         # tilted basal surface, um


@pytest.fixture(scope="module")
def phantom():
    """Two layers of ellipsoids above a tilted surface; the marker surrounds the upper one."""
    rng = np.random.default_rng(0)
    zz, yy, xx = [g * v for g, v in zip(np.mgrid[tuple(map(slice, SHAPE))], VOXEL)]
    truth = np.zeros(SHAPE, np.int32)
    marker = np.full(SHAPE, 100.0)
    height, upper, n = [], [], 0
    for h, r, step in ((4.0, (3.0, 2.6, 2.6), 9), (14.0, (2.5, 4.0, 4.0), 13)):
        for cy in np.arange(6, 46, step):
            for cx in np.arange(6, 46, step):
                y, x = cy + rng.uniform(-0.7, 0.7), cx + rng.uniform(-0.7, 0.7)
                z = surface_z(y, x) - h
                d = np.sqrt(((zz - z) / r[0])**2 + ((yy - y) / r[1])**2 + ((xx - x) / r[2])**2)
                n += 1
                truth[d <= 1] = n
                height.append(h), upper.append(h > 10)
                if h > 10:
                    marker[(d > 1) & (d <= 1.8)] = 500
    nuclear = 200 + 4000.0 * (truth > 0)
    nuclear = ndi.gaussian_filter(nuclear, (1.2, 0.8, 0.8)) + rng.normal(0, 40, SHAPE)
    collagen = 100 + 900.0 * (zz > surface_z(yy, xx)) + rng.normal(0, 20, SHAPE)
    return dict(truth=truth, nuclear=nuclear.astype(np.float32), marker=marker,
                collagen=collagen, height=np.array(height), upper=np.array(upper))


def _table(p, labels):
    args = (labels, p["nuclear"], p["marker"], VOXEL)
    t, _ = measure(*args)
    surf = BasalSurface(order=1).fit(t.y, t.x, t.z_bottom)
    return measure(*args, surface=surf)[0], surf


def test_classical_segmentation_finds_every_nucleus(phantom):
    labels = segment_classical(phantom["nuclear"], VOXEL)
    m = match(phantom["truth"], labels)
    assert m["n_b"] == m["n_a"]
    assert m["f1"] > 0.95


def test_surface_and_height_are_recovered(phantom):
    t, surf = _table(phantom, phantom["truth"])
    y, x = np.meshgrid(np.linspace(5, 45, 9), np.linspace(5, 45, 9))
    # the underside of a basal nucleus sits 1 um above the true surface
    assert np.abs(surf.depth(y, x) - (surface_z(y, x) - 1)).max() < 0.5
    assert np.abs(t.height - (phantom["height"] - 1)).max() < 0.7


def test_surface_ignores_suprabasal_nuclei(phantom):
    t, surf = _table(phantom, phantom["truth"])
    assert not surf.support[phantom["upper"]].any()


def test_surface_works_when_the_stack_is_upside_down(phantom):
    flipped = phantom["truth"][::-1]
    t, _ = measure(flipped, phantom["nuclear"][::-1], None, VOXEL)
    surf = BasalSurface(order=1, apical="high").fit(t.y, t.x, t.z_top)
    assert np.abs(surf.height(t.z, t.y, t.x) - (phantom["height"][t.label - 1] - 1)).max() < 0.7


def test_collagen_depth(phantom):
    y, x, z = collagen_depth(phantom["collagen"], VOXEL)
    assert np.abs(z - surface_z(y, x)).max() < 0.7


def test_marker_ring_separates_layers(phantom):
    t, _ = _table(phantom, phantom["truth"])
    up = phantom["upper"]
    assert t.marker_ring[up].min() == 500 and t.marker_ring[~up].max() == 100


def test_volume_is_in_cubic_micrometres(phantom):
    t, _ = _table(phantom, phantom["truth"])
    expected = 4 / 3 * np.pi * 3.0 * 2.6 * 2.6
    assert t.volume[~phantom["upper"]].median() == pytest.approx(expected, rel=0.05)


def test_compaction_histogram_ignores_gain_and_offset():
    v = np.random.default_rng(1).gamma(3, 100, 5000)
    a, b = compaction_histogram(v)[0], compaction_histogram(7 * v + 300)[0]
    assert a.sum() == pytest.approx(100)
    np.testing.assert_allclose(a, b, atol=0.1)


def test_load_stack_reads_calibration_and_refuses_to_guess(tmp_path):
    data = np.zeros((4, 2, 16, 20), np.uint16)
    good, bad = tmp_path / "a.tif", tmp_path / "b.tif"
    tifffile.imwrite(good, data, imagej=True, resolution=(12.5, 12.5),
                     metadata={"axes": "ZCYX", "spacing": 0.5, "unit": "micron"})
    tifffile.imwrite(bad, data, imagej=True, metadata={"axes": "ZCYX"})
    s = load_stack(good)
    assert s.data.shape == (2, 4, 16, 20)
    assert s.voxel == pytest.approx((0.5, 0.08, 0.08))
    with pytest.raises(ValueError):
        load_stack(bad)
    assert load_stack(bad, voxel=(1, 2, 2)).voxel == (1, 2, 2)
