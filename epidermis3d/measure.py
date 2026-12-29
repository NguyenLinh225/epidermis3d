"""Per-nucleus shape, chromatin and marker measurements, in micrometres."""
import numpy as np
import pandas as pd
from scipy import ndimage as ndi


def compaction_histogram(values, clip=0.1, bins=26):
    """Within-nucleus intensity histogram, % of voxels, after May et al. 2023.

    Voxels are rescaled to 0-255 between the nucleus' own 0.1 and 99.9
    percentiles, and voxels outside are dropped. Bins are 10 grey levels wide.
    """
    lo, hi = np.percentile(values, [clip, 100 - clip])
    v = values[(values >= lo) & (values <= hi)]
    v = (v - lo) / max(hi - lo, 1e-9) * 255
    h, _ = np.histogram(v, bins=bins, range=(0, 10 * bins))
    return 100 * h / h.sum(), float(v.mean())


def _core(obj, voxel, rim):
    """Erode by an ellipsoid of half-axes `rim` (z, xy), um; None if nothing is left."""
    grid = np.pad(obj, 1)
    scale = (voxel[0] * rim[1] / rim[0], voxel[1], voxel[2])
    core = ndi.distance_transform_edt(grid, sampling=scale)[1:-1, 1:-1, 1:-1] > rim[1]
    return core if core.sum() >= 200 else None


def _ring_median(obj, labels, marker, planes, pixel, ring):
    """Median marker in the in-plane ring, over the central half of the nucleus."""
    n = len(planes)
    middle = planes[n // 4: max(n // 4 + 1, -(-3 * n // 4))]
    values = []
    for p in middle:
        d = ndi.distance_transform_edt(~obj[p], sampling=pixel)
        values.append(marker[p][(d > ring[0]) & (d <= ring[1]) & (labels[p] == 0)])
    values = np.concatenate(values)
    return np.median(values) if values.size else np.nan


def measure(labels, nuclear, marker, voxel, surface=None, ring=(0.3, 1.5), rim=(1.0, 0.3)):
    """One row per nucleus, plus the chromatin histogram of each (same order).

    Chromatin is read in the nucleus minus a blurred `rim` (z, xy), um.

    marker_ring: median marker in an in-plane ring `ring` um outside the nucleus,
    within the nucleus' own planes and outside every other nucleus. The marker
    is cytoplasmic, so it is not read inside the nucleus. Pass marker=None for a
    stack without a marker.
    """
    dz, dy, dx = voxel
    pad = (0, int(np.ceil(ring[1] / dy)) + 1, int(np.ceil(ring[1] / dx)) + 1)
    rows, hists = [], []
    for lab, sl in enumerate(ndi.find_objects(labels), 1):
        if sl is None:
            continue
        big = tuple(slice(max(0, s.start - p), min(n, s.stop + p))
                    for s, p, n in zip(sl, pad, labels.shape))
        sub = labels[big]
        obj = sub == lab
        zz, yy, xx = np.nonzero(obj)
        pts = np.stack([(zz + big[0].start) * dz, (yy + big[1].start) * dy,
                        (xx + big[2].start) * dx], 1)
        c = pts.mean(0)
        ev = np.sort(np.linalg.eigvalsh(np.cov(pts.T)))[::-1]
        axes = 2 * np.sqrt(5 * np.maximum(ev, 0))       # full axes of the equal-moment ellipsoid
        planes = np.unique(zz)
        extra = {}
        if marker is not None:
            extra = dict(marker_ring=_ring_median(obj, sub, marker[big], planes, (dy, dx), ring),
                         marker_nucleus=np.median(marker[big][obj]))
        nuc = nuclear[big][obj]
        core = _core(obj, voxel, rim)
        h, compaction = (compaction_histogram(nuclear[big][core]) if core is not None
                         else (np.full(26, np.nan), np.nan))
        area_xy = np.bincount(zz).max() * dy * dx
        rows.append(dict(
            label=lab, z=c[0], y=c[1], x=c[2], volume=len(pts) * dz * dy * dx,
            max_area_xy=area_xy, z_extent=np.ptp(planes) * dz + dz,
            z_top=pts[:, 0].min(), z_bottom=pts[:, 0].max(),
            axis_major=axes[0], axis_minor=axes[2],
            nuclear_mean=nuc.mean(), nuclear_cv=nuc.std() / nuc.mean(),
            compaction_mean=compaction,
            **extra,
            touches_border=bool(sl[1].start == 0 or sl[2].start == 0
                                or sl[1].stop == labels.shape[1] or sl[2].stop == labels.shape[2]
                                or sl[0].start == 0 or sl[0].stop == labels.shape[0])))
        hists.append(h)
    df = pd.DataFrame(rows)
    if surface is not None and len(df):
        df["height"] = surface.height(df.z, df.y, df.x)
    return df, np.array(hists)
