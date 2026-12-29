"""3D nuclear instance segmentation: a classical and a Cellpose back end.

Both work on a copy down-sampled in xy (segmentation does not need 0.08 um
pixels) and return labels on the original grid, so intensities are always
measured on untouched pixels.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import threshold_local, threshold_otsu
from skimage.measure import regionprops
from skimage.segmentation import relabel_sequential, watershed


def _downsample(img, voxel, target_xy):
    f = max(1, int(round(target_xy / voxel[1])))
    z, y, x = img.shape
    y2, x2 = y // f * f, x // f * f
    small = img[:, :y2, :x2].reshape(z, y2 // f, f, x2 // f, f).mean((2, 4))
    return small, (voxel[0], voxel[1] * f, voxel[2] * f), f


def _upsample(labels, f, shape):
    big = np.repeat(np.repeat(labels, f, 1), f, 2)
    pad = [(0, s - b) for s, b in zip(shape, big.shape)]
    return np.pad(big, pad, mode="edge")


def _clean(labels, voxel, min_volume):
    """Drop objects under min_volume um3; keep each label's largest component."""
    out = np.zeros_like(labels)
    n = 0
    for r in regionprops(labels):
        comp, k = ndi.label(r.image)
        if k > 1:
            comp = comp == 1 + np.argmax(np.bincount(comp.ravel())[1:])
        else:
            comp = comp > 0
        if comp.sum() * np.prod(voxel) >= min_volume:
            n += 1
            out[r.slice][comp] = n
    return out


def segment_classical(img, voxel, diameter=7.0, target_xy=0.24, min_volume=40.0):
    """Local threshold, then watershed seeded on smoothed distance + intensity.

    diameter: typical in-plane nuclear diameter, um.
    """
    small, vox, f = _downsample(img, voxel, target_xy)
    # log makes dim suprabasal and bright basal nuclei comparable
    log = np.log(ndi.gaussian_filter(small, [0.5 / v for v in vox]) + 1)
    block = int(2 * diameter / vox[1]) // 2 * 2 + 1
    floor = threshold_otsu(log)
    mask = np.stack([p > threshold_local(p, block, "gaussian") for p in log])
    mask &= log > floor
    mask = ndi.binary_opening(mask, np.ones((1, 3, 3)))
    mask = np.stack([ndi.binary_fill_holes(p) for p in mask])
    dist = ndi.distance_transform_edt(mask, sampling=vox)
    dist = ndi.gaussian_filter(dist, [0.12 * diameter / v for v in vox])
    size = [max(3, int(round(0.55 * diameter / v)) // 2 * 2 + 1) for v in vox]
    peaks = peak_local_max(dist, footprint=np.ones(size), labels=mask.astype(int),
                           threshold_abs=0.12 * diameter, exclude_border=False)
    seeds = np.zeros(mask.shape, int)
    seeds[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    labels = watershed(-dist, seeds, mask=mask)
    return _upsample(_clean(labels, vox, min_volume), f, img.shape).astype(np.int32)


def segment_cellpose(img, voxel, diameter=7.0, target_xy=0.24, min_volume=40.0,
                     model="nuclei", stitch=0.6, cellprob=0.0, gpu=False):
    """Cellpose 3 on every plane, stitched through z by mask overlap (IoU > stitch).

    A low `stitch` glues a suprabasal nucleus to the basal nucleus under it.
    """
    from cellpose import models  # optional dependency

    small, vox, f = _downsample(img, voxel, target_xy)
    log = np.log(small + 1)
    # one intensity scale for the whole stack, so that empty planes stay empty
    lo, hi = np.percentile(log, [1, 99.8])
    norm = np.clip((log - lo) / (hi - lo), 0, 1).astype(np.float32)
    if model in ("nuclei", "cyto3"):
        net = models.CellposeModel(gpu=gpu, model_type=model)
    else:
        net = models.CellposeModel(gpu=gpu, pretrained_model=model)
    masks, *_ = net.eval(norm, channels=[0, 0], diameter=diameter / vox[1], z_axis=0,
                         do_3D=False, stitch_threshold=stitch, normalize=False,
                         cellprob_threshold=cellprob)
    masks = relabel_sequential(masks.astype(int))[0]
    return _upsample(_clean(masks, vox, min_volume), f, img.shape).astype(np.int32)


BACKENDS = {"classical": segment_classical, "cellpose": segment_cellpose}


def match(a, b, iou=0.5):
    """One-to-one matches between two label images at IoU >= iou (needs iou >= 0.5)."""
    if iou < 0.5:
        raise ValueError("Matches are only guaranteed one-to-one for iou >= 0.5.")
    na, nb = int(a.max()), int(b.max())
    joint = np.bincount(a.ravel().astype(np.int64) * (nb + 1) + b.ravel(),
                        minlength=(na + 1) * (nb + 1)).reshape(na + 1, nb + 1)
    inter = joint[1:, 1:]
    union = joint[1:].sum(1)[:, None] + joint[:, 1:].sum(0)[None] - inter
    score = inter / np.maximum(union, 1)
    i, j = np.nonzero(score > iou if iou == 0.5 else score >= iou)
    n_a, n_b = (joint[1:].sum(1) > 0).sum(), (joint[:, 1:].sum(0) > 0).sum()
    return {"pairs": list(zip(i + 1, j + 1)), "iou": score[i, j], "n_a": int(n_a),
            "n_b": int(n_b), "f1": 2 * len(i) / max(1, n_a + n_b)}
