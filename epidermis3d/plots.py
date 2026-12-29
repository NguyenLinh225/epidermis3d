"""Two figures per stack: segmentation QC, and measurements along the axis."""
import matplotlib.pyplot as plt
import numpy as np
from skimage.segmentation import find_boundaries

BASAL, SUPRA = "#0072B2", "#D55E00"


def _norm(img, lo=1, hi=99.8):
    a, b = np.percentile(img, [lo, hi])
    return np.clip((img - a) / (b - a), 0, 1)


def _outline(gray, labels, layer_of):
    rgb = np.dstack([gray] * 3)
    edge = find_boundaries(labels, mode="inner")
    lut = np.zeros((max(int(labels.max()), max(layer_of, default=0)) + 1, 3))
    for lab, layer in layer_of.items():
        c = BASAL if layer == "basal" else SUPRA
        lut[lab] = [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    rgb[edge] = lut[labels[edge]]
    return rgb


def qc_figure(stack, labels, table, surface, nuclear_ch=0, collagen=None, n_planes=4):
    dz, dy, dx = stack.voxel
    img = _norm(np.log(stack.data[nuclear_ch] + 1))
    layers = dict(zip(table.label, table.layer))
    lo, hi = np.percentile(table.z, [4, 90])
    planes = np.linspace(lo / dz, hi / dz, n_planes).round().astype(int)
    w, h = img.shape[2] * dx, img.shape[1] * dy
    fig = plt.figure(figsize=(7.2, 4.4), layout="constrained")
    grid = fig.add_gridspec(2, n_planes, height_ratios=[1.0, 1.05])
    for i, z in enumerate(planes):
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(_outline(img[z], labels[z], layers), extent=(0, w, h, 0))
        ax.set_title(f"{z * dz:.0f} µm deep")
        ax.set_xticks([]), ax.set_yticks([])
    ax.plot([w - 13, w - 3], [h - 3] * 2, color="w", lw=2.5)
    ax.text(w - 8, h - 5, "10 µm", color="w", ha="center", va="bottom", fontsize=7)
    ax = fig.add_subplot(grid[1, :])
    y = img.shape[1] // 2
    ax.imshow(_outline(img[:, y], labels[:, y], layers), aspect="equal",
              extent=(0, w, img.shape[0] * dz, 0), interpolation="nearest")
    xs = np.linspace(0, w, 200)
    ax.plot(xs, surface.depth(np.full(200, y * dy), xs), color="w", ls="--", lw=1.2)
    title = "Cross-section: basal nuclei blue, suprabasal orange, fitted basal surface dashed"
    if collagen is not None:
        cy, cx, cz = collagen
        near = np.abs(cy - y * dy) == np.abs(cy - y * dy).min()
        ax.plot(cx[near], cz[near], ls="none", marker="D", ms=3, color="#F0E442")
        title += ", collagen start yellow"
    ax.set_xlabel("x (µm)"), ax.set_ylabel("Depth (µm)")
    ax.set_title(title)
    return fig


def axis_figure(table, marker_name="Marker"):
    whole = table[~table.touches_border]
    cols = [("max_area_xy", "Largest xy area (µm²)", whole),
            ("compaction_mean", "Chromatin level (0–255)", whole),
            ("marker_ring", f"{marker_name}, perinuclear (a.u.)", table)]
    cols = [c for c in cols if c[0] in table]
    fig, axes = plt.subplots(1, len(cols), figsize=(2.4 * len(cols), 2.7), layout="constrained")
    for ax, (col, label, t) in zip(axes, cols):
        for layer, colour, mark in (("basal", BASAL, "o"), ("suprabasal", SUPRA, "^")):
            s = t[(t.layer == layer) & t[col].notna()]
            ax.scatter(s.height, s[col], s=14, c=colour, marker=mark, alpha=0.75, lw=0,
                       label=f"{layer} (n={len(s)})")
        ax.set_xlabel("Height above basal surface (µm)")
        ax.set_ylabel(label)
        ax.margins(0.06)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), handletextpad=0.1)
    return fig
