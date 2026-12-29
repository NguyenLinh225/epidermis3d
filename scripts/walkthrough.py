"""Draw docs/walkthrough.png: what each step does, on the K10 stack."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from skimage.segmentation import find_boundaries  # noqa: E402

from epidermis3d.axis import BasalSurface  # noqa: E402
from epidermis3d.io import load_stack  # noqa: E402
from epidermis3d.measure import _core  # noqa: E402

BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#6B6B6B"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=ROOT / "data", type=Path)
    p.add_argument("--out", default=ROOT / "docs" / "walkthrough.png", type=Path)
    a = p.parse_args()
    st = load_stack(a.data / "Fig4B_K10rtta_doxy.tif")
    folder = ROOT / "results" / "k10" / "cellpose"
    lab = tifffile.imread(folder / "labels.tif").astype(int)
    t = pd.read_csv(folder / "nuclei.csv")
    surf = BasalSurface().fit(t.y, t.x, t.z_bottom)
    dz, dy, dx = st.voxel
    log = np.log(st.data[0] + 1)
    lo, hi = np.percentile(log, [1, 99.8])
    img = np.clip((log - lo) / (hi - lo), 0, 1)

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.titlelocation": "left",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "legend.fontsize": 7})
    fig, ax = plt.subplots(2, 3, figsize=(7.2, 5.4), layout="constrained")
    z = 26
    ext = (0, img.shape[2] * dx, img.shape[1] * dy, 0)
    ax[0, 0].imshow(img[z], cmap="gray", extent=ext)
    ax[0, 0].set_title(f"1. Read: H2B-GFP, {z * dz:.0f} \u00b5m deep")
    rng = np.random.default_rng(3)
    colours = np.vstack([[0, 0, 0], plt.cm.hsv(rng.permutation(np.linspace(0, .95, lab.max())))[:, :3]])
    ax[0, 1].imshow(0.45 * np.dstack([img[z]] * 3) + 0.55 * colours[lab[z]], extent=ext)
    ax[0, 1].set_title("2. Segment: one label per nucleus")

    s = ax[0, 2]
    kept = surf.support
    s.scatter(t.x[kept], t.z_bottom[kept], s=14, c=BLUE, label=f"used in the fit ({kept.sum()})")
    s.scatter(t.x[~kept], t.z_bottom[~kept], s=16, c=ORANGE, marker="^",
              label=f"ignored, above it ({(~kept).sum()})")
    xs = np.linspace(0, ext[1], 100)
    s.plot(xs, surf.depth(np.full(100, ext[2] / 2), xs), color="k", ls="--", lw=1)
    s.set_ylim(24, 6)
    s.set_xlabel("x (\u00b5m)"), s.set_ylabel("Underside of nucleus, depth (\u00b5m)")
    s.set_title("3. Fit the basal surface (dashed)")
    s.legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), handletextpad=0.1)

    inner = t[~t.touches_border & (t.layer == "basal")]
    row = inner.loc[inner.marker_ring.idxmax()]
    k = int(row.label)
    pz = int(round(row.z / dz))
    cy, cx, r = int(row.y / dy), int(row.x / dx), 75
    y0, x0 = max(0, cy - r), max(0, cx - r)
    win = (slice(y0, cy + r), slice(x0, cx + r))
    obj = lab == k
    d = ndi.distance_transform_edt(~obj[pz], sampling=(dy, dx))
    ring = (d > 0.3) & (d <= 1.5) & (lab[pz] == 0)
    core = _core(obj, st.voxel, (1.0, 0.3))[pz]
    e2 = (0, img[pz][win].shape[1] * dx, img[pz][win].shape[0] * dy, 0)
    rgb = np.dstack([img[pz][win]] * 3)
    rgb[find_boundaries(core, mode="inner")[win]] = [0.34, 0.71, 0.91]
    ax[1, 0].imshow(rgb, extent=e2)
    ax[1, 0].set_title("4a. Chromatin: inside the blue line")
    m = st.data[1][pz][win]
    m = np.clip((m - np.percentile(m, 1)) / (np.percentile(m, 99.5) - np.percentile(m, 1)), 0, 1)
    rgb = np.dstack([m] * 3)
    rgb[find_boundaries(ring, mode="inner")[win]] = [0.9, 0.62, 0]
    ax[1, 1].imshow(rgb, extent=e2)
    ax[1, 1].set_title("4b. K10: between the orange lines")
    for b in (ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1]):
        b.set_xlabel("\u00b5m")
        for sp in b.spines.values():
            sp.set_visible(False)
    q = ax[1, 2]
    for layer, c, mk in (("basal", BLUE, "o"), ("suprabasal", ORANGE, "^")):
        u = t[t.layer == layer]
        q.scatter(u.height, u.marker_ring, s=14, c=c, marker=mk, label=layer)
    q.scatter([row.height], [row.marker_ring], s=70, facecolors="none", edgecolors="k",
              label="nucleus in 4a and 4b")
    q.set_xlabel("Height above basal surface (\u00b5m)")
    q.set_ylabel("K10 reporter (a.u.)")
    q.set_title("5. One point per nucleus")
    q.legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncols=1, handletextpad=0.1)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(a.out, dpi=300)
    print("fit used", int(kept.sum()), "of", len(t), "rmse", round(surf.rmse, 2),
          "| example nucleus", k, "height", round(row.height, 2), "K10", row.marker_ring)


if __name__ == "__main__":
    main()
