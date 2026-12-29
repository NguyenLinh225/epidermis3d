"""Rebuild everything in results/ from the downloaded data, with one set of parameters."""
import argparse
import json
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

from epidermis3d.__main__ import run  # noqa: E402
from epidermis3d.segment import match  # noqa: E402

BASAL, SUPRA = "#0072B2", "#D55E00"
RUNS = {
    "k10": ("Fig4B_K10rtta_doxy.tif", dict(nuclear=0, marker=1, marker_name="K10 reporter")),
    # This file has no calibration. 0.08 x 0.08 x 0.5 um is the value in the paper's Methods.
    "collagen": ("Fig1H_Cdkn1b_wt_day1.tif", dict(nuclear=1, collagen=0, voxel=(0.5, 0.08, 0.08))),
}


def author_histograms(path):
    """Fig. 2C source data: 3 mice per layer. Row k is the bin that ends at 10 k."""
    raw = pd.read_excel(path, sheet_name="Panel C", header=None).iloc[1:].astype(float)
    return {"basal": raw.iloc[1:, 1:4].to_numpy(), "suprabasal": raw.iloc[1:, 4:7].to_numpy()}


def our_histograms(folder):
    t = pd.read_csv(folder / "nuclei.csv")
    h = pd.read_csv(folder / "chromatin_histograms.csv").drop(columns="label").to_numpy()
    ok = ~t.touches_border & t.compaction_mean.notna()
    return {k: h[(ok & (t.layer == k)).to_numpy()] for k in ("basal", "suprabasal")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=ROOT / "data", type=Path)
    p.add_argument("--out", default=ROOT / "results", type=Path)
    a = p.parse_args()

    summaries = {}
    for name, (file, kw) in RUNS.items():
        for backend in ("cellpose", "classical"):
            summaries[f"{name}/{backend}"] = run(a.data / file, a.out / name / backend,
                                                 backend=backend, **kw)
            print("done", name, backend, flush=True)

    rows, mid = [], np.arange(26) * 10 + 5
    author = author_histograms(a.data / "Figure_2.xlsx")
    for name in RUNS:
        lab = [tifffile.imread(a.out / name / b / "labels.tif") for b in ("cellpose", "classical")]
        m = match(*lab)
        rows.append(dict(stack=name, check="nuclei matched by both back ends (IoU > 0.5), F1",
                         value=round(m["f1"], 3), n=f"{m['n_a']} vs {m['n_b']} nuclei"))
    for name in RUNS:
        ours = our_histograms(a.out / name / "cellpose")
        for layer in ours:
            r = np.corrcoef(ours[layer].mean(0), author[layer].mean(1))[0, 1]
            level = (mid * ours[layer].mean(0)).sum() / 100
            ref = (mid * author[layer].mean(1)).sum() / author[layer].mean(1).sum()
            n = f"{len(ours[layer])} nuclei"
            rows += [dict(stack=name, check=f"{layer} chromatin profile vs authors, Pearson r",
                          value=round(r, 3), n=n),
                     dict(stack=name, check=f"{layer} mean chromatin level (authors {ref:.1f})",
                          value=round(level, 1), n=n)]
    for b in ("cellpose", "classical"):
        g = summaries[f"collagen/{b}"]["collagen_minus_surface_um"]
        rows.append(dict(stack="collagen", check=f"collagen depth minus fitted surface, um ({b})",
                         value=g["median"], n=f"SD {g['sd']}, {g['tiles']} tiles"))
        rows.append(dict(stack="k10", check=f"height vs K10 within basal layer, Spearman ({b})",
                         value=summaries[f"k10/{b}"]["basal_spearman_height_vs_marker"],
                         n=f"{summaries[f'k10/{b}']['n_basal']} nuclei, one field"))
    checks = pd.DataFrame(rows)
    checks.to_csv(a.out / "checks.csv", index=False)
    (a.out / "summaries.json").write_text(json.dumps(summaries, indent=2))
    print(checks.to_string())

    with matplotlib.rc_context({"font.size": 8, "axes.titlesize": 8, "axes.titlelocation": "left",
                                "axes.spines.top": False, "axes.spines.right": False,
                                "legend.frameon": False, "legend.fontsize": 7,
                                "xtick.labelsize": 7, "ytick.labelsize": 7}):
        fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.8), layout="constrained")
        gap = pd.read_csv(a.out / "collagen" / "cellpose" / "collagen_check.csv")
        ax[0].hist(gap.collagen_z - gap.surface_z, bins=np.arange(-4, 4.1, 0.25), color="#6B6B6B")
        ax[0].axvline(0, color="k", lw=0.8, ls="--")
        ax[0].set_xlabel("Collagen depth − fitted surface (µm)")
        ax[0].set_ylabel("4 µm tiles")
        ax[0].set_title("Surface fitted from nuclei\nvs collagen signal")
        ours = our_histograms(a.out / "collagen" / "cellpose")
        for axis, layer, colour in ((ax[1], "basal", BASAL), (ax[2], "suprabasal", SUPRA)):
            axis.fill_between(mid, author[layer].min(1), author[layer].max(1), color="0.8", lw=0,
                              label="May et al., range of 3 mice")
            axis.plot(mid, ours[layer].mean(0), color=colour,
                      label=f"this pipeline, {len(ours[layer])} nuclei")
            axis.set_xlabel("Normalised H2B-GFP intensity")
            axis.set_ylabel("% of nuclear volume")
            axis.set_ylim(0, 13)
            axis.set_title(f"{layer.capitalize()} nuclei:\nchromatin profile")
            axis.legend(loc="upper right")
        fig.savefig(a.out / "validation.png", dpi=300)


if __name__ == "__main__":
    main()
