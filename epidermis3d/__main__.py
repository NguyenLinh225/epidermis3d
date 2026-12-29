"""Command line: python -m epidermis3d stack.tif --out results/my_stack"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import tifffile

from . import plots
from .axis import BasalSurface, collagen_depth
from .io import load_stack
from .measure import measure
from .segment import BACKENDS


def run(path, out, backend="cellpose", nuclear=0, marker=None, collagen=None, voxel=None, diameter=7.0,
        apical="low", basal_max_height=8.0, marker_name="Marker"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stack = load_stack(path, voxel)
    labels = BACKENDS[backend](stack.data[nuclear], stack.voxel, diameter=diameter)
    args = (labels, stack.data[nuclear], None if marker is None else stack.data[marker],
            stack.voxel)
    first, _ = measure(*args)
    under = first.z_bottom if apical == "low" else first.z_top
    surface = BasalSurface(apical=apical).fit(first.y, first.x, under)
    table, hist = measure(*args, surface=surface)
    table["layer"] = np.where(table.height < basal_max_height, "basal", "suprabasal")
    basal = table[table.layer == "basal"]
    col = None
    if collagen is not None:
        col = collagen_depth(stack.data[collagen], stack.voxel, apical=apical)
        gap = surface.sign * (col[2] - surface.depth(col[0], col[1]))   # + = collagen deeper

    table.round(4).to_csv(out / "nuclei.csv", index=False)
    pd.DataFrame(hist, columns=[f"bin_{10 * i}" for i in range(hist.shape[1])]).round(4) \
        .assign(label=table.label).to_csv(out / "chromatin_histograms.csv", index=False)
    tifffile.imwrite(out / "labels.tif", labels.astype(np.uint16), imagej=True,
                     resolution=(1 / stack.voxel[2], 1 / stack.voxel[1]),
                     metadata={"spacing": stack.voxel[0], "unit": "um", "axes": "ZYX"},
                     compression="zlib")
    whole = table[~table.touches_border]
    summary = dict(
        file=Path(path).name, backend=backend, voxel_um=list(stack.voxel),
        parameters=dict(diameter=diameter, apical=apical, basal_max_height=basal_max_height),
        n_nuclei=len(table), n_basal=len(basal), n_suprabasal=len(table) - len(basal),
        surface_rmse_um=round(surface.rmse, 3),
        median_whole_nuclei=whole.groupby("layer")[
            ["max_area_xy", "volume", "compaction_mean"]].median().round(2).to_dict("index"))
    if marker is not None:
        summary["basal_spearman_height_vs_marker"] = round(
            float(basal.height.corr(basal.marker_ring, method="spearman")), 3)
    if col is not None:
        summary["collagen_minus_surface_um"] = dict(
            median=round(float(np.median(gap)), 3), sd=round(float(gap.std()), 3),
            tiles=len(gap))
        pd.DataFrame(dict(y=col[0], x=col[1], collagen_z=col[2],
                          surface_z=surface.depth(col[0], col[1]))).round(3) \
            .to_csv(out / "collagen_check.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    with matplotlib.rc_context({"font.size": 8, "axes.titlesize": 8, "axes.titlelocation": "left",
                                "axes.spines.top": False, "axes.spines.right": False,
                                "legend.frameon": False, "legend.fontsize": 7,
                                "xtick.labelsize": 7, "ytick.labelsize": 7}):
        plots.qc_figure(stack, labels, table, surface, nuclear, col).savefig(out / "qc.png", dpi=300)
        plots.axis_figure(table, marker_name).savefig(out / "axis.png", dpi=300)
        plots.plt.close("all")
    return summary


def main():
    p = argparse.ArgumentParser(prog="epidermis3d", description=__doc__)
    p.add_argument("stack")
    p.add_argument("--out", required=True)
    p.add_argument("--backend", choices=sorted(BACKENDS), default="cellpose")
    p.add_argument("--nuclear", type=int, default=0, help="nuclear channel (0-based)")
    p.add_argument("--marker", type=int, help="marker channel (0-based), if any")
    p.add_argument("--collagen", type=int, help="collagen/SHG channel, to check the surface")
    p.add_argument("--marker-name", default="Marker")
    p.add_argument("--voxel", type=float, nargs=3, metavar=("Z", "Y", "X"),
                   help="voxel size in um, if the file has none")
    p.add_argument("--diameter", type=float, default=7.0, help="nuclear diameter, um")
    p.add_argument("--apical", choices=["low", "high"], default="low",
                   help="which end of the stack is the tissue surface")
    p.add_argument("--basal-max-height", type=float, default=8.0,
                   help="nuclei centred below this height (um) are called basal")
    a = vars(p.parse_args())
    print(json.dumps(run(a.pop("stack"), a.pop("out"), **a), indent=2))


if __name__ == "__main__":
    main()
