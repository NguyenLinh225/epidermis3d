"""Read ImageJ hyperstacks together with their voxel size."""
from dataclasses import dataclass

import numpy as np
import tifffile


@dataclass
class Stack:
    data: np.ndarray      # (C, Z, Y, X), float32
    voxel: tuple          # (z, y, x) in micrometres


def load_stack(path, voxel=None):
    """Load a Z or ZC TIFF. `voxel` (z, y, x) in um overrides the file's metadata."""
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        axes, data = series.axes, series.asarray()
        meta = tif.imagej_metadata or {}
        tags = tif.pages[0].tags
        if voxel is None:
            if meta.get("unit") not in ("micron", "um", "µm", "\\u00B5m"):
                raise ValueError("No micron calibration in the file: pass voxel=(z, y, x).")
            num_x, den_x = tags["XResolution"].value
            num_y, den_y = tags["YResolution"].value
            if "spacing" not in meta:
                raise ValueError("No z spacing in the file: pass voxel=(z, y, x).")
            voxel = (float(meta["spacing"]), den_y / num_y, den_x / num_x)
    if "C" not in axes:
        data, axes = data[None], "C" + axes
    if sorted(axes) != sorted("CZYX"):
        raise ValueError(f"Expected a single-timepoint z-stack, got axes {axes}.")
    data = np.moveaxis(data, [axes.index(a) for a in "CZYX"], range(4))
    return Stack(data.astype(np.float32), tuple(voxel))
