# epidermis3d

3D image analysis of stratified epidermis: segment every nucleus through the
layers, find the basal surface, and read nuclear shape, chromatin and a
differentiation marker against **height above that surface**, in micrometres.

Tested on public intravital two-photon stacks of mouse ear skin from
[May et al., *eLife* 2023](https://doi.org/10.7554/eLife.83444)
([data, CC0](https://doi.org/10.5281/zenodo.7650454)).

**Full explanation of the code, choices and results: [docs/REPORT.md](docs/REPORT.md).**

![Segmentation and basal surface](results/collagen/cellpose/qc.png)

**One stack, start to finish.** Top: nuclei at four depths. Bottom: cross-section
with basal nuclei (blue), suprabasal nuclei (orange), the surface fitted from
nuclei alone (dashed), and where dermal collagen actually starts (yellow).

## What it finds

![Measurements along the axis](results/k10/cellpose/axis.png)

Moving up from the basal surface, nuclei become larger in plan view, their
chromatin profile shifts to lower values, and the K10 reporter rises. Within the
basal layer, height and K10 signal already go together (Spearman 0.46 with
Cellpose, 0.41 with the classical back end; 49 and 46 nuclei).

This is **one field of view per stack**. Nuclei in a field are not independent
replicates, so no p-values are given. Read it as a demonstration, not a finding.

## How far can it be trusted?

![Validation](results/validation.png)

| Check | Result |
|---|---|
| Fitted basal surface against the collagen signal, which the fit never sees | median −0.42 µm, SD 0.85 µm (483 tiles; z step 0.5 µm) |
| Chromatin profile against the authors' own table (3 mice), basal nuclei | r = 0.89, but mean level too high: 109.8 vs 98.9 |
| The same, suprabasal nuclei | r = 0.95, mean level 82.9 vs 77.4 |
| Nuclei found by both segmentations (IoU > 0.5) | F1 0.84 (K10 stack), 0.76 (collagen stack) |
| Synthetic tissue with a known answer | 9 unit tests |

All values: [`results/checks.csv`](results/checks.csv).

**Known limits**

- **No manual ground truth.** The two segmentations agree with each other to the
  degree shown; neither has been scored against hand-drawn 3D masks.
- **Prefer Cellpose.** The classical back end mistakes autofluorescent cornified
  cells at the tissue surface for nuclei (206 objects against 159 in the collagen
  stack; see its [`qc.png`](results/collagen/classical/qc.png)). It is kept as a
  fast, dependency-light cross-check of the lower layers.
- **Chromatin profiles miss part of the low-intensity shoulder** in the authors'
  data. A likely reason is that a blurred rim (1.0 µm in z, 0.3 µm in xy) is
  removed here and nuclei were outlined in Imaris there. This has not been tested.
- **Touching nuclei stacked in z** can still be merged or split: 7 of 159 objects
  in the collagen stack are taller than 14 µm.
- **Volumes are upper estimates**, because two-photon blur stretches nuclei in z.
- **No K10-positive / negative call.** Three automatic thresholds were tried and
  the positive fraction changed with the method and the segmentation, so only the
  continuous signal is reported.
- **"Basal" means centred less than 8 µm above the surface**, a cut-off chosen by
  eye on the K10 stack and kept for the other. Change it with `--basal-max-height`.
- **The collagen stack carries no calibration.** The voxel size in the paper's
  Methods (0.08 × 0.08 × 0.5 µm) is assumed.

## Install and run

Python 3.10–3.12.

```bash
pip install -e ".[cellpose,test,reproduce]"
pytest                              # synthetic tissue, seconds
python scripts/download_data.py     # 375 MB from Zenodo
python scripts/reproduce.py         # rebuilds results/, about 5 min on 2 CPU cores
```

On your own stack (TIFF, one time point):

```bash
python -m epidermis3d stack.tif --out my_results --nuclear 0 --marker 1 --marker-name K10
```

Useful options: `--voxel Z Y X` if the file has no calibration, `--apical high` if
the last plane is the tissue surface, `--collagen N` to check the surface against
a collagen channel, `--backend classical` to run without Cellpose.

Output: `nuclei.csv` (one row per nucleus), `labels.tif` (opens in Fiji with its
scale), `chromatin_histograms.csv`, `summary.json`, `qc.png`, `axis.png`.

**First look in Fiji:** [`fiji/quick_look.ijm`](fiji/quick_look.ijm) makes a
maximum projection, a cross-section and an intensity-by-depth table. Its table
matches NumPy on the K10 stack to 0.0001.

## How it works

1. **Segment** ([`segment.py`](epidermis3d/segment.py)). `cellpose`: Cellpose 3
   `nuclei` model on each plane, stitched through z. `classical`: local threshold
   and distance-transform watershed. Both run on a down-sampled copy; intensities
   are always read from the original pixels.
2. **Basal surface** ([`axis.py`](epidermis3d/axis.py)). A quadratic surface
   through the undersides of the nuclei, refitted while dropping nuclei that sit
   above it, until only the lowest layer defines it. Height is measured along the
   surface normal.
3. **Measure** ([`measure.py`](epidermis3d/measure.py)). Shape; the within-nucleus
   chromatin profile of May et al.; and the marker in a ring 0.3–1.5 µm outside
   each nucleus, because K10 is cytoplasmic.

## Credits

Images and Fig. 2C source data: May D, Yun S, Gonzalez DG, et al. *eLife* 2023;12:e83444.
Segmentation model: [Cellpose](https://github.com/MouseLand/cellpose) (Stringer et al. 2021).
Code written with the help of Claude (Anthropic). MIT licence.
