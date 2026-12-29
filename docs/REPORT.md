# How epidermis3d works

A full walk through the project: the question, the data, what each part of the
code does and why, the results, and what they do not show.

**Contents:** [Question](#1-question) · [Data](#2-data) · [Tools](#3-tools) ·
[The code, step by step](#4-the-code-step-by-step) · [Results](#5-results) ·
[Checks](#6-checks) · [Limits](#7-limits) · [Decisions](#8-decisions-and-what-they-rest-on) ·
[Next steps](#9-next-steps)

## 1. Question

Epidermis renews from the bottom up. Stem cells sit on the basement membrane;
as cells differentiate they leave it and move towards the surface. A cell's
**height above the basement membrane** is therefore a natural axis for asking
how nuclei, chromatin and markers change with differentiation.

A single 2D image cannot give that height: tissue is tilted and curved, so the
same optical plane cuts basal cells in one corner and suprabasal cells in
another. The aim here is to go from a raw 3D stack to **one row per nucleus,
with its height in micrometres** and its measurements.

## 2. Data

Two stacks from [May et al., *eLife* 2023](https://doi.org/10.7554/eLife.83444),
[Zenodo 7650454](https://doi.org/10.5281/zenodo.7650454) (CC0). Live mouse ear
skin, two-photon microscopy, nuclei labelled by H2B-GFP.

| Name here | File | Second channel | Size (z, y, x) |
|---|---|---|---|
| K10 stack | `Fig4B_K10rtta_doxy.tif` | reporter of keratin-10 expression, an early marker of differentiation | 58 × 627 × 627 |
| Collagen stack | `Fig1H_Cdkn1b_wt_day1.tif` | dermal collagen (second harmonic signal) | 58 × 1104 × 1104 |

Voxels are 0.5 µm deep and 0.08 µm wide. In both, plane 0 is the skin surface.

## 3. Tools

| Job | Tool |
|---|---|
| Read TIFF files and their scale | `tifffile` |
| Segment nuclei | **Cellpose 3**, `nuclei` model (a pretrained neural network; not retrained here) |
| Second, independent segmentation | `scikit-image` and `scipy.ndimage`: local threshold and watershed |
| Fit the surface, measure | `numpy`, `scipy`, `pandas` |
| Figures | `matplotlib` |
| First look without Python | a Fiji/ImageJ macro |

No statistical model or machine learning beyond Cellpose is used.

## 4. The code, step by step

![Walkthrough](walkthrough.png)

*Each step on the K10 stack. 3: every point is one nucleus. 4a and 4b show the
same nucleus, circled in 5. Drawn by [`scripts/walkthrough.py`](../scripts/walkthrough.py).*

`run()` in [`__main__.py`](../epidermis3d/__main__.py) calls the steps in order.

### Step 1. Read the stack: [`io.py`](../epidermis3d/io.py)

`load_stack` returns the image as (channel, z, y, x) and the voxel size in
micrometres. If the file has no calibration it **stops with an error** rather
than assume one, because every later number depends on it.

### Step 2. Segment nuclei: [`segment.py`](../epidermis3d/segment.py)

The image is first averaged in blocks of 3 × 3 pixels and log-transformed. This
makes it faster, and lets dim suprabasal and bright basal nuclei be found with
the same settings. The labels are then enlarged back, so **intensities are always
measured on the original pixels**.

*Cellpose* (`segment_cellpose`) outlines nuclei in each plane, then joins outlines
in neighbouring planes into one 3D object if they overlap enough (`stitch`, the
intersection over union, IoU). The value matters: at 0.3, two objects in the K10
stack spanned more than 13 µm, which are nuclei of different layers glued
together; at 0.6 none did; at 0.7 nuclei began to break into thin slices.

*Classical* (`segment_classical`) keeps pixels brighter than their neighbourhood,
measures how far each lies from the edge of the bright region, and grows one
object from each peak of that distance (watershed). It shares no segmentation
step with Cellpose, so agreement between the two means something.

`_clean` removes objects under 40 µm³ and stray fragments. `match` pairs the
objects of two segmentations that overlap with IoU above 0.5.

### Step 3. Find the basal surface: [`axis.py`](../epidermis3d/axis.py)

`BasalSurface.fit` takes the lowest point of every nucleus and:

1. fits a smooth quadratic surface through all of them by least squares;
2. drops nuclei whose underside is more than 2 µm **above** the surface;
3. refits, and repeats until the set of nuclei stops changing.

Suprabasal nuclei are always above the basal layer, never below it. Dropping only
points above the fit therefore walks the surface down to the lowest layer. In the
K10 stack, 44 of 59 nuclei remain, and their undersides scatter 0.96 µm around it.

`height` is the distance from a nucleus' centre to the surface **along the
surface's own normal**, so a tilted sample does not distort it.

`collagen_depth` finds, in each 4 µm square, the depth at which collagen signal
reaches half its maximum. The fit never uses it; it exists only to test the fit.

### Step 4. Measure each nucleus: [`measure.py`](../epidermis3d/measure.py)

| Column | Meaning |
|---|---|
| `volume`, `max_area_xy`, `z_extent` | size in µm³, µm², µm |
| `axis_major`, `axis_minor` | longest and shortest axis of the matching ellipsoid |
| `compaction_mean` | mean of the chromatin profile, 0–255 (below) |
| `marker_ring` | median marker signal around the nucleus |
| `height` | distance above the basal surface, µm |
| `touches_border` | cut by the image edge; left out of size and chromatin summaries |

**Chromatin profile** (`compaction_histogram`), after May et al.: each nucleus is
rescaled between its own darkest and brightest 0.1 %, and its voxels are counted
in 26 intensity bins. Overall brightness cancels out; how H2B signal is
*distributed* remains. The blurred outer rim is removed first (`_core`).

**Marker** (`_ring_median`): the K10 reporter fills the cytoplasm, so it is read
in a ring 0.3–1.5 µm outside the nucleus, skipping pixels of other nuclei. The
median resists a few bright pixels.

### Step 5. Save and draw: [`plots.py`](../epidermis3d/plots.py)

Tables, a label image that opens in Fiji with its scale, and two figures: `qc.png`
to judge the segmentation by eye, `axis.png` for the measurements.

### Around the package

| File | Job |
|---|---|
| [`scripts/download_data.py`](../scripts/download_data.py) | fetch the data, resuming when the connection drops |
| [`scripts/reproduce.py`](../scripts/reproduce.py) | both stacks, both segmentations, all comparisons |
| [`tests/test_pipeline.py`](../tests/test_pipeline.py) | nine tests, most on an artificial tissue with known answers |
| [`fiji/quick_look.ijm`](../fiji/quick_look.ijm) | projection, cross-section and depth profile in Fiji |

## 5. Results

Medians of nuclei not cut by the image edge, Cellpose segmentation:

| | K10 stack, basal (32) | suprabasal (4) | Collagen stack, basal (82) | suprabasal (42) |
|---|---:|---:|---:|---:|
| Largest xy area (µm²) | 32 | 73 | 36 | 58 |
| Volume (µm³) | 220 | 382 | 261 | 339 |
| Chromatin level (0–255) | 115 | 87 | 111 | 83 |

Suprabasal nuclei are larger in plan view, and their chromatin profile is shifted
to lower values, in both stacks. Within the basal layer, nuclei that sit higher
have more K10 signal (Spearman 0.46; 49 nuclei).

![Measurements along the axis](../results/k10/cellpose/axis.png)

These describe two fields of view. They are not a test of a hypothesis: nuclei in
one field are not independent, and no p-values are given.

## 6. Checks

![Validation](../results/validation.png)

- **Surface against collagen.** Median difference −0.42 µm, SD 0.85 µm, over 483
  squares: about one z step. The surface found from nuclei alone lies at the
  dermal boundary.
- **Chromatin against the authors' table.** Shapes agree (r = 0.89 basal, 0.95
  suprabasal). Levels do not fully: 109.8 against 98.9 for basal nuclei.
- **Two segmentations.** F1 0.84 (K10 stack) and 0.76 (collagen stack). Much of
  the gap in the second is the classical method taking autofluorescent surface
  cells for nuclei.
- **Artificial tissue.** Two layers of ellipsoids above a tilted plane: every
  nucleus is found, and heights are recovered within 0.7 µm.

## 7. Limits

- No hand-drawn 3D masks, so segmentation accuracy itself is unknown.
- One field of view per stack, and only four whole suprabasal nuclei in the K10 stack.
- 7 of 159 objects in the collagen stack are taller than 14 µm and are probably merged.
- Two-photon blur stretches nuclei in z, so volumes are upper estimates.
- The missing low-intensity shoulder in the chromatin profile is unexplained. The
  removed rim is a likely cause, not a tested one.
- A quadratic surface suits flat interfollicular epidermis. It would fail at hair
  follicles, rete ridges or a wound edge.

## 8. Decisions and what they rest on

| Choice | Value | Basis |
|---|---|---|
| Nuclear diameter | 7 µm | typical size in these images |
| Stitching overlap | 0.6 | compared 0.3 to 0.7 on the K10 stack |
| Surface tolerance | 2 µm | chosen by hand, about four z steps |
| Basal cut-off | 8 µm | by eye on the K10 stack, reused unchanged |
| K10-positive threshold | none | three automatic methods called 11 to 38 of 49 basal nuclei positive, so no call is made |
| Voxel size, collagen stack | 0.08 × 0.08 × 0.5 µm | from the paper; the file has none |

## 9. Next steps

1. Outline about 30 nuclei by hand in 3D and score both segmentations.
2. Run more fields and animals, and compare animals rather than nuclei.
3. Replace the quadratic surface with a local one for curved tissue.
4. Add a membrane channel, to measure cell shape and orientation as well.

## Credits

Data: May D, Yun S, Gonzalez DG, et al. *eLife* 2023;12:e83444. Cellpose: Stringer
C, et al. *Nature Methods* 2021. Code and report written with the help of Claude
(Anthropic).
