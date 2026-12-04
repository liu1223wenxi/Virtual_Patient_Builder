# Virtual Patient Builder

An educational Windows/Python prototype that converts supplied medical-image
segmentations to patient meshes, exports NVIDIA Patient Digital Twin / OpenUSD
assets, and explores an official Patient Bundle in linked CT and 3D views.

The worked example is TotalSegmentator subject s0011 with liver, heart, spleen and
both kidneys. The masks are supplied data; this project does not predict them.
The first version's implementation is prepared. Final acceptance is established
by running step 14, not by this README.

## Start the application (step 13)

Use your existing activated `isaac` environment from this project directory:

```bat
python app.py
```

No new dependency installation is required in the existing environment. The default
input is the latest successfully checked step 09 Bundle. Configuration is in
`configs/app.json`. The numbered learning scripts remain available.

```bat
python app.py --help
python app.py --bundle "C:\path\to\patient_bundle\patient_twin.yaml"
python app.py --appearance latest
python app.py --appearance "outputs\12_organ_appearance\run_001\appearance_final.json"
python app.py --no-show
```

`--no-show` still renders an offscreen snapshot and needs a working graphics
context; it is not a GUI acceptance test. `--show` overrides a configured
`no_show: true`. Compatible alternate Bundles must meet the reader's native-RAS,
orthogonal-grid, one-to-five named triangular-organ input contract. Only the
worked example has been exercised so far.

## Controls

| Control | Action |
| --- | --- |
| Slice sliders / mouse wheel over CT | Browse shared native IJK coordinates |
| Window / Level sliders | Change CT grayscale display only |
| Left drag in CT | Pan the slice |
| Left / middle drag / wheel in 3D | Rotate / pan / zoom |
| Tab / Shift + left click in 3D | Select by name / nearest visible organ surface |
| C | Move CT cursor near the selected organ's volume centroid |
| P | Cycle the selected organ's color |
| Selected opacity slider / F7 | Independent 3D organ opacity / toggle 0.35 and 1 |
| F1-F5 / F6 | Toggle organs in manifest order / show all |
| F8 | Reset view and this launch's initial appearance |
| F9 | Save SVG screenshot and matching state SVG/CSV/JSON |
| F10 / F11 | Save / reload an appearance preset in this entry point's output group |
| Q / window close | Save final state and finish |

Step 13 writes fresh sessions under `outputs/13_application/run_###/`. F10 creates
loadable appearance JSON and SVG/CSV tables. The latest-preset pointer is specific
to that output group: `app.py --appearance latest` uses step 13 presets. Supply an
explicit path to load a step 12 preset or its automatically saved final appearance.

## Finish acceptance (step 14)

Follow the short walkthrough in [docs/ACCEPTANCE.md](docs/ACCEPTANCE.md) in one
interactive `app.py` session, close the window, then run:

```bat
python scripts\14_finalize_project.py --review
```

It runs automatic checks, reads the app session evidence, and asks five English
questions about observations that require a person. `s` keeps an answer pending.
Reports, tables and the project pipeline SVG are written to
`outputs/14_final_acceptance/run_###/`.

- **PASS**: automatic checks, recorded feature actions and all human checks pass.
- **PENDING**: evidence is missing or an observation was skipped.
- **FAIL**: a check failed or a visual problem was reported.

Without `--review`, human checks remain pending. Exit code 0 can mean PASS or
PENDING; inspect `acceptance_summary.json` for the actual verdict. Exit code 1
means FAIL. The script does not open the viewer, install packages, or change
patient assets.

## Project organization

| Location | Purpose |
| --- | --- |
| `app.py`, `configs/app.json` | Unified launch and explicit configuration |
| `scripts/01_*` through `12_*` | Original learning stages and compatible entry points |
| `scripts/patient_application.py` | Shared application session orchestration |
| `scripts/bundle_reader.py` | Hash-verified CT and physical USD input contract |
| `scripts/patient_viewer.py`, `organ_measurements.py`, `organ_appearance.py` | Native VTK views, selection, geometry and presentation |
| `scripts/14_finalize_project.py`, `tests/test_core.py` | Acceptance evidence and regression checks |
| `outputs/` | Learning SVGs, UTF-8-BOM CSVs, JSON and geometry assets |
| `external/i4h-digital-twin/` | Separate upstream checkout |
| `docs/` | Usage, acceptance, scope and environment record |

See [the user guide](docs/USER_GUIDE.md), [environment notes](docs/ENVIRONMENT.md),
[project summary](docs/PROJECT_SUMMARY.md), and [learning output index](outputs/README.md).

## GitHub repository contents

This repository tracks application and learning code, configuration, tests,
documentation, environment recipes and the `outputs/README.md` index. The
`.gitignore` keeps the upstream checkout, CT/mask data, generated meshes/Bundles,
session records, local environments and `.env` files outside Git history.

A fresh clone therefore needs the separate upstream checkout and a compatible
Patient Bundle, or regenerated learning data, before launching the viewer. See
[environment and recreation notes](docs/ENVIRONMENT.md). Original data and generated
results remain available in the author's local project directories.

## Geometry and display limits

The source NIfTI spatial unit is unknown; the learning pipeline explicitly assumes
mm and records that assumption. This does not establish a new spatial calibration.
The upstream reader declares HU; this project does not independently calibrate it.
CT panels use native IJK planes, not a clinical radiological left/right convention.
Mesh measurements describe complete stored surfaces, including cavity walls.
RAS bounding-box extents are not anatomical diameters.

The application is a Python/VTK desktop script, not an installed or packaged
executable. Two-point distance, clipping, automatic segmentation and synthetic
patients are optional future work. USD and Bundle exports remain in learning
steps 08/09; the viewer does not rewrite original USD materials or CT data.

## Data attribution

TotalSegmentator small dataset v2.0.1, subject s0011. Creator: Jakob Wasserthal,
University Hospital Basel. License: CC BY 4.0.
Source: <https://zenodo.org/records/10047263>. The sample retains its provenance
record and source hashes. Images exported by the learning code are self-contained
SVG only. Structural SVG checks do not replace a check in your PowerPoint version.
