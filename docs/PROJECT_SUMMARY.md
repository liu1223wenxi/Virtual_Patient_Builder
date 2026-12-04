# First-version project summary

This project now has a complete implementation path for a worked virtual-patient
example: native CT and supplied masks, quantitative inspection, surface extraction,
smoothing/decimation experiments, five named organs, NVIDIA Patient Digital Twin,
OpenUSD geometry, official CT-plus-anatomy Bundle and a unified interactive viewer.
Final acceptance is still determined by running the prepared step 14 workflow.

## What was learned and implemented

| Learning stages | Main result |
| --- | --- |
| 01-04 | CT arrays, affine coordinates, native axes, slice/mask overlays and voxel-volume statistics |
| 05-07 | Marching Cubes, closed shells, cavity winding, surface processing tradeoffs and a five-organ scene |
| 08-09 | Named anatomy, meter/mm conventions, USD geometry/material roundtrip, CT attachment and Patient Bundle |
| 10-12 | Linked CT/3D views, organ selection, complete-mesh measurement, per-organ appearance and reusable presets |
| 13 | One app.py entry point, configuration, actual input/environment records and retained learning scripts |
| 14 | Automated checks, interaction evidence, explicit human review, SVG project summary and reproducibility records |

The subject is s0011. Its supplied segmentation includes the five selected organs;
the project did not generate those labels. MRI, automatic segmentation, new patient
data and generative AI remain optional extensions.

## Baseline geometry observed through step 12

| Organ | Mesh volume (mL) | Total surface area (cm2) |
| --- | ---: | ---: |
| Liver | 1956.398625 | 1305.669653 |
| Heart | 498.119344 | 535.787513 |
| Spleen | 188.447203 | 246.651035 |
| Left kidney | 154.428469 | 242.544212 |
| Right kidney | 155.910656 | 243.524819 |

These are measurements of the actual baseline mesh Bundle used in the worked
example, conditional on the explicit mm interpretation. Area includes internal
surfaces, and inward cavity shells subtract volume. They differ from mask voxel
volumes. Step 14 recomputes tables for its selected Bundle rather than assuming
these reference values apply to every input.

The liver smoothing experiment supported keeping baseline geometry as the
reference and using a smoothed/simplified alternative for interactive display
when appropriate. Topology counts alone did not guarantee preservation of tiny
internal cavities. The Bundle used through step 12 retained baseline meshes.

## First-version boundary

The application is a Python/VTK desktop viewer with CLI/config input selection,
not a packaged executable. It supports compatible native-RAS orthogonal CT grids
and one to five named triangle meshes. Other patient inputs have not been
validated. Appearance presets transfer only display values to matching organ
names; they do not transfer anatomy, patient alignment or camera state.

USD and Bundle export are implemented in learning steps 08/09. app.py reads them
without rewriting their geometry, material records or CT data. Session state is
recorded but full state replay, in-window file browsing, two-point measurements,
3D clipping and synthetic patients are not implemented in this first version.

The source NIfTI unit is unknown and explicitly interpreted as mm. The upstream
reader declares HU without an independent calibration check here. Numerical
roundtrip and geometry checks are technical evidence, not clinical validation.

## Completion evidence

Use the step 13/14 walkthrough. The generated report separates automated
correctness checks, observed handler events and your visual confirmations.
Pending observations stay pending. The current project's final completion claim
should use `outputs/14_final_acceptance/.../acceptance_summary.json`, not the mere
presence of code or successful generation of a screenshot.
