# Unified application guide

Run `python app.py` from the project root in the existing `isaac` environment.
The application uses the same viewer implementation as the step 12 entry point.
Earlier output directories are preserved.

## Configuration and input selection

`configs/app.json` defines the default Bundle, initial appearance, interactive
mode and window size. Unknown fields and invalid values produce an error.
Paths in configuration are relative to the project root. Paths supplied as
command-line overrides are relative to your current working directory. The
`--config` path itself follows normal command-line path rules.

| Field | Values |
| --- | --- |
| `schema_version` | Integer 1 |
| `bundle` | `latest` or a compatible patient manifest / Bundle directory |
| `appearance` | `default`, `latest`, or an appearance JSON path |
| `no_show` | Boolean; false opens the native viewer |
| `window_size` | Integer width/height; at least 1200x900, at most 3840x2160 |

`latest` Bundle resolves through the successful step 09 pointer. `default`
appearance uses the Bundle's existing colors, enabled flags, liver opacity 0.35
and opacity 1 for other organs. `latest` appearance requires a previous F10 save
in `outputs/13_application/`. A step 12 final appearance can be supplied by explicit
path. No appearance changes are silently carried over between sessions.

To switch patient data, close the window and launch again with `--bundle`.
This first version does not offer an in-window file picker or arbitrary DICOM
loading. The Bundle reader validates stored units, RAS frame, orthogonal voxel
axes, CT hash, named triangle meshes and self-contained USD layers.

## Understand the linked views

Axial fixes k, coronal fixes j and sagittal fixes i. The cyan crosshairs and 3D
sphere share one voxel-center position. The full affine maps IJK to patient RAS
mm. Plane rectangles are geometric guides over the organ bounds, not CT textures.
An organ may legitimately have no contour on the selected plane.

Window and level change only displayed grayscale. The black endpoint is L-W/2
and white is L+W/2. Initial settings use sampled P1-P99. C moves the cursor to the
nearest in-bounds voxel center to an organ's volume centroid; a nonconvex organ's
centroid need not lie inside it.

Tab selects named organs even when hidden. Shift+click picks the nearest visible
3D surface, so a translucent liver can be picked in front of a deeper organ.
Hide the nearer organ or use Tab for an unambiguous name. Measurements use the
whole saved mesh and do not depend on the camera, visibility, opacity or slices.

## Save views and reusable appearance

- F9 saves the four-view SVG plus matching state SVG, CSV and JSON. It records
  appearance, cursor, window/level, measurements and 3D camera values.
- F10 saves a display-only preset and its SVG/CSV table. F11 fully validates and
  restores the latest explicitly saved preset in this application's output group.
- Closing saves `appearance_final.json`, which is loadable by explicit path,
  plus final state, interaction events and the session summary. It does not change
  the latest explicitly F10-saved preset.
- F8 restores this launch's initial display and appearance. It does not mean
  reload the last F10 save; that is F11.

Appearance presets contain organ names, six-digit hex colors, opacity and
visibility. They do not contain CT, geometry, registration, cursor or camera.
Snapshot state JSON is a record, not a replayable session file. The two JSON
formats are deliberately validated separately.

## Output locations and troubleshooting

Every app launch uses `outputs/13_application/run_###/`. The configuration and
content-based input identity are recorded in `application_session.json` along with
actual Python/runtime versions and completion status. Color/opacity edits are
checked against original loaded mesh geometry after closing.

If `--appearance latest` fails, first save with F10 or use an exact JSON path.
If the default Bundle is missing, run step 09 or specify `--bundle`. A stale
`starting` status after a native crash is not a completed session. Rendering,
including `--no-show`, needs a working graphics context. Use opaque views or
hide nearer organs if translucency ordering is unclear on your driver.

For acceptance, perform the complete walkthrough in one new interactive session.
The report reads that session's evidence rather than merging unrelated runs.
