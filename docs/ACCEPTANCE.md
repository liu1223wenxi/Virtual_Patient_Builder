# Final acceptance walkthrough

These are the final two stages: step 13 is the unified application, and step 14
checks the result and generates the project summary. No new installation is
needed in the existing environment.

## Step 13: one complete interactive session

```bat
python app.py
```

Perform all of these actions in the same session:

1. Move at least one CT slice slider and inspect all three linked views.
2. Rotate, pan and zoom the 3D scene. Try Shift+click on a visible organ, then Tab
   to select heart or a kidney. Verify that the selected name and box agree.
3. Press C. Check that the selected organ and CT contours agree spatially.
4. Press P to change the selected organ's color. Move Selected opacity or press F7.
   Select another organ and check that it retained its own appearance.
5. Press an F1-F5 key to hide an organ. Use F6 to restore all.
6. Press F10 to save the display scheme. Change color or opacity again, then F11
   to restore it. Verify the saved values visibly return.
7. Press F9 to save a manual SVG view. Check that controls and labels are readable.
8. Close with Q or the window close button. Let final records finish writing.
9. Insert the manual screenshot SVG and a table SVG (such as
   `whole_organ_measurements.svg`) from this run into PowerPoint. Check appearance.

F1-F5 order follows the loaded manifest; the terminal and `organ_controls.svg`
show the mapping. This worked example lists liver, heart, spleen and both kidneys.

## Step 14: automatic checks plus your observations

```bat
python scripts\14_finalize_project.py --review
```

The script checks the latest unified app session for the same content-based
Bundle identity. It runs the core regression suite, `pip check`, official CT
hash/geometry checks, a coordinate numerical roundtrip, a real preset-file
roundtrip, saved SVG structure checks and final-state consistency. It records
actual dependency versions, source code hashes and the upstream checkout HEAD.

Five English questions ask about spatial display, navigation/selection, layout,
preset restoration and PowerPoint appearance. Answer `y` for observed success,
`n` for an observed problem, or `s` to leave it pending. Reports are not marked
complete just because an unobserved test was skipped.

If you only want the automatic report first:

```bat
python scripts\14_finalize_project.py
```

The overall result will remain PENDING until all evidence and manual checks are
present. Every report is fresh; without `--review`, previous answers are not
silently reused. To inspect a different compatible Bundle or an exact app session:

```bat
python scripts\14_finalize_project.py --bundle "C:\path\to\patient_twin.yaml" --session "C:\path\to\run_001" --review
```

## Read the result

Open `outputs/14_final_acceptance/run_###/acceptance_summary.svg` and its JSON.

| Status | Interpretation |
| --- | --- |
| PASS | All automatic checks, nine recorded feature actions and five human checks passed |
| PENDING | Missing app session, missing recorded actions, offscreen-only session, or unanswered human checks |
| FAIL | A data/code/environment check failed, the session used a different Bundle, or a visual problem was reported |

Interaction logs confirm handler use, not visual correctness. Missing interactions
are not automatically software failures. To finish pending feature actions, repeat
the full walkthrough in a fresh app session and rerun step 14 with `--review`.
If a real problem is found, keep the report and correct it before repeating.

Exit code 1 means FAIL. Exit code 0 means a report was generated without failed
checks and can still mean PENDING. Do not use the exit code alone as a release gate.

## Learning outputs

- `project_pipeline.svg`: the implementation path from source data to final review.
- `project_scope.svg/CSV`: implemented features, explicit limits and optional future work.
- `whole_organ_measurements.svg/CSV`: complete saved mesh measurements.
- `automatic_checks.svg/CSV`, `interaction_evidence.svg/CSV`, `manual_review.svg/CSV`:
  separate machine evidence, recorded actions and actual human observations.
- `environment_versions.svg/CSV`, `source_code_hashes.svg/CSV`, `core_tests.txt`,
  `pip_check.txt`: reproducibility and diagnostic records.
- `acceptance_preset_roundtrip.json`: a real display-only roundtrip artifact, not a
  new patient model. `manual_review.json` records your answers for this exact report.

PASS applies to this educational prototype and tested input, not clinical use,
other patient cohorts, independently verified calibration or guaranteed behavior
on another graphics driver.
