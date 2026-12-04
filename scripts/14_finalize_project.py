"""Generate final acceptance evidence and a reproducible first-version project summary."""

import argparse
import io
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import subprocess
import sys
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import nibabel as nib
import numpy as np

from acceptance_checks import MANUAL_CHECKS, inspect_session, interaction_evidence, overall_status, resolve_session
from application_config import PROJECT_ROOT, bundle_identity, file_sha256
from bundle_reader import read_bundle
from learning_outputs import configure_figures, output_directory, save_svg, save_table, write_notes
from organ_appearance import default_appearance, preset_document, read_appearance
from organ_measurements import geometry_metrics, save_measurement_outputs
from patient_bundle_learning import new_run_directory


DISTRIBUTIONS = ("numpy", "scipy", "nibabel", "scikit-image", "matplotlib", "vtk", "trimesh",
                 "usd-core", "PyYAML", "patient-digital-twin", "xray-simulator")


def pipeline_figure(directory):
    figure, axis = plt.subplots(figsize=(15, 5))
    axis.set(xlim=(0, 15), ylim=(0, 5))
    axis.set_axis_off()
    labels = ["CT + supplied masks\nNative image grid", "Triangle surfaces\nRAS + explicit mm assumption",
              "Patient Digital Twin\nNamed anatomy", "Patient Bundle\nCT + USD + metadata",
              "Unified app.py\nLinked CT + 3D + presets", "Final acceptance\nData + code + human review"]
    positions = [(0.4, 2.8), (5.4, 2.8), (10.4, 2.8), (10.4, .5), (5.4, .5), (.4, .5)]
    for (x, y), label in zip(positions, labels):
        axis.add_patch(FancyBboxPatch((x, y), 4.2, 1.35, boxstyle="round,pad=.08",
                                     facecolor="#f0f5f8", edgecolor="#28658c", linewidth=1.5))
        axis.text(x + 2.1, y + .675, label, ha="center", va="center", fontsize=12, color="#18384b")
    for start, end in [((4.7, 3.5), (5.25, 3.5)), ((9.7, 3.5), (10.25, 3.5)),
                       ((12.5, 2.65), (12.5, 2.0)), ((10.25, 1.2), (9.7, 1.2)), ((5.25, 1.2), (4.7, 1.2))]:
        axis.add_patch(FancyArrowPatch(start, end, arrowstyle="->", mutation_scale=16,
                                      color="#28658c", linewidth=1.5))
    axis.text(7.5, 4.75, "Virtual Patient Builder: the completed implementation path", ha="center",
              fontsize=18, fontweight="bold", color="#18384b")
    axis.text(7.5, .0, "Implementation is prepared; final acceptance status is reported separately. Source CT and supplied masks remain unchanged.",
              ha="center", fontsize=10, color="#44535d")
    save_svg(figure, directory / "project_pipeline.svg", "Virtual Patient Builder first-version pipeline")
    plt.close(figure)


def review_rows(session, signature, enabled, directory):
    answers = {}
    if enabled and session is not None:
        print("\nManual review: answer y, n, or s (skip) for the checked application session.")
        print("Session:", session)
        for key, prompt in MANUAL_CHECKS:
            while True:
                try:
                    value = input(prompt + " [y/n/s]: ").strip().lower()
                except EOFError:
                    value = "s"
                if value in {"y", "n", "s"}:
                    answers[key] = {"y": "PASS", "n": "FAIL", "s": "PENDING"}[value]
                    break
    rows = [[key, prompt, answers.get(key, "PENDING")] for key, prompt in MANUAL_CHECKS]
    (directory / "manual_review.json").write_text(json.dumps({"bundle_signature": signature,
        "session": str(session) if session else None, "answers": {row[0]: row[2] for row in rows}}, indent=2), encoding="utf-8")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", help="Bundle manifest/directory; default: latest successful step 09 Bundle.")
    parser.add_argument("--session", help="Exact app.py session directory; default: latest outputs/13_application run.")
    parser.add_argument("--review", action="store_true", help="Ask five manual review questions after automatic checks.")
    args = parser.parse_args(argv)
    configure_figures()
    directory = new_run_directory(output_directory("14_final_acceptance"))
    print("New final acceptance report:", directory)
    automatic, bundle, signature, session, events = [], None, None, None, []

    # These checks use synthetic analytic geometry and VTK actors without a GUI.
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(PROJECT_ROOT / "tests"), pattern="test_*.py")
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    (directory / "core_tests.txt").write_text(stream.getvalue(), encoding="utf-8")
    automatic.append(["Code", "Core regression suite", "PASS" if result.wasSuccessful() and result.testsRun > 0 else "FAIL",
                      f"{result.testsRun} tests; failures={len(result.failures)}; errors={len(result.errors)}; see core_tests.txt"])
    try:
        check = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True, timeout=60)
        pip_output = check.stdout + check.stderr
        pip_ok = check.returncode == 0
    except (OSError, subprocess.TimeoutExpired) as error:
        pip_output, pip_ok = str(error), False
    (directory / "pip_check.txt").write_text(pip_output, encoding="utf-8")
    automatic.append(["Environment", "Installed dependency consistency", "PASS" if pip_ok else "FAIL", pip_output.strip()])

    versions = []
    for name in DISTRIBUTIONS:
        try:
            installed = version(name)
        except PackageNotFoundError:
            installed = "MISSING"
        versions.append([name, installed])
    save_table(directory, "environment_versions", "Actual versions used for this acceptance run", ["Distribution", "Version"], versions,
               "Direct runtime versions, not a complete platform lock. Python and source code hashes are recorded separately.")
    automatic.append(["Environment", "Required distributions available", "PASS" if all(row[1] != "MISSING" for row in versions) else "FAIL",
                      "See environment_versions.csv"])
    code_files = [PROJECT_ROOT / "app.py", *sorted((PROJECT_ROOT / "scripts").glob("*.py")),
                  *sorted((PROJECT_ROOT / "tests").glob("test_*.py")), PROJECT_ROOT / "configs" / "app.json",
                  PROJECT_ROOT / "requirements.txt", PROJECT_ROOT / "environment.yml"]
    source_rows = [[str(path.relative_to(PROJECT_ROOT)), file_sha256(path)] for path in code_files if path.is_file()]
    save_table(directory, "source_code_hashes", "Exact local code and configuration used for this report",
               ["Project file", "SHA256"], source_rows, "Hashes identify source contents. They do not replace version control or archive dependencies.", widths=[.36, .64])
    try:
        revision = subprocess.run(["git", "-C", str(PROJECT_ROOT / "external" / "i4h-digital-twin"), "rev-parse", "HEAD"],
                                  capture_output=True, text=True, timeout=10)
        upstream_commit = revision.stdout.strip() if revision.returncode == 0 else "unavailable"
    except (OSError, subprocess.TimeoutExpired):
        upstream_commit = "unavailable"

    try:
        print("Checking the complete Bundle, CT hash, physical units and named meshes...")
        bundle = read_bundle(args.bundle)
        signature = bundle_identity(bundle)["signature"]
        automatic.extend([["Bundle", row[0], "PASS" if row[2] else "FAIL", row[1]] for row in bundle.checks])
        metrics = {name: geometry_metrics(record["display_mesh"]) for name, record in bundle.records.items()}
        save_measurement_outputs(bundle, metrics, directory)
        sample = np.array([[0, 0, 0], np.array(bundle.volume.shape) - 1, np.array(bundle.volume.shape) // 2])
        restored = nib.affines.apply_affine(bundle.inverse_affine, nib.affines.apply_affine(bundle.affine_mm, sample))
        error = float(np.max(np.abs(restored - sample)))
        automatic.append(["Coordinates", "IJK -> RAS mm -> IJK", "PASS" if error < 1e-9 else "FAIL",
                          f"Max sampled numerical index error: {error:.3g}; this is not a clinical accuracy bound."])
        preset = default_appearance(bundle)
        first = next(iter(preset))
        preset[first] = dict(color="#123456", opacity=.27, visible=False)
        preset_path = directory / "acceptance_preset_roundtrip.json"
        preset_path.write_text(json.dumps(preset_document(preset), indent=2), encoding="utf-8")
        automatic.append(["Persistence", "Appearance JSON disk roundtrip", "PASS" if read_appearance(preset_path, bundle.records) == preset else "FAIL",
                          "Custom hex color, independent opacity and hidden visibility survive writing and reading."])
        session = resolve_session(PROJECT_ROOT / "outputs" / "13_application", args.session)
        rows, events, matched = inspect_session(session, signature)
        automatic.extend(rows)
        if matched and session is not None:
            final = read_appearance(session / "appearance_final.json", bundle.records)
            state = json.loads((session / "session_final_state.json").read_text(encoding="utf-8"))
            automatic.append(["Persistence", "Final appearance agrees with recorded session state",
                              "PASS" if final == state.get("organ_appearance") else "FAIL", "appearance_final.json vs session_final_state.json"])
        if not matched:
            session = None  # Do not collect human confirmations for a different patient's evidence.
    except Exception as error:
        automatic.append(["Input or evidence", "Bundle/session checks completed", "FAIL", f"{type(error).__name__}: {error}"])
        session = None

    interactions = interaction_evidence(events)
    manual = review_rows(session, signature, args.review and not any(row[2] == "FAIL" for row in automatic), directory)
    status = overall_status(automatic, interactions, manual)
    save_table(directory, "automatic_checks", "Final acceptance: automatic checks", ["Area", "Check", "Status", "Evidence"], automatic,
               "PASS is based on actual checks. Missing app interaction evidence or human observations remain PENDING.", widths=[.14, .30, .10, .46])
    save_table(directory, "interaction_evidence", "Actions recorded in the checked unified application session",
               ["Action", "Status", "Evidence or next action"], interactions,
               "An event proves that a handler was used; it does not replace observing whether the resulting display was correct.", widths=[.35, .13, .52])
    save_table(directory, "manual_review", "Final acceptance: human observations", ["Check", "Question", "Status"], manual,
               "Use --review to answer y/n/s after using the application. Unanswered observations are never marked PASS.", widths=[.18, .70, .12])
    save_table(directory, "project_scope", "First-version scope and limits", ["Area", "Included or retained limit"], [
        ["Patient input", "One worked s0011 example with five organs. Existing segmentation masks were supplied, not predicted by this project."],
        ["Image and surface workflow", "Native CT loading, mask/mesh statistics, reconstruction experiments, physical coordinates and geometry export."],
        ["Digital twin", "Patient Digital Twin anatomy organization, USD export/readback, CT attachment and official Patient Bundle."],
        ["Application", "app.py: three linked CT planes, 3D anatomy, selection, measurements, per-organ display settings, SVG snapshots and reusable presets."],
        ["Data switching", "--bundle accepts another compatible native-RAS orthogonal-grid Bundle with one to five triangular organ meshes. Other cohorts have not been validated."],
        ["Model export", "USD and Bundle export are provided by steps 08/09. app.py edits display settings and preserves Bundle files; it has no model-export button."],
        ["Spatial and intensity assumptions", "Original NIfTI unit unknown; mm explicitly assumed. HU is declared by the upstream reader, not independently calibrated."],
        ["Optional future work", "Two-point distance, 3D clipping, DICOM/MRI workflows, additional patients, automatic segmentation and generative patients are outside this first version."],
    ], "The final status assesses the implemented learning prototype, not clinical suitability.", widths=[.22, .78])
    pipeline_figure(directory)
    summary = {"schema_version": 1, "overall_status": status, "patient_manifest": str(bundle.manifest_path) if bundle else None,
        "bundle_signature": signature, "application_session": str(session) if session else None,
        "automatic_pass": sum(row[2] == "PASS" for row in automatic), "automatic_fail": sum(row[2] == "FAIL" for row in automatic),
        "actions_recorded": sum(row[1] == "RECORDED" for row in interactions), "actions_required": len(interactions),
        "manual_pass": sum(row[2] == "PASS" for row in manual), "manual_required": len(manual),
        "python": sys.version, "python_executable": sys.executable, "platform": platform.platform(),
        "upstream_git_commit": upstream_commit, "unit_interpretation": bundle.unit_note if bundle else "unavailable"}
    (directory / "acceptance_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_table(directory, "acceptance_summary", "Virtual Patient Builder first-version acceptance",
               ["Field", "Result"], [[key, value] for key, value in summary.items()],
               "PASS requires all automatic checks, recorded feature actions and all five manual reviews. PENDING means evidence is incomplete.", widths=[.27, .73])
    command = subprocess.list2cmdline(["python", "scripts\\14_finalize_project.py", *list(argv if argv is not None else sys.argv[1:])])
    write_notes(directory, "Step 14 - Final acceptance and project summary", command, [
        f"Overall status: **{status}**. Read acceptance_summary.svg, automatic_checks.svg, interaction_evidence.svg and manual_review.svg.",
        "Run python app.py interactively and follow docs/ACCEPTANCE.md. Close it normally, then run this script with --review. "
        "If a feature action is missing, repeat the complete walkthrough in one fresh app session and rerun acceptance. "
        "The latest session is checked; actions are not combined across different runs or patients.",
        "This script opens no native viewer, installs nothing and modifies no source patient data. It verifies data through "
        "the official Bundle reader, runs the regression suite and pip check, performs a real preset-file roundtrip, "
        "checks saved SVG structure and records code hashes plus package versions. Actual GUI and PowerPoint appearance need your review.",
        "PASS means the learning prototype met this defined acceptance workflow. It does not establish clinical calibration, "
        "anatomical ground truth, other-patient coverage or a fully locked cross-platform environment. PENDING is not completion; "
        "FAIL identifies a failed check or a reported visual problem. Exit 1 indicates failure; exit 0 means a report was generated without failures and can still be PENDING.",
    ], rerun_policy="Each acceptance run creates a new numbered report. Earlier reports, application sessions and the source Bundle are preserved.")
    (directory.parent / "latest_run.json").write_text(json.dumps({"directory": directory.name, "overall_status": status}, indent=2), encoding="utf-8")
    print("\nFinal acceptance status:", status)
    print("Report:", directory / "acceptance_summary.svg")
    return 1 if status == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
