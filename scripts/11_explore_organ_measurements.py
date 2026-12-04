"""Select organs in the Bundle viewer and inspect their whole-mesh measurements."""

import argparse
from importlib import import_module
import json

import matplotlib
matplotlib.use("Agg")

from bundle_reader import read_bundle
from learning_outputs import configure_figures, output_directory, write_notes
from organ_measurements import MeasurementViewer, geometry_metrics, save_measurement_outputs
from patient_bundle_learning import new_run_directory


def write_session_notes(bundle, directory, command):
    write_notes(directory, "Step 11 - Organ selection and whole-mesh measurements", command, [
        "## What this step adds\n\nThe step 10 linked CT/3D viewer now supports named organ selection, "
        "a gold RAS-aligned bounding box, whole-mesh volume and area, and CT cursor positioning near each "
        "organ's volume centroid. A full-window overlay places all six sliders in a single display coordinate "
        "system, avoiding misplaced controls in the smaller renderers. No additional packages are required.",
        f"## Input\n\n`{bundle.manifest_path}`\n\nThe input is the same self-contained Patient Bundle. "
        "The official CT artifact reader verifies its hash; OpenUSD supplies the actual stored triangles "
        "and physical transforms. No source CT or masks from earlier steps are opened. " + bundle.unit_note,
        "## First experiment\n\nPress Tab to select heart, then C to position the shared CT cursor at the "
        "nearest in-bounds voxel center to the heart's volume centroid. Inspect the three contours. "
        "Press F9 to save this view. Continue with spleen and both kidneys. Selection alone does not "
        "move the cursor; C makes that action explicit. A centroid of a nonconvex shape is not guaranteed "
        "to lie inside that shape. Tab can select hidden organs; their outline stays hidden.",
        "Shift + left click in the 3D viewport picks the nearest visible organ surface along the viewing ray. "
        "A translucent organ can still be picked in front of a deeper organ. Hide it with its F1-F5 key "
        "or use Tab for unambiguous named selection. F6 restores all visibility; F7 toggles liver opacity; "
        "F8 resets views and selection; Q or closing the window saves the session and exits. "
        "The controls_and_experiments and selection_controls tables describe the controls in detail.",
        "## Measurement interpretation\n\nValues are computed once from each complete saved triangle mesh "
        "in patient RAS mm. Volume is signed enclosed mm3 / 1000, and area is total triangle mm2 / 100. "
        "Internal cavity shells subtract enclosed volume and contribute their surface area. Extents are "
        "RAS-aligned coordinate ranges, not anatomical diameters. Mesh volume differs from mask voxel "
        "volume and can change with smoothing or decimation. No fresh segmentation measurement is made. "
        "The Bundle may contain baseline or display geometry; the numbers describe whichever was saved.",
        "Hiding an organ, changing transparency, moving a slice or turning the camera does not change "
        "its whole-mesh measurements. The gold box and thicker selected contours are display aids; "
        "the original USD, CT and palette remain unchanged. These are geometric learning measurements, "
        "not an independently calibrated or clinically validated assessment.",
        "## Learning records\n\nRead whole_organ_measurements.svg/CSV, centroid_to_ct_cursor.svg/CSV and "
        "measurement_definitions.svg/CSV. whole_organ_measurements.json retains full numerical precision "
        "and patient frame provenance. The initial screenshot is saved automatically. F9 saves a new SVG "
        "with matching state SVG/CSV/JSON, including the selected organ and its measurements. After closing, "
        "session_final_state and session_summary are saved. interaction_events.csv records changed "
        "controls and selection actions, while camera parameters are recorded in snapshots and final state.",
        "CT panels retain native IJK planes, nearest anatomical axis labels, and no resampling. They do "
        "not implement a clinical radiological left/right convention. Initial window and level use sampled "
        "P1-P99 CT values. The reader declares HU; this application does not independently verify HU calibration. "
        "SVG screenshots embed the rendered pixels; learning table lettering is outlined vector geometry.",
    ], rerun_policy="Each launch creates a fresh numbered step 11 run. Earlier learning outputs and the source Bundle are preserved.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", help="Patient manifest or directory; default: latest successful step 09 bundle.")
    parser.add_argument("--no-show", action="store_true", help="Render initial outputs offscreen and exit without interaction.")
    args = parser.parse_args()
    configure_figures()
    print("Reading and checking the saved Patient Bundle...")
    bundle = read_bundle(args.bundle)
    metrics = {name: geometry_metrics(record["display_mesh"]) for name, record in bundle.records.items()}
    parent = output_directory("11_organ_measurements")
    directory = new_run_directory(parent)
    print("New learning run:", directory)
    # Reuse the already established step 10 learning tables; importing does not run its main.
    common = import_module("10_launch_patient_viewer")
    common.save_learning_outputs(bundle, directory)
    save_measurement_outputs(bundle, metrics, directory)
    (directory / "whole_organ_measurements.json").write_text(json.dumps({
        "patient_manifest": str(bundle.manifest_path), "coordinate_frame": "RAS", "length_unit": "mm",
        "unit_interpretation": bundle.unit_note, "measurement_scope": "complete stored USD meshes",
        "organs": metrics}, indent=2), encoding="utf-8")
    command = "python scripts\\11_explore_organ_measurements.py"
    if args.bundle:
        command += f' --bundle "{args.bundle}"'
    if args.no_show:
        command += " --no-show"
    write_session_notes(bundle, directory, command)
    viewer = MeasurementViewer(bundle, directory, metrics, offscreen=args.no_show)
    completed = False
    try:
        print("Tab: select | Shift+left click: pick | C: center CT | F9: save SVG/state")
        viewer.run(no_show=args.no_show)
        completed = True
    finally:
        viewer.close()
        write_session_notes(bundle, directory, command)
    (parent / "latest_run.json").write_text(json.dumps({"directory": directory.name,
        "patient_manifest": str(bundle.manifest_path), "completed": completed,
        "snapshots": viewer.snapshots}, indent=2), encoding="utf-8")
    print("Learning outputs saved:", directory)


if __name__ == "__main__":
    main()
