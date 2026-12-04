"""Customize organ colors and independent opacity, then save reusable display presets."""

import argparse
import hashlib
from importlib import import_module
import json
from pathlib import Path
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version

import matplotlib
matplotlib.use("Agg")

from bundle_reader import read_bundle
from learning_outputs import configure_figures, output_directory, save_table, write_notes
from organ_appearance import (AppearanceViewer, PALETTE, default_appearance, latest_appearance_path,
                              preset_document, read_appearance, save_appearance_table)
from organ_measurements import geometry_metrics, save_measurement_outputs
from patient_bundle_learning import new_run_directory
from application_config import bundle_identity


def geometry_digest(mesh):
    result = hashlib.sha256()
    for array in (mesh.vertices, mesh.faces):
        result.update(str(array.shape).encode("ascii"))
        result.update(str(array.dtype).encode("ascii"))
        result.update(array.tobytes(order="C"))
    return result.hexdigest()


def save_guides(directory):
    save_table(directory, "appearance_controls", "Edit the selected organ's display settings",
               ["Control", "Action", "Learning experiment"], [
                   ["Tab / Shift+click", "Select by name / nearest visible 3D surface", "Select heart, then change opacity without affecting liver or kidneys."],
                   ["Selected opacity slider / F7", "Set opacity from 0 to 1 / toggle 0.35 and 1", "Only the selected 3D surface changes. CT contour lines remain opaque."],
                   ["P", "Cycle the selected organ through seven display colors", "Watch its 3D surface and 2D contour change to the same color."],
                   ["F10", "Save the current organ appearance preset", "A numbered JSON, SVG and CSV are saved. The latest-preset pointer is updated."],
                   ["F11", "Load the latest explicitly saved preset from this output group", "Change a color after F10, then press F11 to restore the saved display scheme."],
                   ["F8", "Reset view, selection and this launch's initial appearance", "If --appearance was supplied, its values are the reset target."],
                   ["F9", "Save a four-view SVG and full state", "The state includes every organ's color, opacity and visibility."],
                   ["--appearance latest", "Start a new session with this output group's latest F10 preset", "Run the same entry point again with this option to reuse your scheme."],
                   ["--appearance path.json", "Load an exact preset file", "A preset's color accepts any six-digit #RRGGBB string, beyond the seven keyboard colors."],
               ], "Step 10/11 slice, camera, C-centering and F1-F6 visibility controls remain available. F7 now affects the selected organ.",
               widths=[.23, .33, .44])
    save_table(directory, "appearance_scope", "Separate display appearance from the patient model",
               ["Setting", "What changes", "What stays the same"], [
                   ["Color", "3D actor RGB and the same organ's 2D contour RGB", "CT grayscale values, triangle coordinates, original USD materials"],
                   ["Opacity", "Selected 3D surface alpha: 0 transparent, 1 opaque", "2D contour opacity, volume, surface area, voxel data"],
                   ["Visible", "Whether the organ's 3D surface, contours and selected outline are drawn", "The organ remains stored and can still be selected with Tab"],
                   ["Appearance preset", "Named colors, opacity and visibility", "No patient geometry, CT arrays, cursor, camera or window/level are included"],
                   ["Snapshot state", "Records cursor, cameras, display values and measurements", "It is a learning record, not a loadable appearance preset"],
               ], "Presets can be reused on a Bundle with exactly the same organ names. This transfers display style, not anatomy or registration.",
               widths=[.20, .39, .41])
    save_table(directory, "keyboard_palette", "Keyboard P cycles through this existing project palette",
               ["Cycle index", "Color (#RRGGBB)"], list(enumerate(PALETTE, 1)),
               "The P shortcut changes only the selected organ. JSON presets support any #RRGGBB color, and 3D shading can alter apparent brightness.")


def session_notes(bundle, directory, command, *, application=False):
    entry_point = "python app.py" if application else "python scripts\\12_customize_organ_appearance.py"
    title = "Step 13 - Unified Virtual Patient Builder application" if application else "Step 12 - Organ appearance and reusable display presets"
    write_notes(directory, title, command, [
        f"## Input\n\n`{bundle.manifest_path}`\n\nThe same self-contained Bundle supplies native CT and the saved "
        "USD meshes. No new dependencies are needed. " + bundle.unit_note,
        "## First experiment\n\nPress Tab to select heart, then P to change its color. Move the Selected opacity "
        "slider, or press F7 to toggle 0.35 and 1. Each organ retains its own opacity when another is selected. "
        "CT contours retain full opacity so they stay readable. Press C to center the CT cursor near the organ's "
        "volume centroid, then F9 to save a view. F1-F5 toggle visibility and F6 shows all.",
        "## Save and restore\n\nPress F10 to save appearance_001.json plus its SVG/CSV table. Change some "
        "settings and press F11 to reload the most recently F10-saved preset. Start another session with "
        f"`{entry_point} --appearance latest` to reuse it. You can also supply "
        "an explicit preset JSON path. If none has been saved with F10, F11 prints a message and leaves the "
        "current display unchanged. Closing always writes appearance_final.json, which can also be loaded by "
        "explicit path; it does not replace the latest explicitly saved preset.",
        "The preset schema uses schema_version 1, scope organ_display_only, and an organs dictionary. Each "
        "organ must have exactly color (#RRGGBB), opacity (a finite number from 0 to 1), and visible (true/false). "
        "All organ names must match the loaded Bundle. Files are validated fully before any setting is applied. "
        "You may edit a saved copy's hex colors for colors outside the keyboard palette. F8 restores this "
        "launch's initial appearance, selected organ, cursor, window/level and camera settings.",
        "## Display scope\n\nAn appearance preset contains only named display settings. It does not store a "
        "patient, geometry, CT, registration, cursor or camera. It can transfer the same visual scheme to "
        "another Bundle with matching organ names without claiming that the patients are geometrically "
        "aligned. Existing snapshot state JSON is a richer record and is intentionally not accepted as a preset.",
        "The selected 3D surface changes color and opacity; its 2D contours change color but remain opaque. "
        "A fully transparent surface and a hidden organ are distinct settings; Tab can select either. "
        "Transparent rendering can depend on the graphics driver. If you need a clear view of a deeper "
        "organ, hide the nearer organ or select by name. Whole-mesh measurements remain independent of "
        "visibility, opacity and slice position.",
        "## Learning records\n\nRead appearance_controls.svg/CSV, appearance_scope.svg/CSV, appearance_initial.svg/CSV "
        "and keyboard_palette.svg/CSV. Initial and F9 snapshots retain matching state tables, now including "
        "organ_appearance. Geometry hashes and measurements are compared before and after the session in "
        "display_geometry_checks.svg/CSV. This checks the loaded mesh data; it is not a clinical accuracy "
        "assessment. The Bundle files are read only. Images remain self-contained SVGs; table lettering "
        "is outlined, while window renders are embedded pixels.",
        "CT panels remain native IJK planes with no resampling and do not implement a clinical radiological "
        "left/right convention. Geometry uses patient RAS mm. The source CT header unit remains unknown, "
        "and the official reader's HU declaration is not independently calibrated here. Measurement definitions "
        "and centroid-to-cursor explanations are included in the reused step 11 learning tables.",
    ], rerun_policy="Every launch creates a new numbered run in this entry point's output group. F10 creates numbered presets and updates that group's latest_appearance.json. Previous runs and Bundle files are preserved.")


def run_application(*, bundle_path=None, appearance_path=None, no_show=False,
                    output_step="13_application", command="python app.py", configuration=None,
                    window_size=(1500, 1000)):
    configure_figures()
    print("Reading and checking the saved Patient Bundle...")
    bundle = read_bundle(bundle_path)
    parent = output_directory(output_step)
    appearance = default_appearance(bundle)
    if appearance_path:
        path = latest_appearance_path(parent) if appearance_path == "latest" else Path(appearance_path).expanduser()
        appearance = read_appearance(path, bundle.records)
        print("Initial appearance preset:", path.resolve())
    metrics = {name: geometry_metrics(record["display_mesh"]) for name, record in bundle.records.items()}
    original_hashes = {name: geometry_digest(record["display_mesh"]) for name, record in bundle.records.items()}
    directory = new_run_directory(parent)
    print("New learning run:", directory)
    import_module("10_launch_patient_viewer").save_learning_outputs(bundle, directory, selected_opacity=True)
    save_measurement_outputs(bundle, metrics, directory)
    save_guides(directory)
    save_appearance_table(directory, "appearance_initial", appearance, "Initial per-organ display settings")
    (directory / "appearance_initial.json").write_text(json.dumps(preset_document(appearance), indent=2), encoding="utf-8")
    application = output_step == "13_application"
    session_notes(bundle, directory, command, application=application)
    manifest = {"schema_version": 1, "status": "starting", "completed": False,
        "started_utc": datetime.now(timezone.utc).isoformat(), "patient_manifest": str(bundle.manifest_path),
        "bundle_identity": bundle_identity(bundle), "interactive_requested": not no_show,
        "python": sys.version, "python_executable": sys.executable, "platform": platform.platform(),
        "configuration": configuration or {}, "window_size": list(window_size),
        "versions": {name: version(name) for name in ("numpy", "vtk", "trimesh", "usd-core", "patient-digital-twin")}}
    manifest_path = directory / "application_session.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    pointer_path = parent / "latest_run.json"
    pointer_path.write_text(json.dumps({"directory": directory.name, "completed": False}, indent=2), encoding="utf-8")
    viewer = None
    completed = False
    try:
        viewer = AppearanceViewer(bundle, directory, metrics, appearance, offscreen=no_show)
        viewer.window.SetSize(*window_size)
        viewer.reset_cameras()
        print("Tab select | P color | selected opacity slider | F10 save | F11 load | F9 SVG")
        viewer.run(no_show=no_show)
        completed = True
    except Exception as error:
        manifest["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        geometry_unchanged = False
        try:
            if viewer is not None:
                viewer.close()
            checks = []
            for name, record in bundle.records.items():
                actual = geometry_metrics(record["display_mesh"])
                same = geometry_digest(record["display_mesh"]) == original_hashes[name]
                checks.append([name, f"{metrics[name]['volume_ml']:.6f}", f"{actual['volume_ml']:.6f}",
                               f"{metrics[name]['area_cm2']:.6f}", f"{actual['area_cm2']:.6f}", same])
            save_table(directory, "display_geometry_checks", "Display edits preserve the complete loaded mesh geometry",
                       ["Organ", "Volume before (mL)", "Volume after (mL)", "Area before (cm2)", "Area after (cm2)", "Same geometry SHA256"],
                       checks, "The hash covers all loaded vertices and triangle indices. Comparison is performed after the viewer session.")
            geometry_unchanged = all(row[-1] for row in checks)
            if not geometry_unchanged:
                raise RuntimeError("Loaded geometry changed unexpectedly; see display_geometry_checks.csv.")
        except Exception as error:
            completed = False
            manifest["finalization_error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            manifest.update(status="completed" if completed and geometry_unchanged else "failed",
                completed=bool(completed and geometry_unchanged), finished_utc=datetime.now(timezone.utc).isoformat(),
                geometry_unchanged=geometry_unchanged, snapshots=viewer.snapshots if viewer else 0,
                saved_presets=viewer.preset_count if viewer else 0)
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            pointer_path.write_text(json.dumps({"directory": directory.name, "patient_manifest": str(bundle.manifest_path),
                "completed": manifest["completed"], "snapshots": manifest["snapshots"],
                "saved_presets": manifest["saved_presets"]}, indent=2), encoding="utf-8")
            session_notes(bundle, directory, command, application=application)
    print("Learning outputs saved:", directory)
    return directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", help="Patient manifest or Bundle directory; default: latest successful step 09 Bundle.")
    parser.add_argument("--appearance", help="Appearance JSON or latest for the most recent preset in step 12 outputs.")
    parser.add_argument("--no-show", action="store_true", help="Render the initial SVG offscreen and exit.")
    args = parser.parse_args(argv)
    command = "python scripts\\12_customize_organ_appearance.py"
    if args.bundle:
        command += f' --bundle "{args.bundle}"'
    if args.appearance:
        command += f' --appearance "{args.appearance}"'
    if args.no_show:
        command += " --no-show"
    return run_application(bundle_path=args.bundle, appearance_path=args.appearance, no_show=args.no_show,
                           output_step="12_organ_appearance", command=command)


if __name__ == "__main__":
    main()
