"""Explore the saved Patient Bundle in three linked CT views and a 3D view."""

import argparse
import json

import matplotlib
matplotlib.use("Agg")  # VTK owns the interactive event loop; Matplotlib only writes SVG.
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import nibabel as nib
import numpy as np

from bundle_reader import read_bundle
from learning_outputs import configure_figures, output_directory, save_svg, save_table, write_notes
from patient_bundle_learning import new_run_directory
from patient_viewer import PatientViewer


def save_learning_outputs(bundle, directory, *, selected_opacity=False):
    save_table(directory, "bundle_load_checks", "Read the bundle as a self-contained patient asset",
               ["Check", "Observed value", "PASS"], bundle.checks,
               "These checks validate the input contract and stored CT hash. Step 09 retains the original source comparison.",
               widths=[.29, .60, .11])
    rows = []
    for number, (name, record) in enumerate(bundle.records.items(), 1):
        mesh = record["display_mesh"]
        rows.append([f"F{number}", name, len(mesh.vertices), len(mesh.faces), record["color"], record["enabled"]])
    save_table(directory, "organ_controls", "Toggle the same organ in 2D contours and the 3D scene",
               ["Key", "Organ", "Vertices", "Triangles", "Color", "Initially visible"], rows,
               "Contour lines are actual triangle/plane intersections, not filled segmentation masks. " + bundle.unit_note)
    tasks = [
        ["Slice sliders / CT mouse wheel", "Change one shared IJK index", "Watch the other panels' crosshairs and the 3D marker move."],
        ["Window slider", "Change displayed intensity range", "Width W sets the grayscale interval length; values outside it are clipped."],
        ["Level slider", "Move the displayed intensity interval", "Level L is the midpoint: black = L-W/2; white = L+W/2."],
        ["Selected opacity / F7" if selected_opacity else "Liver opacity / F7",
         "Change only the selected 3D organ's transparency" if selected_opacity else "Change only 3D liver transparency",
         "Expose internal organs; 2D contour lines remain opaque."],
        ["F1-F5 / F6", "Toggle individual organs / show all", "The stored CT and USD files remain unchanged."],
        ["F8", "Reset the display and all cameras", "Return to the initial liver-centered index and sampled P1-P99 intensity range."],
        ["F9", "Save the current four-view snapshot", "An SVG and matching state SVG/CSV/JSON are saved immediately."],
        ["Left drag in a CT panel", "Pan the 2D image", "The image stays in its native voxel plane; no image-plane rotation is introduced."],
        ["Left / middle / wheel in 3D", "Rotate / pan / zoom", "Changing the camera changes the view, not patient coordinates."],
        ["Q / close the window", "Finish this learning session", "Final state and the interaction event table are saved."],
    ]
    save_table(directory, "controls_and_experiments", "Suggested experiments for the first interactive session",
               ["Control", "Effect", "What to observe"], tasks,
               "CT panels use native axes, not a clinical radiological left/right display convention.", widths=[.24, .29, .47])
    examples = []
    center = np.array(bundle.volume.shape) // 2
    for label, ijk in [("First voxel center", np.zeros(3, dtype=int)), ("Array center", center),
                       ("Center + one i voxel", center + [1, 0, 0]),
                       ("Center + one j voxel", center + [0, 1, 0]),
                       ("Center + one k voxel", center + [0, 0, 1])]:
        world = nib.affines.apply_affine(bundle.affine_mm, ijk)
        examples.append([label, str(tuple(int(i) for i in ijk)), *[f"{x:.6f}" for x in world]])
    save_table(directory, "cursor_coordinate_examples", "Voxel centers map to physical patient coordinates",
               ["Example", "IJK", "R (mm)", "A (mm)", "S (mm)"], examples,
               "RAS_mm = affine_mm @ [i, j, k, 1]. No extra half-voxel offset is added. " + bundle.unit_note,
               widths=[.28, .21, .17, .17, .17])
    figure, axis = plt.subplots(figsize=(14, 6))
    axis.set(xlim=(0, 14), ylim=(0, 6))
    axis.set_axis_off()
    boxes = [(0.3, 2.0, "Saved Patient Bundle\npatient_twin.yaml"),
             (4.9, 3.5, "volume.yaml + volume.npy\nHash-verified CT + native affine"),
             (4.9, .5, "patient_anatomy.usdc\nTriangles + transforms + units"),
             (9.5, 3.5, "Three native CT panels\nOne shared IJK cursor"),
             (9.5, .5, "Patient RAS scene (mm)\n3D organs + cursor + plane guides")]
    for x, y, text in boxes:
        axis.add_patch(FancyBboxPatch((x, y), 4.1, 1.35, boxstyle="round,pad=.10",
                                      facecolor="#f0f5f8", edgecolor="#28658c", linewidth=1.5))
        axis.text(x + 2.05, y + .675, text, ha="center", va="center", fontsize=12, color="#18384b")
    for start, end in [((4.5, 2.95), (4.75, 4.0)), ((4.5, 2.40), (4.75, 1.3)),
                       ((9.15, 4.15), (9.35, 4.15)), ((9.15, 1.15), (9.35, 1.15)),
                       ((11.55, 2.0), (11.55, 3.3))]:
        axis.add_patch(FancyArrowPatch(start, end, arrowstyle="->", mutation_scale=16,
                                      linewidth=1.5, color="#28658c"))
    axis.text(7, 5.7, "From a portable patient asset to linked views", ha="center",
              fontsize=18, fontweight="bold", color="#18384b")
    axis.text(7, 2.7, "USD vertices -> RAS mm -> inverse CT affine -> IJK\n"
              "Triangle/plane intersections become the CT contour overlays.",
              ha="center", fontsize=10, color="#28658c")
    axis.text(7, .02, "Display changes do not rewrite the bundle. Native voxel planes are displayed without resampling.",
              ha="center", fontsize=10, color="#44535d")
    save_svg(figure, directory / "viewer_data_flow.svg", "Patient Bundle viewer data flow")
    plt.close(figure)


def notes(bundle, directory, command):
    write_notes(directory, "Step 10 - Interactive Patient Bundle explorer", command, [
        "## Input and data flow\n\nThe default input is the latest successful step 09 bundle. "
        "Use --bundle followed by a patient_twin.yaml path (or its containing directory) to open another copy. "
        "The viewer reads only that bundle's artifacts; it does not read source NIfTI, segmentation masks, "
        "or meshes from earlier steps. It uses the official load_artifact reader with hash verification "
        "and reads the named USD triangle meshes through OpenUSD.",
        f"Input manifest: `{bundle.manifest_path}`.\n\n{bundle.unit_note} The source header remains unknown; "
        "displaying mm does not establish a newly measured spatial calibration. The reader declares the "
        "intensity unit as HU; this viewer does not independently verify CT calibration.",
        "## What the panels mean\n\nThe CT panels are native IJK planes: axial fixes k, coronal fixes j, "
        "and sagittal fixes i. Axis labels show the nearest anatomical direction. They do not implement "
        "a clinical radiological left/right convention. Nonorthogonal/sheared grids are rejected rather "
        "than silently stretched. The CT is not resampled. The 3D scene uses RAS coordinates in mm.",
        "The initial cursor is the rounded, clamped liver volume centroid (or the first organ centroid "
        "if liver is absent). Cyan crosshairs mark the same IJK position in all three panels. The cyan "
        "3D sphere is that voxel center mapped through the full CT affine. Thin 3D rectangles show the "
        "selected native planes over the organ bounding region; they are geometric guides, not CT textures. "
        "A guide outside that region is hidden. An organ can have no contour at the current slice because "
        "the slice does not intersect its surface.",
        "## Controls and suggested experiments\n\nRead controls_and_experiments.svg and organ_controls.svg. "
        "First move each slice slider; then change window and level, toggle an organ, and press F9. "
        "Window and level affect display only: black = level - window/2 and white = level + window/2. "
        "Initial values use sampled P1-P99 rather than a medical preset. F8 resets display and cameras. "
        "The liver opacity slider affects only 3D transparency. If transparency ordering is imperfect on "
        "your graphics driver, F7 switches to an opaque view.",
        "## Learning records\n\nThe first four-view SVG is saved automatically before interaction. "
        "F9 saves another snapshot plus matching state SVG, CSV and JSON, including cursor, window/level, "
        "visibility and 3D camera parameters. The rendered window is embedded inside a self-contained SVG; "
        "it is not editable vector anatomy. Other learning diagrams and tables use outlined vector labels. "
        "interaction_events.csv records elapsed time and changed controls, not mouse motions. Closing "
        "the window saves session_final_state and session_summary. Camera motion is recorded in snapshot "
        "and final state, not every event. The application currently records state but does not offer state replay.",
        "## Implementation references\n\n"
        "[VTK 2D slider example](https://examples.vtk.org/site/PythonicAPI/Widgets/Slider2D/) and "
        "[VTK window/level mapping](https://vtk.org/doc/nightly/release/9.2/html/classvtkImageMapToWindowLevelColors.html). "
        "The Python modules are bundle_reader.py (input contract), patient_viewer.py (VTK interaction), "
        "and 10_launch_patient_viewer.py (learning outputs and entry point). Matplotlib uses Agg for "
        "SVG export; only VTK runs a GUI event loop.",
    ], rerun_policy="Every launch creates a new numbered run directory. Existing sessions and source bundle artifacts are preserved.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", help="Patient manifest or bundle directory; default: latest successful step 09 run.")
    parser.add_argument("--no-show", action="store_true", help="Render the initial SVG offscreen and exit without interaction.")
    args = parser.parse_args()
    configure_figures()
    print("Reading and checking the saved Patient Bundle...")
    bundle = read_bundle(args.bundle)
    parent = output_directory("10_patient_viewer")
    directory = new_run_directory(parent)
    print("New learning run:", directory)
    save_learning_outputs(bundle, directory)
    command = "python scripts\\10_launch_patient_viewer.py"
    if args.bundle:
        command += f' --bundle "{args.bundle}"'
    if args.no_show:
        command += " --no-show"
    notes(bundle, directory, command)
    viewer = PatientViewer(bundle, directory, offscreen=args.no_show)
    completed = False
    try:
        viewer.run(no_show=args.no_show)
        completed = True
    finally:
        viewer.close()
        notes(bundle, directory, command)
    (parent / "latest_run.json").write_text(json.dumps({"directory": directory.name,
        "patient_manifest": str(bundle.manifest_path), "completed": completed,
        "snapshots": viewer.snapshots}, indent=2), encoding="utf-8")
    print("Learning outputs saved:", directory)


if __name__ == "__main__":
    main()
