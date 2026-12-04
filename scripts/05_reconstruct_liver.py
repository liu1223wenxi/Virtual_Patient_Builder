"""Reconstruct the liver with Marching Cubes and export learning figures and meshes."""

import argparse
import csv

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from learning_outputs import (
    BLUE, ORGAN_COLOR, PROJECT_ROOT, SAMPLE_DIR, configure_figures,
    output_directory, save_svg, save_table, write_notes,
)
from mesh_viewer import MeshViewer
from surface_reconstruction import reconstruct_binary_mask, topology_statistics


MM_PER_UNIT = {"mm": 1.0, "meter": 1000.0, "micron": 0.001}


def save_boundary_explanation(mask, affine_mm, directory, unit_note):
    """Use a real line through the mask to explain interpolation at level 0.5."""
    occupied = np.flatnonzero(mask)
    seed = np.unravel_index(occupied[len(occupied) // 2], mask.shape)
    j, k = int(seed[1]), int(seed[2])
    line = mask[:, j, k].astype(float)
    transitions = np.flatnonzero(np.diff(line) != 0)
    edge = int(transitions[0])
    rows = []
    for index in transitions:
        position = float(index) + 0.5
        world = nib.affines.apply_affine(affine_mm, [position, j, k])
        rows.append([int(index), int(line[index]), int(index + 1), int(line[index + 1]),
                     position, *[f"{value:.6f}" for value in world]])
    save_table(directory, "boundary_crossings", "Actual mask-edge interpolation examples",
               ["Left i", "Mask value", "Right i", "Mask value", "Boundary i", "World x (mm)", "World y (mm)", "World z (mm)"],
               rows, f"Real mask line at j={j}, k={k}. Level 0.5 lies halfway between neighboring 0 and 1 samples. " + unit_note)
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    for axis in axes:
        axis.plot(np.arange(line.size), line, color=BLUE, marker="o", markersize=3)
        axis.axhline(0.5, color=ORGAN_COLOR, linestyle="--", label="Surface level = 0.5")
        axis.set_ylim(-0.15, 1.2)
        axis.set_xlabel(f"i voxel index (fixed j={j}, k={k})")
        axis.set_ylabel("Binary mask value")
        axis.set_yticks([0, 0.5, 1])
    axes[0].set_title("A real line through the liver mask")
    axes[0].legend()
    axes[1].set_xlim(max(0, edge - 2), min(line.size - 1, edge + 3))
    axes[1].scatter([edge + 0.5], [0.5], color=ORGAN_COLOR, s=70, zorder=5)
    axes[1].annotate(f"Surface crossing: i={edge + 0.5}", (edge + 0.5, 0.5),
                     xytext=(12, 18), textcoords="offset points", fontsize=9)
    axes[1].set_title("Zoom: interpolation between voxel centers")
    figure.suptitle("Why a surface vertex can have a fractional voxel index")
    save_svg(figure, directory / "boundary_interpolation.svg", "Mask boundary interpolation at level 0.5")
    plt.close(figure)


def save_triangle_patch(mesh, directory, unit_note):
    """Show a small connected patch so individual vertices and faces stay legible."""
    selected = {0}
    frontier = {0}
    adjacency = mesh.face_adjacency
    for _ in range(3):
        neighbors = set(adjacency[np.isin(adjacency, list(frontier)).any(axis=1)].ravel())
        frontier = neighbors - selected
        selected.update(frontier)
    face_ids = sorted(selected)
    triangles = mesh.vertices[mesh.faces[face_ids]]
    figure = plt.figure(figsize=(9, 7), layout="constrained")
    axis = figure.add_subplot(111, projection="3d")
    colors = [ORGAN_COLOR if index == 0 else "#b9d6e5" for index in face_ids]
    patch = Poly3DCollection(triangles, facecolors=colors, edgecolors="#234b63", linewidths=1)
    axis.add_collection3d(patch)
    points = triangles.reshape(-1, 3)
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    radius = max(float(np.ptp(points, axis=0).max()) * 0.75, 1)
    axis.set_xlim(center[0] - radius, center[0] + radius)
    axis.set_ylim(center[1] - radius, center[1] + radius)
    axis.set_zlim(center[2] - radius, center[2] + radius)
    axis.set_box_aspect((1, 1, 1))
    normal = mesh.face_normals[0]
    axis.view_init(elev=np.degrees(np.arcsin(np.clip(normal[2], -1, 1))),
                   azim=np.degrees(np.arctan2(normal[1], normal[0])))
    for vertex_id in mesh.faces[0]:
        point = mesh.vertices[vertex_id]
        axis.scatter(*point, color="#172f41", s=25)
        axis.text(*(point + radius * 0.04), f"Vertex {vertex_id}", fontsize=9)
    axis.text(*mesh.triangles_center[0], "Face 0", fontsize=10, color="#7a271a")
    axis.set_xlabel("World x / Right (mm)")
    axis.set_ylabel("World y / Anterior (mm)")
    axis.set_zlabel("World z / Superior (mm)")
    axis.set_title("A small patch of the original mesh: orange triangle = face 0")
    figure.suptitle("Vertices store positions; faces store three vertex indices\n" + unit_note, fontsize=12)
    save_svg(figure, directory / "mesh_patch.svg", "Liver mesh vertices and triangular faces")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assume-unit", choices=list(MM_PER_UNIT),
                        help="Explicit unit for unspecified NIfTI headers, as in step 04.")
    parser.add_argument("--no-show", action="store_true", help="Save all outputs without opening the interactive 3D viewer.")
    args = parser.parse_args()
    configure_figures()
    ct_image = nib.as_closest_canonical(nib.load(SAMPLE_DIR / "ct.nii.gz"))
    image = nib.as_closest_canonical(nib.load(SAMPLE_DIR / "segmentations" / "liver.nii.gz"))
    header_unit = image.header.get_xyzt_units()[0]
    if (image.shape != ct_image.shape
            or not np.allclose(image.affine, ct_image.affine, rtol=0, atol=1e-4)
            or header_unit != ct_image.header.get_xyzt_units()[0]):
        raise ValueError("The liver mask and CT do not share the same grid and units.")
    if args.assume_unit and header_unit != "unknown" and args.assume_unit != header_unit:
        parser.error("The assumption conflicts with the declared header unit.")
    assumed = header_unit == "unknown"
    unit = args.assume_unit if assumed else header_unit
    if unit not in MM_PER_UNIT:
        parser.error("The header unit is unknown. Use --assume-unit mm to explicitly follow the step 04 convention.")
    unit_note = (f"Header unit unknown; {unit} explicitly assumed."
                 if assumed else f"Header declares {unit}; mesh coordinates converted to mm.")
    mode = f"assumed_{unit}" if assumed else "header_units"
    directory = output_directory("05_liver_reconstruction", mode)
    command = "python scripts\\05_reconstruct_liver.py"
    if args.assume_unit:
        command += f" --assume-unit {args.assume_unit}"
    affine_mm = image.affine.copy()
    affine_mm[:3, :] *= MM_PER_UNIT[unit]
    values = np.asanyarray(image.dataobj)
    if not np.all(np.isin(values, [0, 1])):
        raise ValueError("Expected a liver mask with only binary values 0 and 1.")
    mask = values == 1
    del values
    print("Extracting the baseline liver surface...")
    result = reconstruct_binary_mask(mask, affine_mm)
    mesh = result.mesh
    quality = topology_statistics(mesh)
    mask_ml = result.voxel_count * result.voxel_volume_mm3 / 1000
    mesh_ml = float(mesh.volume) / 1000 if quality["valid_volume"] else None

    # Export geometry in the original patient frame, with explicit unit comments.
    obj_path = directory / "liver.obj"
    mesh.export(str(obj_path), file_type="obj")
    obj_text = obj_path.read_text(encoding="utf-8")
    obj_path.write_text("# Frame: RAS; vertex coordinates in mm. " + unit_note + "\n" + obj_text,
                        encoding="utf-8")

    steps = [
        ["Input", str(image.shape), "CT and liver mask shapes, affines, and declared units match after closest-RAS orientation."],
        ["Length interpretation", unit_note, "Original NIfTI metadata are unchanged; all mesh coordinates are expressed in mm."],
        ["Foreground bounding box", f"lower={result.lower.tolist()}, upper={result.upper.tolist()}", "Lower is inclusive, upper exclusive, in the full RAS-oriented array."],
        ["Crop and pad", str(result.padded_shape), "Crop to the organ and add one zero-valued layer. The mask must not touch the original scan border."],
        ["Marching Cubes", "Lewiner; level=0.5; step_size=1", "Interpolate the boundary between binary samples. No coarser extraction step is used."],
        ["Restore voxel indices", "full_ijk = padded_vertex + lower - 1", "Undo both the crop offset and the one-voxel padding."],
        ["Apply spatial affine once", "world_mm = affine_mm @ [i, j, k, 1]", "Marching Cubes uses unit spacing; the affine supplies spacing, orientation, and translation together."],
        ["Global face winding reversed", result.global_winding_reversed, "If a closed, consistently wound mesh has negative signed volume, reverse every face together. Vertex positions are unchanged."],
        ["Geometry processing", "No smoothing or simplification", "All components and cavity boundaries are retained. This is the baseline mesh."],
        ["Display lighting", "Interpolated vertex normals", "Smooth-looking lighting does not mean the mesh vertices were geometrically smoothed."],
    ]
    save_table(directory, "reconstruction_steps", "Step 05: follow the mask-to-mesh transformation",
               ["Stage", "Value / operation", "What to learn"], steps, unit_note,
               widths=[0.22, 0.31, 0.47])
    explanations = {
        "vertices": "Positions in the patient RAS frame, expressed in mm.",
        "triangles": "Each face refers to three vertex indices.",
        "unique_edges": "Each distinct unordered vertex pair used by a triangle edge.",
        "boundary_edges": "Edges used by exactly one face; a closed surface should have none.",
        "nonmanifold_edges": "Edges shared by more than two faces.",
        "connected_face_components": "Disconnected face groups, including separate shells; none are discarded.",
        "euler_number": "V - E + F; interpret alongside components and topology.",
        "watertight": "Every edge belongs to exactly two faces.",
        "winding_consistent": "Neighboring triangles traverse their shared edge in opposite directions.",
        "valid_volume": "Trimesh's closed-surface, consistent-winding, positive-volume check; not a full self-intersection or anatomical-validity test.",
    }
    stats = [[name, value, explanations[name]] for name, value in quality.items()]
    stats.extend([
        ["Surface area (mm^2)", f"{mesh.area:.6f}", "Sum of triangle areas in the unsmoothed mesh."],
        ["Mask volume (mL)", f"{mask_ml:.6f}", "Foreground voxel count times the absolute affine determinant, divided by 1000."],
        ["Mesh volume (mL)", f"{mesh_ml:.6f}" if mesh_ml is not None else "Withheld: mesh volume checks failed", "Computed from oriented triangles only when the volume checks pass."],
        ["World minimum (mm)", str(tuple(float(x) for x in mesh.bounds[0])), "The mesh has not been moved to the origin."],
        ["World maximum (mm)", str(tuple(float(x) for x in mesh.bounds[1])), "Bounds include fractional-index interpolated surface positions."],
    ])
    save_table(directory, "mesh_statistics", "Inspect the reconstructed liver mesh",
               ["Metric", "Value", "Meaning"], stats, unit_note, widths=[0.25, 0.25, 0.50])

    coordinates = []
    for n in range(min(6, len(mesh.vertices))):
        fmt = lambda point: "(" + ", ".join(f"{value:.3f}" for value in point) + ")"
        coordinates.append([n, fmt(result.vertices_padded[n]), fmt(result.vertices_ijk[n]), fmt(mesh.vertices[n])])
    save_table(directory, "vertex_coordinates", "Track actual vertices through the coordinate transformations",
               ["Vertex ID", "Padded crop index", "Full-volume voxel index", "Patient RAS (mm)"], coordinates,
               "Vertex IDs start at zero. The affine is applied after restoring full-volume voxel indices. " + unit_note,
               widths=[0.10, 0.28, 0.28, 0.34])
    save_table(directory, "triangle_indices", "Faces store indices, not another copy of the coordinates",
               ["Face ID", "Vertex 0 ID", "Vertex 1 ID", "Vertex 2 ID"],
               [[n, *[int(index) for index in face]] for n, face in enumerate(mesh.faces[:8])],
               "These are zero-based Python indices into the vertex array. OBJ serialization uses its own one-based indexing convention.")

    comparison = [["Current mask", f"{mask_ml:.6f}", "Fresh voxel-count calculation from this input mask."],
                  ["Baseline triangle mesh", f"{mesh_ml:.6f}" if mesh_ml is not None else "Not computed",
                   "Interpolated 0.5 surface; no smoothing or decimation."]]
    if mesh_ml is not None:
        difference = mesh_ml - mask_ml
        comparison.extend([
            ["Mesh minus mask (mL)", f"{difference:+.6f}", "Signed difference, not a clinical error estimate."],
            ["Relative difference (%)", f"{100 * difference / mask_ml:+.6f}", "100 * (mesh volume - mask volume) / mask volume."],
        ])
    previous_path = PROJECT_ROOT / "outputs" / "04_organ_volumes" / mode / "organ_summary.csv"
    previous_note = "No step 04 comparison file was available for this unit mode."
    if previous_path.exists():
        with previous_path.open(encoding="utf-8-sig", newline="") as stream:
            previous = next((row for row in csv.DictReader(stream) if row["Organ"] == "liver"), None)
        if previous is not None:
            previous_ml = float(previous["Mask volume (mL)"])
            matches = (int(previous["Foreground voxels"]) == result.voxel_count
                       and np.isclose(previous_ml, mask_ml, rtol=0, atol=1e-6))
            previous_note = "MATCH" if matches else "DIFFERS: recheck the source data and regenerate step 04."
            comparison.append(["Step 04 liver mask (mL)", f"{previous_ml:.6f}", previous_note])
    save_table(directory, "volume_comparison", "Voxel-mask volume versus reconstructed surface volume",
               ["Quantity", "Value", "Interpretation"], comparison,
               "The mask is a union of labeled voxel cells; the mesh interpolates an isosurface between sample centers. " + unit_note,
               widths=[0.29, 0.20, 0.51])
    save_boundary_explanation(mask, affine_mm, directory, unit_note)
    save_triangle_patch(mesh, directory, unit_note)

    viewer = MeshViewer(mesh, unit_note)
    try:
        viewer.export_vtp(directory / "liver.vtp")
        views = [
            ("Oblique", (1, 1, 0.7), (0, 0, 1), "From +X, +Y, +Z; up = +Z"),
            ("Anterior", (0, 1, 0), (0, 0, 1), "From +Y toward -Y; up = +Z"),
            ("Superior", (0, 0, 1), (0, 1, 0), "From +Z toward -Z; up = +Y"),
        ]
        figure, axes = plt.subplots(1, 3, figsize=(15, 6), layout="constrained")
        for axis, (title, direction, up, caption) in zip(axes, views):
            axis.imshow(viewer.snapshot(direction, up))
            axis.set_title(title)
            axis.set_xlabel(caption, fontsize=9)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
        figure.suptitle("Baseline liver surface: three parallel-projection views\n" + unit_note, fontsize=13)
        save_svg(figure, directory / "liver_3d_views.svg", "Liver surface from three viewpoints")
        plt.close(figure)

        write_notes(directory, "Step 05: baseline liver surface reconstruction", command, [
            "Read reconstruction_steps.svg first. The new representation consists of vertices "
            "and triangular faces, not occupied voxel cells. View liver_3d_views.svg for the overall shape.",
            "Read boundary_interpolation.svg with boundary_crossings.svg. They use an actual line "
            "through this mask. The one-dimensional interpolation illustrates edge crossings; "
            "Marching Cubes connects crossings in three-dimensional cells to form triangles.",
            "mesh_patch.svg shows a small connected patch around face 0. vertex_coordinates.svg "
            "and triangle_indices.svg show real mesh data so you can connect IDs to positions.",
            "The crop offset and the one-voxel zero padding are reversed before applying the full "
            "affine. Marching Cubes is run with unit spacing, so spacing is never applied twice. "
            "The exported geometry keeps its original RAS patient position, expressed in mm. " + unit_note,
            "No smoothing, decimation, hole filling, or largest-component selection is performed. "
            "A global face-winding reversal, if recorded, changes orientation only. Interpolated "
            "lighting normals in the VTK viewer change shading, not vertex positions.",
            "mesh_statistics.svg records boundary and nonmanifold edge counts, connectivity, "
            "winding, area, and volume checks. Passing these checks does not establish absence "
            "of all self-intersections or anatomical correctness. Invalid mesh volumes are withheld.",
            "volume_comparison.svg compares the freshly counted mask with the interpolated mesh. "
            "These are different boundary representations, so a small difference is possible. "
            "Step 04 comparison status: " + previous_note,
            "liver.obj and liver.vtp contain the full triangle geometry. OBJ comments document "
            "the RAS frame and mm interpretation; VTP also has frame and unit fields. Python face "
            "indices are zero-based; OBJ indices are one-based.",
            "The three overview views are VTK-rendered pixels embedded inside an SVG, to keep "
            "PowerPoint files manageable without dropping mesh triangles. Table text, plot lines, "
            "the edge-interpolation diagram, and the small mesh patch use vector elements. "
            "No standalone PNG or other raster image is exported.",
            "The interactive window uses left-drag rotation, middle-drag pan, and wheel zoom. "
            "Press w for wireframe, s for surface, and r to reset. Add --no-show to skip this window; "
            "offscreen overview rendering still requires a working VTK/OpenGL context.",
            "Algorithm reference: https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.marching_cubes\n\n"
            "Mesh reference: https://trimesh.org/trimesh.base.html",
        ])
        print(unit_note)
        print(f"Vertices: {len(mesh.vertices):,}; triangles: {len(mesh.faces):,}")
        print("Watertight:", quality["watertight"])
        print("Valid mesh volume:", quality["valid_volume"])
        print(f"Mask volume: {mask_ml:.6f} mL")
        if mesh_ml is not None:
            print(f"Mesh volume: {mesh_ml:.6f} mL")
            print(f"Relative volume difference: {100 * (mesh_ml - mask_ml) / mask_ml:+.6f}%")
        print("Step 04 baseline:", previous_note)
        if not args.no_show:
            viewer.show()
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
