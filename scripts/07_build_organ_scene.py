"""Build a five-organ patient scene with separate baseline and display assets."""

import argparse
import csv
import json

from matplotlib.patches import Patch
from matplotlib.colors import to_rgb
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import vtk

from learning_outputs import (
    PROJECT_ROOT, SAMPLE_DIR, configure_figures, output_directory,
    save_svg, save_table, write_notes,
)
from mesh_processing import read_baseline, to_polydata
from mesh_viewer import MeshViewer
from organ_scene_viewer import OrganSceneViewer
from surface_reconstruction import reconstruct_binary_mask, topology_statistics


ORGANS = [
    ("liver", "#ef694c"), ("heart", "#b14b6f"), ("spleen", "#8963a8"),
    ("kidney_left", "#387cab"), ("kidney_right", "#409d87"),
]
LIVER_VARIANTS = {
    "baseline": None, "smoothed": "smoothed.vtp",
    "smoothed50": "smoothed_reduced_50pct.vtp",
    "smoothed80": "smoothed_reduced_80pct.vtp",
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def export_mesh(mesh, directory, stem, organ, role, unit_note):
    obj_path = directory / f"{stem}.obj"
    mesh.export(str(obj_path), file_type="obj")
    text = obj_path.read_text(encoding="utf-8")
    obj_path.write_text(f"# Organ: {organ}; role: {role}; frame: RAS; coordinates in mm. "
                        + unit_note + "\n" + text, encoding="utf-8")
    polydata = to_polydata(mesh)
    for key, value in [("CoordinateFrame", "RAS"), ("LengthUnit", "mm"),
                       ("UnitInterpretation", unit_note), ("OrganName", organ),
                       ("RepresentationRole", role)]:
        field = vtk.vtkStringArray()
        field.SetName(key)
        field.InsertNextValue(value)
        polydata.GetFieldData().AddArray(field)
    vtp_path = directory / f"{stem}.vtp"
    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetInputData(polydata)
    writer.SetFileName(str(vtp_path))
    if writer.Write() != 1:
        raise OSError(f"Could not export: {vtp_path}")
    return {"obj": f"meshes/{obj_path.name}", "vtp": f"meshes/{vtp_path.name}"}


def save_liver_review(directory, unit_note):
    source = PROJECT_ROOT / "outputs" / "06_mesh_processing" / "assumed_mm"
    summary = read_csv(source / "processing_summary.csv")
    distances = read_csv(source / "surface_distances.csv")
    uses = ["Keep as the label-geometry reference", "Smoothing exploration",
            "Recommended for this scene's liver display", "Optional lighter preview; larger local changes"]
    rows = []
    for row, use in zip(summary, uses):
        samples = [item for item in distances if item["Variant"] == row["Variant"]]
        p95 = max(float(item["P95 (mm)"]) for item in samples)
        maximum = max(float(item["Max (mm)"]) for item in samples)
        rows.append([row["Variant"], row["Triangles"], row["Removed (%)"],
                     row["Volume change (%)"], f"{p95:.6f}", f"{maximum:.6f}", use])
    save_table(directory, "liver_representation_review", "Why the scene uses the 50% liver display mesh",
               ["Variant", "Triangles", "Actual removal (%)", "Volume change (%)", "Larger directional P95 (mm)", "Larger directional max (mm)", "Suggested role"],
               rows,
               "Distances are vertex-sampled, not anatomical errors or exact continuous Hausdorff distances. "
               "All smoothed variants also change small cavity shapes; the baseline is retained. " + unit_note,
               widths=[0.22, 0.09, 0.11, 0.11, 0.13, 0.13, 0.21])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assume-unit", choices=["mm"],
                        help="Explicitly interpret unknown NIfTI spatial units as mm, as in steps 04 and 05.")
    parser.add_argument("--liver-display", choices=list(LIVER_VARIANTS), default="smoothed50",
                        help="Liver representation used for display (default: smoothed50).")
    parser.add_argument("--no-show", action="store_true", help="Save the scene without opening its interactive window.")
    args = parser.parse_args()
    configure_figures()
    ct_image = nib.as_closest_canonical(nib.load(SAMPLE_DIR / "ct.nii.gz"))
    header_unit = ct_image.header.get_xyzt_units()[0]
    mm_per_unit = {"mm": 1.0, "meter": 1000.0, "micron": 0.001}
    if args.assume_unit and header_unit not in {"unknown", args.assume_unit}:
        parser.error("The assumption conflicts with the declared header unit.")
    unit = args.assume_unit if header_unit == "unknown" else header_unit
    if unit not in mm_per_unit:
        parser.error("The CT unit is unknown; explicitly pass --assume-unit mm.")
    mode = f"assumed_{unit}" if header_unit == "unknown" else "header_units"
    if mode != "assumed_mm":
        parser.error("This learning step uses the existing assumed_mm liver experiment; use that same source and unit policy.")
    unit_note = "Header unit unknown; mm explicitly assumed."
    affine_mm = ct_image.affine.copy()
    affine_mm[:3, :] *= mm_per_unit[unit]
    directory = output_directory("07_multi_organ_scene", mode)
    geometry_directory = directory / "meshes"
    geometry_directory.mkdir(exist_ok=True)
    stage05 = PROJECT_ROOT / "outputs" / "05_liver_reconstruction" / mode
    stage06 = PROJECT_ROOT / "outputs" / "06_mesh_processing" / mode
    previous_liver, previous_unit_note = read_baseline(stage05 / "liver.vtp")
    if previous_unit_note != unit_note:
        raise ValueError("The step 05 liver unit interpretation differs from this scene.")
    prior_volumes = {row["Organ"]: row for row in read_csv(
        PROJECT_ROOT / "outputs" / "04_organ_volumes" / mode / "organ_summary.csv")}

    records, alignment_rows, comparison_rows = [], [], []
    for name, color in ORGANS:
        print("Reconstructing baseline:", name)
        image = nib.as_closest_canonical(nib.load(SAMPLE_DIR / "segmentations" / f"{name}.nii.gz"))
        shape_match = image.shape == ct_image.shape
        affine_match = bool(np.allclose(image.affine, ct_image.affine, rtol=0, atol=1e-4))
        units_match = image.header.get_xyzt_units()[0] == header_unit
        alignment_rows.append([name, str(image.shape), f"{float(np.max(np.abs(image.affine - ct_image.affine))):.8g}",
                               image.header.get_xyzt_units()[0], "PASS" if shape_match and affine_match and units_match else "FAIL"])
        if not (shape_match and affine_match and units_match):
            save_table(directory, "alignment_checks", "Check all masks against the CT grid",
                       ["Organ", "Array shape", "Max affine difference", "Header unit", "Result"], alignment_rows)
            raise ValueError(f"The {name} mask does not share the CT grid and unit policy.")
        values = np.asanyarray(image.dataobj)
        if not np.all(np.isin(values, [0, 1])):
            raise ValueError(f"Expected a binary mask for {name}.")
        result = reconstruct_binary_mask(values, affine_mm)
        del values
        raw = result.mesh
        quality = topology_statistics(raw)
        if not quality["valid_volume"]:
            raise ValueError(f"The {name} baseline fails the volume checks; inspect it before scene assembly.")
        mask_ml = result.voxel_count * result.voxel_volume_mm3 / 1000
        raw_ml = float(raw.volume) / 1000
        prior = prior_volumes.get(name)
        prior_match = bool(prior is not None and int(prior["Foreground voxels"]) == result.voxel_count
                           and np.isclose(float(prior["Mask volume (mL)"]), mask_ml, rtol=0, atol=1e-6))
        comparison_rows.append([name, result.voxel_count, f"{mask_ml:.6f}", f"{raw_ml:.6f}",
                                f"{100 * (raw_ml / mask_ml - 1):+.6f}", "MATCH" if prior_match else "DIFFERS / unavailable"])
        display, display_role = raw, "baseline"
        display_source = "Fresh Marching Cubes baseline from the source mask"
        if name == "liver":
            current_matches_saved = (
                raw.vertices.shape == previous_liver.vertices.shape
                and raw.faces.shape == previous_liver.faces.shape
                and np.array_equal(raw.faces, previous_liver.faces)
                and np.allclose(raw.vertices, previous_liver.vertices, rtol=0, atol=1e-6)
            )
            if not current_matches_saved:
                raise ValueError("The fresh liver differs from step 05; regenerate steps 05 and 06 before reusing a display asset.")
            if args.liver_display != "baseline":
                display_path = stage06 / LIVER_VARIANTS[args.liver_display]
                display, display_note = read_baseline(display_path)
                if display_note != unit_note or not topology_statistics(display)["valid_volume"]:
                    raise ValueError("The selected liver display asset has incompatible units or fails volume checks.")
                display_role = args.liver_display
                display_source = display_path.relative_to(PROJECT_ROOT).as_posix()
        baseline_files = export_mesh(raw, geometry_directory, f"{name}_baseline", name, "baseline", unit_note)
        display_files = (baseline_files if display_role == "baseline" else export_mesh(
            display, geometry_directory, f"{name}_display_{display_role}", name, "display", unit_note))
        records.append({
            "name": name, "color": color, "baseline_mesh": raw, "display_mesh": display,
            "quality": quality, "display_role": display_role, "display_source": display_source,
            "baseline_files": baseline_files, "display_files": display_files,
            "mask_ml": mask_ml, "baseline_ml": raw_ml,
            "display_ml": float(display.volume) / 1000,
        })

    save_table(directory, "alignment_checks", "Five organs, one patient coordinate grid",
               ["Organ", "Array shape", "Max affine difference", "Header unit", "Result"], alignment_rows,
               "All masks share the CT shape, affine, and unit policy. Each mesh keeps its source-derived RAS position. " + unit_note,
               widths=[0.20, 0.25, 0.20, 0.17, 0.18])
    save_table(directory, "voxel_surface_volumes", "Compare voxel counts and unsmoothed surfaces for every organ",
               ["Organ", "Mask voxels", "Mask volume (mL)", "Baseline mesh volume (mL)", "Mesh vs mask (%)", "Step 04 mask check"],
               comparison_rows, "Measurements refer to the source labels and their baseline meshes, before display processing. " + unit_note,
               widths=[0.19, 0.13, 0.18, 0.20, 0.14, 0.16])
    summary_rows, bounds_rows, role_rows = [], [], []
    for record in records:
        raw, display, quality = record["baseline_mesh"], record["display_mesh"], record["quality"]
        summary_rows.append([record["name"], len(raw.faces), len(display.faces),
                             f"{record['baseline_ml']:.6f}", f"{record['display_ml']:.6f}",
                             quality["connected_face_components"], quality["valid_volume"]])
        fmt = lambda point: "(" + ", ".join(f"{value:.3f}" for value in point) + ")"
        bounds_rows.append([record["name"], fmt(raw.bounds[0]), fmt(raw.bounds[1]), fmt(raw.center_mass)])
        role_rows.append([record["name"], "Unsmoothed baseline", record["display_role"], record["display_source"]])
    save_table(directory, "organ_summary", "Keep baseline and display measurements separate",
               ["Organ", "Baseline triangles", "Display triangles", "Baseline volume (mL)", "Display volume (mL)", "Baseline shells", "Volume valid"],
               summary_rows, "Only the liver reuses a reviewed processed representation by default. Other organs initially retain baseline geometry. " + unit_note,
               widths=[0.19, 0.14, 0.14, 0.17, 0.17, 0.10, 0.09])
    save_table(directory, "organ_positions", "Every organ remains in the same patient RAS frame",
               ["Organ", "Baseline world minimum (mm)", "Baseline world maximum (mm)", "Baseline volume centroid (mm)"],
               bounds_rows, "RAS: +X toward Right, +Y toward Anterior, +Z toward Superior. No organ is individually translated to the origin. " + unit_note,
               widths=[0.16, 0.28, 0.28, 0.28])
    save_table(directory, "asset_roles", "Know which mesh is used for measurement and for viewing",
               ["Organ", "Measurement reference", "Display representation", "Display source"], role_rows,
               "Each baseline is retained. The liver processing recommendation is specific to this experiment and overall-organ display.",
               widths=[0.16, 0.21, 0.20, 0.43])
    save_liver_review(directory, unit_note)

    manifest = {
        "schema_version": 1, "subject": "s0011", "coordinate_frame": "RAS", "length_unit": "mm",
        "source_header_unit": header_unit, "unit_interpretation": unit_note,
        "voxel_to_world_mm": affine_mm.tolist(), "default_liver_display": args.liver_display,
        "asset_paths_relative_to": "This manifest's directory", "organs": [],
    }
    for record in records:
        manifest["organs"].append({
            "name": record["name"], "color": record["color"],
            "baseline": record["baseline_files"], "display": record["display_files"],
            "display_representation": record["display_role"], "display_source": record["display_source"],
            "baseline_volume_ml": record["baseline_ml"], "display_volume_ml": record["display_ml"],
        })
    (directory / "scene_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    scene = OrganSceneViewer(records, unit_note)
    try:
        views = [("Oblique", (1, 1, 0.7)), ("Anterior", (0, 1, 0)), ("Posterior", (0, -1, 0))]
        figure, axes = plt.subplots(2, 3, figsize=(15, 11), layout="constrained")
        for row in range(2):
            scene.liver_transparency(row == 1)
            for column, (title, direction) in enumerate(views):
                axis = axes[row, column]
                axis.imshow(scene.snapshot(direction, (0, 0, 1)))
                axis.set_title(title)
                axis.set_xticks([])
                axis.set_yticks([])
                for spine in axis.spines.values():
                    spine.set_visible(False)
        axes[0, 0].set_ylabel("Opaque organs", fontsize=11)
        axes[1, 0].set_ylabel("Liver opacity = 0.35", fontsize=11)
        handles = [Patch(facecolor=record["color"], label=record["name"].replace("_", " ")) for record in records]
        figure.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False)
        figure.suptitle("Five organs in their shared patient frame\n" + unit_note, fontsize=14)
        save_svg(figure, directory / "patient_scene_views.svg", "Five-organ scene from three viewpoints")
        plt.close(figure)
        scene.liver_transparency(False)

        gallery, gallery_axes = plt.subplots(1, 5, figsize=(17, 5), layout="constrained")
        shared_radius = scene.radius
        for axis, record in zip(gallery_axes, records):
            viewer = MeshViewer(record["display_mesh"], unit_note)
            try:
                viewer.radius = shared_radius
                viewer.actor.GetProperty().SetColor(*to_rgb(record["color"]))
                axis.imshow(viewer.snapshot((1, 1, 0.7), (0, 0, 1)))
                axis.set_title(record["name"].replace("_", " "))
                axis.set_xlabel(f"{len(record['display_mesh'].faces):,} display triangles", fontsize=9)
                axis.set_xticks([])
                axis.set_yticks([])
                for spine in axis.spines.values():
                    spine.set_visible(False)
            finally:
                viewer.close()
        gallery.suptitle("Individual organ views: same scale, separate camera focus; geometry remains in RAS", fontsize=13)
        save_svg(gallery, directory / "organ_gallery.svg", "Five organs at a shared display scale")
        plt.close(gallery)

        command = f"python scripts\\07_build_organ_scene.py --assume-unit mm --liver-display {args.liver_display}"
        write_notes(directory, "Step 07: build a multi-organ patient scene", command, [
            "Start with patient_scene_views.svg. Organs are reconstructed from masks already "
            "sharing one CT grid. The image affine places each mesh directly in the common "
            "patient RAS frame. No manual layout or organ-to-organ registration is applied. " + unit_note,
            "The top row shows opaque organs; the bottom row makes only the liver translucent "
            "to reveal structures behind it. Organ gallery cameras focus separately but share "
            "one scale. Camera framing changes the view, never the exported coordinates.",
            "Read liver_representation_review.svg with the step 06 REVIEW.md. The default "
            "liver display uses the reviewed smoothed 50% reduction variant. It balances triangle "
            "count against the measured whole-organ deviations in this subject. Small cavity "
            "shapes changed strongly during smoothing, so the unsmoothed baseline is retained.",
            "Other organs start with their own unsmoothed baseline representations. The liver "
            "experiment is not treated as evidence that the same smoothing parameters work for every organ.",
            "alignment_checks.svg records grid compatibility; voxel_surface_volumes.svg compares "
            "fresh voxel counts and baseline surface volumes with step 04. organ_summary.svg "
            "keeps baseline and display measurements separate. These geometry checks do not "
            "independently validate anatomical correctness or completeness of scan coverage.",
            "organ_positions.svg records baseline bounds and volume centroids in mm. "
            "asset_roles.svg and scene_manifest.json connect each named organ to its baseline "
            "and display OBJ/VTP files. Paths in the manifest are relative to this directory. "
            "The manifest is a small learning-project format, not an NVIDIA Patient Bundle or USD file.",
            "The fresh liver baseline is checked against the saved step 05 geometry before "
            "reusing its processed asset, protecting against stale source data. Original step "
            "05 and 06 files are read without modification.",
            "In the interactive scene, F1 through F5 toggle the organs in the listed order. "
            "F6 shows all organs and F7 toggles liver opacity. Mouse and w/s/r controls match "
            "earlier viewers. Use --liver-display baseline to view the original liver instead. "
            "Use --no-show to save without opening the interactive window.",
        ])
        print("Display liver:", args.liver_display)
        for record in records:
            print(f"{record['name']}: baseline {len(record['baseline_mesh'].faces):,} triangles; "
                  f"display {len(record['display_mesh'].faces):,} triangles")
        if not args.no_show:
            scene.show_scene()
    finally:
        scene.close()


if __name__ == "__main__":
    main()
