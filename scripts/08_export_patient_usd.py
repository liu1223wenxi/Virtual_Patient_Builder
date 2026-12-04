"""Import reviewed meshes into Patient Digital Twin, export USD, and verify readback."""

import argparse
import json

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
import matplotlib.pyplot as plt
import numpy as np
from patient_digital_twin import HumanBody, SimpleImporter, System

from learning_outputs import PROJECT_ROOT, configure_figures, output_directory, save_svg, save_table, write_notes
from mesh_processing import read_baseline
from organ_scene_viewer import OrganSceneViewer
from patient_usd import ROUNDTRIP_TOLERANCE_MM, decorate_usd, inspect_usd, write_meter_obj


def format_point(point, decimals=9):
    return "(" + ", ".join(f"{value:.{decimals}f}" for value in point) + ")"


def save_pipeline_diagram(directory):
    figure, axis = plt.subplots(figsize=(16, 4))
    axis.set_axis_off()
    boxes = [
        ("Step 07 meshes", "Patient RAS\nCoordinates in mm"),
        ("Meter OBJ files", "Multiply vertices\nby 0.001 once"),
        ("SimpleImporter", "Load named meshes\nwithout resizing"),
        ("AnatomyCollection", "Five structures\nNames and kinds"),
        ("HumanBody", "Wrap anatomy\nExport through API"),
        ("USD stage", "/HumanBody\nAnatomy + Looks"),
    ]
    for n, (title, detail) in enumerate(boxes):
        x = 0.01 + n * 0.166
        box = FancyBboxPatch((x, 0.28), 0.145, 0.45, boxstyle="round,pad=0.005",
                             transform=axis.transAxes, facecolor="#edf4f8", edgecolor="#28658c")
        axis.add_patch(box)
        axis.text(x + 0.0725, 0.62, title, ha="center", va="center", fontsize=10,
                  fontweight="bold", transform=axis.transAxes, color="#18384b")
        axis.text(x + 0.0725, 0.44, detail, ha="center", va="center", fontsize=9,
                  transform=axis.transAxes, linespacing=1.5)
        if n < len(boxes) - 1:
            axis.add_patch(FancyArrowPatch((x + 0.148, 0.5), (x + 0.163, 0.5),
                                           transform=axis.transAxes, arrowstyle="-|>",
                                           mutation_scale=12, color="#28658c"))
    figure.suptitle("Step 08: carry the existing geometry into Patient Digital Twin and OpenUSD", fontsize=15)
    figure.text(0.5, 0.10, "Two independent exports: baseline geometry and current display geometry. No CT attached in this step.",
                 ha="center", fontsize=10)
    save_svg(figure, directory / "patient_twin_pipeline.svg", "Mesh-to-Patient Digital Twin-to-USD pipeline")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true", help="Export and verify files without opening the USD-readback preview.")
    args = parser.parse_args()
    configure_figures()
    scene_directory = PROJECT_ROOT / "outputs" / "07_multi_organ_scene" / "assumed_mm"
    manifest_path = scene_directory / "scene_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["coordinate_frame"] != "RAS" or manifest["length_unit"] != "mm":
        raise ValueError("Expected the step 07 scene in patient RAS millimeters.")
    entries = manifest["organs"]
    names = [entry["name"] for entry in entries]
    if len(names) != 5 or set(names) != {"liver", "heart", "spleen", "kidney_left", "kidney_right"}:
        raise ValueError("Expected the five reviewed organs from step 07.")
    unit_note = manifest["unit_interpretation"]
    metadata = {entry["name"]: dict(entry) for entry in entries}
    palette = {entry["name"]: entry["color"] for entry in entries}
    directory = output_directory("08_patient_digital_twin_usd", "assumed_mm")

    object_rows, catalog_rows, import_rows, visibility_rows = [], [], [], []
    stage_rows, size_rows, unit_rows, sample_rows = [], [], [], []
    all_passed = True
    role_results = {}
    for role in ["baseline", "display"]:
        sources = {}
        meter_paths = {}
        for entry in entries:
            name = entry["name"]
            source_path = scene_directory / entry[role]["vtp"]
            mesh_mm, mesh_note = read_baseline(source_path)
            if mesh_note != unit_note:
                raise ValueError(f"The source unit interpretation differs for {role}/{name}.")
            sources[name] = mesh_mm
            destination = directory / "inputs_meters" / role / f"{name}.obj"
            write_meter_obj(mesh_mm, destination, unit_note)
            meter_paths[name] = destination

        print("Building Patient Digital Twin objects:", role)
        # Our geometry already uses the shared patient RAS frame, expressed in meters.
        anatomy = SimpleImporter(meter_paths, body_to_imaging=np.eye(4)).to_anatomy_collection()
        body = HumanBody(anatomy)
        object_rows.extend([
            [role, "SimpleImporter", len(meter_paths), "Reads named OBJ meshes whose numeric coordinates are already meters."],
            [role, "AnatomyCollection", len(anatomy.structures), "Owns a dictionary of AnatomicalStructure objects and source registration."],
            [role, "HumanBody", len(body.anatomy.structures), "Wraps anatomy; CT attachment is empty in this step."],
        ])
        for name in names:
            structure = body.anatomy.structures[name]
            source = sources[name]
            actual_mm = structure.world_vertices * 1000
            shape_match = actual_mm.shape == source.vertices.shape
            error = (float(np.linalg.norm(actual_mm - source.vertices, axis=1).max())
                     if shape_match else float("inf"))
            faces_match = bool(np.array_equal(structure.mesh.faces, source.faces))
            import_ok = bool(error <= ROUNDTRIP_TOLERANCE_MM and faces_match)
            import_rows.append([role, name, len(structure.mesh.vertices), len(structure.mesh.faces),
                                f"{error:.9f}", faces_match, import_ok])
            if not import_ok:
                save_table(directory, "pdt_import_checks", "Check geometry immediately after SimpleImporter",
                           ["Role", "Organ", "Vertices", "Triangles", "Max error (mm)", "Same indices", "PASS"], import_rows)
                raise ValueError(f"Patient Digital Twin import changed the geometry beyond tolerance: {role}/{name}")
            systems = [system.value for system in System
                       if name in {item.name for item in anatomy.select(system=system)}]
            metadata[name]["systems"] = ", ".join(systems)
            catalog_rows.append([role, name, structure.kind.value, ", ".join(systems),
                                 bool(np.allclose(structure.local_to_body, np.eye(4))), structure.enabled])
        for enabled in [True, False, True]:
            anatomy.set_structure_enabled("liver", enabled)
            liver = anatomy.structures["liver"]
            visibility_rows.append([role, enabled, len(liver.mesh.vertices),
                                    "None" if liver.vertices is None else len(liver.vertices),
                                    "None" if liver.faces is None else len(liver.faces)])
        # Every structure is enabled again before exporting; no new geometry repairs run.
        ascii_path = directory / f"patient_{role}.usda"
        body.export_to_usd(ascii_path, repair_body=False)
        stage = decorate_usd(ascii_path, metadata, role, unit_note)
        binary_path = directory / f"patient_{role}.usdc"
        if not stage.GetRootLayer().Export(str(binary_path)):
            raise RuntimeError(f"Could not write binary USD: {binary_path}")
        checks_for_role = []
        for path in [ascii_path, binary_path]:
            print("Reopening and checking:", path.name)
            info, checks, usd_meshes, tree = inspect_usd(path, sources, palette)
            all_passed = all_passed and info["all_checks_pass"]
            checks_for_role.extend(checks)
            stage_rows.append([path.name, info["meters_per_unit"], info["up_axis"], info["default_prim"],
                               info["mesh_count"], info["prim_count"], info["all_checks_pass"]])
            size_rows.append([path.name, "ASCII text" if path.suffix == ".usda" else "Binary crate",
                              f"{info['size_mib']:.6f}"])
            if path.suffix == ".usdc":
                role_results[role] = {"sources": sources, "usd_meshes": usd_meshes}
                for name in names:
                    sample_rows.append([role, name, format_point(sources[name].vertices[0], 6),
                                        format_point(anatomy.structures[name].world_vertices[0], 9),
                                        format_point(usd_meshes[name]["display_mesh"].vertices[0], 6)])
                if role == "display":
                    save_table(directory, "usd_scene_tree", "Read the actual display USD prim hierarchy",
                               ["Prim path", "USD type", "Anatomy name", "Anatomy kind"], tree,
                               "Xform stores placement; Scope groups prims; Mesh stores points and face indices; Looks contains Material and Shader prims.",
                               widths=[0.55, 0.15, 0.18, 0.12])
        save_table(directory, f"usd_roundtrip_{role}", f"Verify {role} geometry in both USD encodings",
                   ["Encoding", "Organ", "Vertices", "Triangles", "Same indices", "Max error (mm)", "Material matches", "PASS"],
                   checks_for_role,
                   f"All world-space vertices are checked against the step 07 source. Numerical tolerance: {ROUNDTRIP_TOLERANCE_MM} mm; this is not an anatomical-accuracy threshold. " + unit_note,
                   widths=[0.09, 0.16, 0.11, 0.12, 0.12, 0.16, 0.14, 0.10])

    save_table(directory, "pdt_object_model", "Understand the objects created by Patient Digital Twin",
               ["Role", "Object / class", "Structures or files", "Responsibility"], object_rows,
               "An AnatomicalStructure contains local MeshGeometry plus rigid placements, kind, and enabled state. This example uses identity placements.",
               widths=[0.13, 0.23, 0.16, 0.48])
    save_table(directory, "anatomy_catalog", "Names, kinds, systems, and placements",
               ["Role", "Organ", "Kind", "Catalog systems", "Identity placement", "Enabled"], catalog_rows,
               "Systems come from the installed package's catalog through AnatomyCollection.select. All poses retain the shared patient frame.",
               widths=[0.12, 0.18, 0.12, 0.30, 0.16, 0.12])
    save_table(directory, "pdt_import_checks", "Check the mm-to-meter import before USD export",
               ["Role", "Organ", "Vertices", "Triangles", "Max error (mm)", "Same indices", "PASS"], import_rows,
               "Source coordinates in mm are compared with Patient Digital Twin world coordinates multiplied by 1000. Index arrays must match exactly.",
               widths=[0.12, 0.18, 0.13, 0.14, 0.17, 0.15, 0.11])
    save_table(directory, "visibility_demo", "Hiding an anatomy structure keeps its stored mesh",
               ["Role", "Enabled", "Stored mesh vertices", "Exposed vertices", "Exposed faces"], visibility_rows,
               "The sequence is enabled, hidden, enabled again. When hidden, public geometry properties return None while structure.mesh retains its arrays. All are enabled for export.",
               widths=[0.14, 0.14, 0.25, 0.25, 0.22])
    save_table(directory, "usd_stage_metadata", "Check the exported stage's physical interpretation",
               ["File", "Meters per unit", "Up axis", "Default prim", "Meshes", "All prims", "PASS"], stage_rows,
               "No CT is attached, so the installed official exporter writes metersPerUnit=1 and Z-up. XYZ coordinates retain the patient RAS directions recorded in custom metadata.",
               widths=[0.29, 0.14, 0.10, 0.19, 0.09, 0.09, 0.10])
    save_table(directory, "coordinate_examples", "Follow real vertices through units and serialization",
               ["Role", "Organ", "Step 07 vertex 0 (mm)", "PDT world vertex 0 (m)", "USDC world vertex 0 (converted to mm)"], sample_rows,
               "Each row tracks vertex ID 0 within that representation. All vertices, not just these examples, are checked by the round-trip tables.",
               widths=[0.10, 0.14, 0.24, 0.26, 0.26])
    unit_rows = [
        ["Step 07 geometry", "RAS; mm", "Source header unit remains unknown; the explicit mm interpretation is retained."],
        ["OBJ prepared for SimpleImporter", "RAS; m", "Each vertex coordinate is multiplied by 0.001 once; faces are unchanged."],
        ["Patient Digital Twin geometry", "Local/body/world m", "Identity placements keep local, body, and world coordinates numerically identical in this example."],
        ["USD point data and transforms", "Stage units; metersPerUnit=1", "The official geometry-only export encodes points in meters; metadata gives the physical scale."],
        ["USD stage up axis", "Z", "Z-up metadata is consistent with patient +Z toward Superior; metadata alone does not rotate the geometry."],
        ["Numerical readback", "World points x metersPerUnit x 1000", "Apply the full USD transform hierarchy before converting to mm for source comparison."],
        ["VTK preview", "RAS; mm", "Only the reread mesh for the existing viewer is converted back to mm; the USD file remains in meters."],
        ["Palette", "sRGB hex -> linear USD RGB", "Both displayColor and bound UsdPreviewSurface diffuseColor are updated. The VTK preview converts the read colors back to sRGB."],
        ["Export repair policy", "repair_body=False", "Keep reviewed triangle geometry and cavity boundaries; geometry and volume validity are checked explicitly."],
    ]
    save_table(directory, "units_and_frames", "Avoid a thousand-fold scale error",
               ["Stage", "Convention", "Meaning"], unit_rows,
               "Numeric coordinate conversion and stage unit metadata must agree. Changing a unit label does not itself rewrite existing point arrays.",
               widths=[0.25, 0.26, 0.49])
    save_table(directory, "usd_file_sizes", "Compare text and binary encodings of the same scenes",
               ["File", "Encoding", "File size (MiB)"], size_rows,
               "USDA is readable scene text; USDC is the binary crate encoding. Each encoding is independently reopened and checked.")
    save_pipeline_diagram(directory)
    if not all_passed:
        raise RuntimeError("Some USD readback checks failed. Read usd_roundtrip_*.svg and usd_stage_metadata.svg before using these files.")

    # Render meshes reconstructed from USDC data, not cached pre-export source meshes.
    comparison, axes = plt.subplots(2, 2, figsize=(12, 11), layout="constrained")
    display_order = names
    usd_display = [role_results["display"]["usd_meshes"][name] for name in display_order]
    reference_scene = OrganSceneViewer(usd_display, unit_note)
    common_center, common_radius = reference_scene.center.copy(), reference_scene.radius
    reference_scene.close()
    for row, role in enumerate(["baseline", "display"]):
        before = [{"name": name, "color": palette[name], "display_mesh": role_results[role]["sources"][name]}
                  for name in names]
        after = [role_results[role]["usd_meshes"][name] for name in names]
        for column, records in enumerate([before, after]):
            viewer = OrganSceneViewer(records, unit_note)
            try:
                viewer.center, viewer.radius = common_center.copy(), common_radius
                viewer.liver_transparency(True)
                axes[row, column].imshow(viewer.snapshot((1, 1, 0.7), (0, 0, 1)))
                axes[row, column].set_title(f"{role.title()}: " + ("step 07 source" if column == 0 else "reread from USDC"))
                axes[row, column].set_xticks([])
                axes[row, column].set_yticks([])
                for spine in axes[row, column].spines.values():
                    spine.set_visible(False)
            finally:
                viewer.close()
    comparison.suptitle("Inspect both representations before export and after USD readback\n"
                         "Common camera; liver opacity 0.35 for this preview only", fontsize=13)
    comparison.legend(handles=[Patch(facecolor=palette[name], label=name.replace("_", " ")) for name in names],
                       loc="outside lower center", ncol=5, frameon=False)
    save_svg(comparison, directory / "usd_readback_comparison.svg", "Source geometry and USD-readback comparison")
    plt.close(comparison)

    summary = {"subject": manifest["subject"], "source_scene": str(manifest_path.relative_to(PROJECT_ROOT)),
               "unit_interpretation": unit_note, "pdt_coordinate_unit": "m",
               "roundtrip_tolerance_mm": ROUNDTRIP_TOLERANCE_MM, "repair_body": False,
               "all_checks_pass": all_passed, "stages": stage_rows}
    (directory / "export_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_notes(directory, "Step 08: Patient Digital Twin and OpenUSD export",
                "python scripts\\08_export_patient_usd.py", [
        "Read patient_twin_pipeline.svg and pdt_object_model.svg first. Named meter-coordinate "
        "OBJ files enter the official SimpleImporter, which returns AnatomyCollection; HumanBody "
        "wraps that collection and exports with its official export_to_usd method.",
        "Both baseline and display are exported independently. patient_baseline.usda/.usdc "
        "retain the raw geometry references; patient_display.usda/.usdc use the step 07 "
        "representations, including the reviewed 50% liver display mesh.",
        "Read units_and_frames.svg with coordinate_examples.svg. Inputs were mm, whereas "
        "SimpleImporter requires m. Vertex coordinates are explicitly multiplied by 0.001. "
        "This geometry-only export uses metersPerUnit=1 and Z-up. Patient RAS positions are "
        "not recentered or rotated. The inherited mm assumption remains recorded in metadata.",
        "anatomy_catalog.svg shows kinds and systems from the installed package. "
        "visibility_demo.svg demonstrates that hiding a structure retains its MeshGeometry. "
        "Every structure is re-enabled before export.",
        "usd_scene_tree.svg is read from the actual exported display stage. /HumanBody is "
        "the default Xform; Anatomy contains named Mesh prims; Looks contains bound Material "
        "and Shader prims. The framework authors anatomy:name and anatomy:kind custom data. "
        "Learning metadata records representation roles, source palette, and unit interpretation.",
        "Read pdt_import_checks.svg and both usd_roundtrip tables. All vertices are checked in "
        "world space, all triangle index arrays must match, and the unit/up-axis/default-prim "
        "metadata, material colors, visibility, and volume validity are checked. The numerical "
        "tolerance accommodates serialization precision; it is not a claim of anatomical accuracy.",
        "USD materials use linear RGB derived from the scene's sRGB hex palette. Reopened "
        "colors are converted back for the existing VTK preview. That preview is a rendering "
        "of USD-read geometry through VTK, not a test of a Hydra renderer or usdview.",
        "usd_readback_comparison.svg uses the same camera for source and reread geometry. "
        "Only the preview makes the liver translucent; exported USD organs remain opaque. "
        "The interactive scene is reconstructed from patient_display.usdc and keeps the "
        "F1-F7 organ and transparency controls from step 07.",
        "This step exports geometry and materials only. CT attachment, vessel centerlines, "
        "and a formal Patient Bundle can be studied separately. inputs_meters/ retains the "
        "actual meter-coordinate OBJ files so you can examine the import boundary.",
        "Method references:\n\nhttps://isaac-for-healthcare.github.io/digital-twin-pipelines/patient-digital-twin/\n\n"
        "https://openusd.org/release/api/group___usd_geom_linear_units__group.html",
    ])
    print("Patient Digital Twin import and USD readback: all checks passed.")
    for row in stage_rows:
        print(f"{row[0]}: {row[4]} meshes; metersPerUnit={row[1]}; upAxis={row[2]}; PASS={row[-1]}")
    if not args.no_show:
        viewer = OrganSceneViewer(usd_display, unit_note)
        try:
            viewer.show_scene()
        finally:
            viewer.close()


if __name__ == "__main__":
    main()
