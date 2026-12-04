"""Attach native CT, export an official Patient Bundle, and verify all saved artifacts."""

import argparse
import json

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from patient_digital_twin import HumanBody, SimpleImporter, System
from patient_digital_twin.scan_volume import from_nifti, load_artifact
import yaml

from learning_outputs import PROJECT_ROOT, SAMPLE_DIR, configure_figures, output_directory, save_table, write_notes
from mesh_processing import read_baseline
from patient_bundle_learning import (
    artifact_path, maximum_array_difference, new_run_directory, save_affine_tables,
    save_ct_mesh_figure,
)
from patient_usd import ROUNDTRIP_TOLERANCE_MM, decorate_usd, inspect_usd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assume-unit", choices=["mm"],
                        help="Explicitly retain the earlier mm interpretation of unknown NIfTI header units.")
    parser.add_argument("--representation", choices=["baseline", "display"], default="baseline",
                        help="Organ geometry to include (default: baseline, for CT/label comparison).")
    parser.add_argument("--no-show", action="store_true", help="Save outputs without opening the CT/mesh comparison window.")
    args = parser.parse_args()
    configure_figures()
    scene_directory = PROJECT_ROOT / "outputs" / "07_multi_organ_scene" / "assumed_mm"
    scene = json.loads((scene_directory / "scene_manifest.json").read_text(encoding="utf-8"))
    ct_path = SAMPLE_DIR / "ct.nii.gz"
    native_image = nib.load(ct_path)
    header_unit = native_image.header.get_xyzt_units()[0]
    if header_unit == "unknown" and args.assume_unit != "mm":
        parser.error("The CT header unit is unknown. Explicitly pass --assume-unit mm, as in earlier steps.")
    if (header_unit != "unknown" or scene["source_header_unit"] != "unknown"
            or scene["coordinate_frame"] != "RAS" or scene["length_unit"] != "mm"):
        parser.error("This learning step expects the unchanged s0011 source and the earlier assumed-mm scene.")
    unit_note = scene["unit_interpretation"]
    role = args.representation
    parent = output_directory("09_patient_bundle", "assumed_mm")
    directory = new_run_directory(parent)
    print("New learning run:", directory)
    entries = scene["organs"]
    names = [entry["name"] for entry in entries]
    palette = {entry["name"]: entry["color"] for entry in entries}
    metadata = {entry["name"]: dict(entry) for entry in entries}
    sources = {}
    meter_paths = {}
    for entry in entries:
        name = entry["name"]
        mesh, note = read_baseline(scene_directory / entry[role]["vtp"])
        if note != unit_note:
            raise ValueError(f"Unexpected source unit interpretation: {name}")
        sources[name] = mesh
        meter_paths[name] = (PROJECT_ROOT / "outputs" / "08_patient_digital_twin_usd"
                             / "assumed_mm" / "inputs_meters" / role / f"{name}.obj")
        if not meter_paths[name].is_file():
            raise FileNotFoundError(f"Run step 08 first; missing meter-coordinate input: {meter_paths[name]}")
    anatomy = SimpleImporter(meter_paths, body_to_imaging=np.eye(4)).to_anatomy_collection()
    body = HumanBody(anatomy)
    import_rows = []
    for name in names:
        structure = anatomy.structures[name]
        actual = structure.world_vertices * 1000
        source = sources[name]
        same_shape = actual.shape == source.vertices.shape
        error = float(np.linalg.norm(actual - source.vertices, axis=1).max()) if same_shape else float("inf")
        same_faces = bool(np.array_equal(structure.mesh.faces, source.faces))
        passed = bool(same_faces and error <= ROUNDTRIP_TOLERANCE_MM)
        import_rows.append([name, len(actual), len(structure.mesh.faces), f"{error:.9f}", same_faces, passed])
        metadata[name]["systems"] = ", ".join(system.value for system in System
            if name in {item.name for item in anatomy.select(system=system)})
    save_table(directory, "anatomy_input_checks", "Check the existing meter-coordinate inputs before CT attachment",
               ["Organ", "Vertices", "Triangles", "Max error (mm)", "Same indices", "PASS"], import_rows,
               f"Selected representation: {role}. The original source files are read without modification.")
    if not all(row[-1] for row in import_rows):
        raise ValueError("The step 08 meter inputs differ from step 07; regenerate step 08 before continuing.")

    print("Loading the native CT with the official from_nifti helper...")
    scan = from_nifti(ct_path)
    source_values = native_image.get_fdata(dtype=np.float32, caching="unchanged")
    source_exact = bool(np.array_equal(source_values, scan.values))
    source_max_difference = maximum_array_difference(source_values, scan.values)
    del source_values
    provenance = json.loads((SAMPLE_DIR / "provenance.json").read_text(encoding="utf-8"))
    expected_source_hash = provenance["sha256"]["ct.nii.gz"]
    input_rows = [
        ["Source CT hash vs dataset provenance", scan.metadata["source"]["sha256"],
         bool(scan.metadata["source"]["sha256"] == expected_source_hash)],
        ["Original spatial unit", header_unit, header_unit == "unknown"],
        ["Interpreted spatial unit", scan.metadata["output"]["world_unit"], scan.metadata["output"]["world_unit"] == "mm"],
        ["Native array axes", scan.array_axes, scan.array_axes == "ijk"],
        ["Native array shape retained", str(scan.values.shape), scan.values.shape == native_image.shape],
        ["CT values equal NiBabel float32 values", f"exact={source_exact}; max difference={source_max_difference}", source_exact],
        ["Native affine retained", "IJK -> native RAS mm", bool(np.allclose(scan.ijk_to_world, native_image.affine, rtol=0, atol=1e-12))],
        ["Physical coordinate frame", scan.frame, scan.frame == "RAS"],
        ["Resampling performed", scan.metadata["output"]["resampled"], not scan.metadata["output"]["resampled"]],
    ]
    save_table(directory, "ct_input_checks", "Verify CT values and geometry before attaching the scan",
               ["Check", "Observed value", "PASS"], input_rows, unit_note,
               widths=[0.37, 0.53, 0.10])
    if not all(row[-1] for row in input_rows):
        raise ValueError("CT input checks failed; see ct_input_checks.svg.")
    body.attach_scan(scan, source_path=ct_path)
    if not np.allclose(body.imaging.body_to_imaging, np.eye(4), rtol=0, atol=1e-12):
        raise ValueError("The existing absolute RAS geometry requires identity body-to-imaging registration.")
    save_affine_tables(directory, scan, unit_note)

    print("Exporting a new official CT + anatomy Patient Bundle...")
    bundle_directory = directory / "patient_bundle"
    manifest_path = body.export_patient_twin(
        bundle_directory, patient_id=scene["subject"], vessel_names=(), ct_exterior=False,
        repair_body=False, max_gap_m=None,
    )
    bundle = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    artifacts = bundle["artifacts"]
    volume_metadata_path = artifact_path(bundle_directory, artifacts["volume_metadata"])
    anatomy_path = artifact_path(bundle_directory, artifacts["anatomy_usd"])
    volume_path = artifact_path(bundle_directory, artifacts["hu_volume"])
    print("Reloading the saved CT and verifying its recorded SHA-256...")
    restored = load_artifact(volume_metadata_path, verify_hash=True)
    volume_exact = bool(np.array_equal(scan.values, restored.values))
    intensity_error = maximum_array_difference(scan.values, restored.values)
    bundle_checks = [
        ["Patient manifest schema", bundle.get("schema_version"), bundle.get("schema_version") == 2],
        ["Patient ID", bundle.get("patient_id"), bundle.get("patient_id") == scene["subject"]],
        ["Patient coordinate frame", bundle.get("coordinate_frame"), bundle.get("coordinate_frame") == "RAS"],
        ["Native spatial unit", bundle.get("spatial_unit"), bundle.get("spatial_unit") == "mm"],
        ["Patient meters per unit", bundle.get("meters_per_unit"), bool(np.isclose(bundle.get("meters_per_unit"), 0.001, rtol=0, atol=1e-12))],
        ["Five named structures", ", ".join(bundle["anatomy"]["structures"]), set(bundle["anatomy"]["structures"]) == set(names)],
        ["Saved CT hash", "Verified by load_artifact before reading the volume", True],
        ["Patient and scan artifact paths agree", volume_path.name,
         volume_path == (volume_metadata_path.parent / restored.metadata["output"]["file"]).resolve()],
        ["Saved array dtype", str(restored.values.dtype), restored.values.dtype == scan.values.dtype],
        ["Saved array shape", str(restored.values.shape), restored.values.shape == scan.values.shape],
        ["Saved native axis order", restored.array_axes, restored.array_axes == scan.array_axes],
        ["Full CT value equality", f"exact={volume_exact}; max difference={intensity_error}", volume_exact],
        ["Array-index affine equality", "volume.yaml: array_index_to_world", bool(np.allclose(restored.metadata["output"]["array_index_to_world"], scan.metadata["output"]["array_index_to_world"], rtol=0, atol=1e-12))],
        ["IJK-to-scan affine equality", "patient_twin.yaml: transforms.voxel_to_scan", bool(np.allclose(bundle["transforms"]["voxel_to_scan"], restored.ijk_to_world, rtol=0, atol=1e-12))],
        ["Source NIfTI unit provenance", restored.metadata["source"]["header_spatial_unit"], restored.metadata["source"]["header_spatial_unit"] == header_unit],
        ["Original CT hash retained", restored.metadata["source"]["sha256"], restored.metadata["source"]["sha256"] == expected_source_hash],
    ]
    # Preserve the reviewed geometry and palette; no CT values or sidecar hashes are altered.
    decorate_usd(anatomy_path, metadata, role, unit_note,
                 exporter="patient_digital_twin.HumanBody.export_patient_twin")
    info, geometry_checks, usd_records, tree = inspect_usd(
        anatomy_path, sources, palette, expected_meters_per_unit=restored.meters_per_unit,
    )
    embedded_ct = any(row[0] == "/HumanBody/Imaging/CT" for row in tree)
    bundle_checks.extend([
        ["Anatomy USD uses scan units", info["meters_per_unit"], bool(np.isclose(info["meters_per_unit"], 0.001, rtol=0, atol=1e-12))],
        ["Anatomy geometry and materials", "All reread USD vertices, indices, and materials checked", info["all_checks_pass"]],
        ["CT stored outside anatomy USD", f"Embedded CT prim present: {embedded_ct}", not embedded_ct],
    ])
    save_table(directory, "bundle_roundtrip_checks", "Check the reloaded Patient Bundle against its inputs",
               ["Check", "Observed value", "PASS"], bundle_checks,
               "Checks compare the complete CT array, native geometry metadata, named structures, and the anatomy USD in physical coordinates. " + unit_note,
               widths=[0.35, 0.55, 0.10])
    save_table(directory, "anatomy_usd_checks", "Anatomy USD now uses native scan units without changing physical size",
               ["Encoding", "Organ", "Vertices", "Triangles", "Same indices", "Max error (mm)", "Material matches", "PASS"], geometry_checks,
               f"Bundle USD metersPerUnit={restored.meters_per_unit}; previous geometry-only USD used 1.0. Full transforms and unit metadata are applied before comparison; tolerance={ROUNDTRIP_TOLERANCE_MM} mm.",
               widths=[0.09, 0.16, 0.11, 0.12, 0.12, 0.16, 0.14, 0.10])
    all_passed = bool(all(row[-1] for row in bundle_checks))
    if not all_passed:
        raise RuntimeError("Bundle checks failed. Read the saved checks before using this bundle.")

    metadata_rows = [
        ["Source storage dtype", str(native_image.get_data_dtype()), "Original on-disk NIfTI numeric storage type."],
        ["NIfTI proxy slope / intercept", f"{native_image.dataobj.slope} / {native_image.dataobj.inter}", "NiBabel applies the NIfTI scaling when reading floating-point values."],
        ["Source native shape", str(native_image.shape), "The original source array order is retained."],
        ["ScanVolume.values", f"{scan.array_axes}; {scan.values.shape}; {scan.values.dtype}", "Native array; read-only float32 values."],
        ["HumanBody.imaging.volume", f"kji; {body.imaging.volume.shape}", "A reordered KJI view provided by the body API; not the bundle storage order."],
        ["Reloaded volume.npy", f"{restored.array_axes}; {restored.values.shape}; {restored.values.dtype}", "Read the array_axes field in volume.yaml rather than assuming ZYX."],
        ["World frame and unit", f"{restored.frame}; {restored.metadata['output']['world_unit']}", unit_note],
        ["Intensity declaration", restored.metadata["output"]["intensity_unit"], "The official CT reader labels these values HU. This step performs no new intensity calibration or HU-to-attenuation conversion."],
        ["Intensity minimum / maximum", f"{float(scan.values.min())} / {float(scan.values.max())}", "Exact extrema of the loaded CT array, not a subsample."],
        ["Representation included", role, "Baseline is the default for CT/label geometry comparison; display is optional."],
    ]
    save_table(directory, "ct_array_and_metadata", "Separate array order, physical coordinates, and intensity meaning",
               ["Property", "Value", "Interpretation"], metadata_rows,
               "Array transposition changes indexing, not the physical scan. Export does not resample or recenter this CT.",
               widths=[0.26, 0.28, 0.46])

    point_rows = []
    sample_indices = [(0, 0, 0), tuple(size // 2 for size in native_image.shape),
                      tuple(size - 1 for size in native_image.shape)]
    for ijk in sample_indices:
        world_mm = nib.affines.apply_affine(restored.ijk_to_world, ijk)
        world_m = nib.affines.apply_affine(restored.ijk_to_ras_m, ijk)
        array_index = tuple(ijk["ijk".index(axis)] for axis in restored.array_axes)
        kji = tuple(reversed(ijk))
        point_rows.append([str(ijk), str(kji), float(scan.values[ijk]), float(body.imaging.volume[kji]),
                           float(restored.values[array_index]),
                           "(" + ", ".join(f"{value:.6f}" for value in world_mm) + ")",
                           "(" + ", ".join(f"{value:.9f}" for value in world_m) + ")"])
    save_table(directory, "ct_index_examples", "The same sampled voxel in native IJK and body KJI indexing",
               ["IJK index", "KJI index", "Input value", "Body KJI value", "Bundle value", "RAS position (mm)", "RAS position (m)"], point_rows,
               "These are voxel-center coordinates. Sample values illustrate indexing; complete-array equality is checked separately.",
               widths=[0.13, 0.13, 0.10, 0.11, 0.10, 0.21, 0.22])
    unit_rows = [
        ["PDT anatomy arrays", "m", "Reviewed mesh inputs are still meters inside HumanBody."],
        ["body_to_imaging", "Identity; maps RAS m to RAS m", "The shared absolute patient position requires no additional registration translation."],
        ["Attached scan native geometry", "RAS mm; meters_per_unit=0.001", "The missing NIfTI length unit is interpreted as mm explicitly and recorded in provenance."],
        ["Step 08 geometry-only USD", "metersPerUnit=1.0", "A numeric coordinate of 0.1 describes 0.1 m."],
        ["This bundle's anatomy USD", "metersPerUnit=0.001", "A numeric coordinate of 100 describes 0.1 m. The exporter changes numeric units, not physical size."],
        ["volume.yaml affine", "Native array index -> RAS mm", "Read array_axes together with array_index_to_world."],
        ["patient_twin.yaml voxel_to_scan", "IJK voxel index -> native scan units", "The saved manifest and ScanVolume geometry are checked for equality."],
        ["CT location in bundle", "volume.npy + volume.yaml", "The anatomy USD contains meshes and materials, rather than embedding the CT voxel array."],
    ]
    save_table(directory, "bundle_units_and_registration", "Why adding CT changes the USD unit convention",
               ["Object / artifact", "Convention", "Meaning"], unit_rows, unit_note,
               widths=[0.25, 0.30, 0.45])
    file_rows = []
    meanings = {
        "patient_twin.yaml": "Schema-2 patient manifest: ID, anatomy prim paths, physical frame/units, and artifact paths.",
        "patient_anatomy.usdc": "Mesh geometry and bound materials in the scan's physical frame and native units.",
        "volume.npy": "Complete native CT array, stored as float32 with no resampling.",
        "volume.yaml": "Schema-1 scan sidecar: axis order, affine, source provenance, intensity declaration, and saved-array SHA-256.",
    }
    for path in sorted(bundle_directory.iterdir()):
        if path.is_file():
            file_rows.append([path.name, f"{path.stat().st_size / 1024 ** 2:.6f}", meanings.get(path.name, "Additional artifact")])
    save_table(directory, "bundle_file_map", "Learn the files in the actual exported Patient Bundle",
               ["File", "Size (MiB)", "Responsibility"], file_rows,
               "This export uses the Python API with CT and five organs. No vessel arrays, navigation centerlines, or CT exterior surface were requested.",
               widths=[0.24, 0.12, 0.64])
    save_table(directory, "bundle_anatomy_tree", "Read the actual anatomy USD inside this bundle",
               ["Prim path", "USD type", "Anatomy name", "Kind"], tree,
               "CT is linked by the bundle manifest and stored in separate artifacts, so there is no embedded /HumanBody/Imaging/CT prim here.",
               widths=[0.55, 0.15, 0.18, 0.12])

    print("Building a CT / reread-USD contour comparison...")
    figure = save_ct_mesh_figure(directory, scan, restored, usd_records, unit_note)
    command = f"python scripts\\09_export_patient_bundle.py --assume-unit mm --representation {role}"
    summary = {
        "subject": scene["subject"], "representation": role, "unit_interpretation": unit_note,
        "patient_manifest": "patient_bundle/patient_twin.yaml", "all_checks_pass": all_passed,
        "native_array_axes": restored.array_axes, "native_array_shape": list(restored.values.shape),
        "source_nifti_equals_scan": source_exact, "bundle_values_equal_input": volume_exact,
        "max_intensity_difference": intensity_error, "bundle_usd_meters_per_unit": info["meters_per_unit"],
        "source_ct_sha256": expected_source_hash,
    }
    (directory / "bundle_check_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_notes(directory, "Step 09: attach CT and export a Patient Bundle", command, [
        "Read bundle_file_map.svg first, then ct_array_and_metadata.svg and "
        "bundle_units_and_registration.svg. The actual official bundle is in patient_bundle/; "
        "the figures, CSVs, and this learning README live beside it.",
        "SimpleImporter reconstructs a HumanBody from the validated step 08 meter-coordinate "
        "OBJ files. from_nifti reads the original CT without reorientation or resampling; "
        "body.attach_scan attaches it with identity RAS-meter registration. "
        "body.export_patient_twin writes the schema-2 patient manifest and scan artifacts.",
        "The original NIfTI unit remains unknown. --assume-unit mm makes the inherited "
        "interpretation explicit, and the source unit and CT file checksum survive in volume.yaml. "
        "The official reader declares HU; no independent intensity calibration is added here.",
        "The saved CT retains native IJK order in this example, while body.imaging.volume "
        "provides a KJI view. Read ct_index_examples.svg with scan_affines.svg. The complete "
        "array is compared before and after export; the sample rows are only indexing examples.",
        "The anatomy-only USD in step 08 used metersPerUnit=1.0. This bundle's anatomy USD "
        "uses native scan units, metersPerUnit=0.001. Raw point numbers change units while "
        "physical patient positions remain unchanged. All reread world vertices and face "
        "indices are checked against the source mesh representation.",
        "Read ct_input_checks.svg, bundle_roundtrip_checks.svg, and anatomy_usd_checks.svg. "
        "load_artifact verifies the saved CT SHA-256 before returning a ScanVolume. The "
        "source CT file hash is also compared with the dataset's provenance.json. Metadata "
        "and the entire saved CT array are checked, not just selected slices.",
        "ct_mesh_alignment.svg shows the verified input CT above and the reloaded bundle "
        "CT below, with contours cut from the actual bundle USD triangles. Cuts are computed "
        "in CT index space through the inverse physical affine. Some organs lie outside a "
        "selected plane; absence from one slice is expected. The comparison checks numeric "
        "spatial consistency, not independent anatomical correctness.",
        "Baseline anatomy is the default, retaining the original label-derived boundaries. "
        "--representation display creates a separate run using the reviewed display meshes. "
        "The CT data and physical frame are the same for either choice.",
        "The Python API permits this CT-plus-organs bundle with no requested vessels. "
        "Vessel navigation arrays and centerlines are absent. CT exterior extraction, mesh "
        "repairs, and vessel-gap bridging are disabled to keep this step focused on attachment "
        "and serialization. Palette/provenance annotation after export changes no geometry "
        "or CT data. The official patient and scan YAML files are not rewritten.",
        "The interactive window for this step is the saved CT/contour comparison figure. "
        "It uses the same Matplotlib zoom and pan toolbar as earlier slice figures. "
        "--no-show saves every artifact without opening it.",
        "Official workflow reference:\n\n"
        "https://isaac-for-healthcare.github.io/digital-twin-pipelines/patient-digital-twin/",
    ], rerun_policy="Every invocation creates a fresh run_### directory, as required by the official bundle exporter. Existing runs and earlier learning steps are preserved.")
    (parent / "latest_run.json").write_text(json.dumps({"directory": directory.name,
        "patient_manifest": f"{directory.name}/patient_bundle/patient_twin.yaml",
        "representation": role, "all_checks_pass": all_passed}, indent=2) + "\n", encoding="utf-8")
    print("Patient Bundle export and readback: all checks passed.")
    print("Patient manifest:", manifest_path)
    print("CT native axes / shape:", restored.array_axes, restored.values.shape)
    print("Body CT view axes / shape: kji", body.imaging.volume.shape)
    print("Full CT value equality:", volume_exact)
    print("Maximum CT intensity difference:", intensity_error)
    print("Bundle anatomy metersPerUnit:", info["meters_per_unit"])
    if args.no_show:
        plt.close(figure)
    else:
        print("Close the CT / mesh comparison window to finish.")
        plt.show()


if __name__ == "__main__":
    main()
