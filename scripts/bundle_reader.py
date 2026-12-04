"""Read the step 09 bundle without consulting source NIfTI or earlier meshes."""

from dataclasses import dataclass
from pathlib import Path
import json

from matplotlib.colors import to_hex
import nibabel as nib
import numpy as np
from patient_digital_twin.scan_volume import load_artifact
from pxr import Usd, UsdGeom
import trimesh
import yaml

from learning_outputs import PROJECT_ROOT
from patient_bundle_learning import artifact_path
from patient_usd import linear_to_srgb


@dataclass
class PatientBundle:
    manifest_path: Path
    manifest: dict
    scan: object
    volume: np.ndarray
    affine_mm: np.ndarray
    inverse_affine: np.ndarray
    spacing: np.ndarray
    directions: tuple
    records: dict
    checks: list
    unit_note: str


def default_manifest():
    parent = PROJECT_ROOT / "outputs" / "09_patient_bundle" / "assumed_mm"
    pointer = json.loads((parent / "latest_run.json").read_text(encoding="utf-8"))
    if not pointer.get("all_checks_pass"):
        raise ValueError("The latest step 09 run has not passed its checks.")
    return artifact_path(parent, pointer["patient_manifest"])


def read_bundle(path=None):
    """Accept only the native RAS, orthogonal-grid learning bundle schema."""
    path = Path(path).expanduser().resolve() if path else default_manifest()
    if path.is_dir():
        path /= "patient_twin.yaml"
    manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
    checks = []

    def require(name, observed, passed):
        checks.append([name, str(observed), bool(passed)])
        if not passed:
            raise ValueError(f"Bundle check failed: {name}: {observed}")

    require("Patient schema", manifest.get("schema_version"), manifest.get("schema_version") == 2)
    require("Patient frame", manifest.get("coordinate_frame"), manifest.get("coordinate_frame") == "RAS")
    artifacts = manifest["artifacts"]
    files = {key: artifact_path(path.parent, artifacts[key])
             for key in ("anatomy_usd", "hu_volume", "volume_metadata")}
    sidecar = yaml.safe_load(files["volume_metadata"].read_text(encoding="utf-8"))
    volume_file = artifact_path(files["volume_metadata"].parent, sidecar["output"]["file"])
    require("CT paths agree", volume_file.name, volume_file == files["hu_volume"])
    scan = load_artifact(files["volume_metadata"], verify_hash=True)
    require("CT artifact hash", "Verified by the official load_artifact reader", True)
    require("Scan frame", scan.frame, scan.frame == "RAS")
    require("Native spatial unit", manifest.get("spatial_unit"),
            manifest.get("spatial_unit") == sidecar["output"]["world_unit"])
    require("Meters per unit", scan.meters_per_unit,
            np.isclose(float(manifest["meters_per_unit"]), scan.meters_per_unit, rtol=0, atol=1e-12))
    require("Native IJK affine", "Patient manifest vs scan sidecar",
            np.allclose(manifest["transforms"]["voxel_to_scan"], scan.ijk_to_world, rtol=0, atol=1e-9))
    volume = scan.values.transpose([scan.array_axes.index(axis) for axis in "ijk"])
    require("3D finite CT", str(volume.shape), volume.ndim == 3 and bool(np.isfinite(volume).all()))
    affine_mm = np.array(scan.ijk_to_ras_m, dtype=float, copy=True)
    affine_mm[:3, :] *= 1000
    spacing = np.linalg.norm(affine_mm[:3, :3], axis=0)
    basis = affine_mm[:3, :3] / spacing
    require("Orthogonal voxel axes", "No resampling for the slice panels",
            np.allclose(basis.T @ basis, np.eye(3), rtol=0, atol=1e-6))

    stage = Usd.Stage.Open(str(files["anatomy_usd"]))
    require("USD opens", files["anatomy_usd"].name, bool(stage))
    require("USD has no external layer dependencies", str(stage.GetRootLayer().GetExternalReferences()),
            not stage.GetRootLayer().GetExternalReferences())
    meters = float(UsdGeom.GetStageMetersPerUnit(stage))
    require("USD physical units", meters, np.isclose(meters, scan.meters_per_unit, rtol=0, atol=1e-12))
    require("USD up axis", str(UsdGeom.GetStageUpAxis(stage)), UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z)
    metadata = stage.GetRootLayer().customLayerData
    require("USD patient frame", metadata.get("coordinateFrame"), metadata.get("coordinateFrame") == "RAS")
    expected = manifest["anatomy"]["structures"]
    require("Named organs (up to five)", ", ".join(expected), 1 <= len(expected) <= 5)
    cache = UsdGeom.XformCache()
    records = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        name = prim.GetCustomDataByKey("anatomy:name")
        require(f"Named mesh: {name}", str(prim.GetPath()),
                name in expected and name not in records and str(prim.GetPath()) == expected[name]["prim_path"])
        usd_mesh = UsdGeom.Mesh(prim)
        vertices = np.asarray(usd_mesh.GetPointsAttr().Get(), dtype=float)
        counts = np.asarray(usd_mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
        indices = np.asarray(usd_mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        require(f"Triangles: {name}", len(counts),
                len(counts) > 0 and bool(np.all(counts == 3)) and indices.size == 3 * counts.size)
        require(f"Mesh arrays: {name}", str(vertices.shape),
                vertices.ndim == 2 and vertices.shape[1] == 3 and bool(np.isfinite(vertices).all())
                and indices.min() >= 0 and indices.max() < len(vertices))
        require(f"Linear triangle surface: {name}", str(usd_mesh.GetSubdivisionSchemeAttr().Get()),
                usd_mesh.GetSubdivisionSchemeAttr().Get() == UsdGeom.Tokens.none
                and usd_mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.rightHanded)
        world = np.column_stack((vertices, np.ones(len(vertices)))) @ np.asarray(cache.GetLocalToWorldTransform(prim))
        mesh = trimesh.Trimesh(vertices=world[:, :3] * meters * 1000,
                               faces=indices.reshape(-1, 3), process=False)
        require(f"Closed volume: {name}", mesh.is_volume, mesh.is_volume)
        colors = usd_mesh.GetDisplayColorAttr().Get()
        require(f"Uniform palette: {name}", len(colors) if colors is not None else 0,
                colors is not None and len(colors) == 1)
        records[name] = {"name": name, "color": to_hex(linear_to_srgb(np.asarray(colors[0]))),
                         "display_mesh": mesh, "enabled": bool(expected[name].get("enabled", True))}
    require("All manifest organs loaded", ", ".join(records), set(records) == set(expected))
    records = {name: records[name] for name in expected}
    return PatientBundle(path, manifest, scan, volume, affine_mm, np.linalg.inv(affine_mm),
                         spacing, nib.aff2axcodes(affine_mm), records, checks,
                         metadata.get("unitInterpretation", "No additional unit note in the USD layer."))
