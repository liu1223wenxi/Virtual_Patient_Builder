"""Bridge reviewed patient meshes to Patient Digital Twin and inspect exported USD."""

from matplotlib.colors import to_hex, to_rgb
import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdShade
import trimesh


ROUNDTRIP_TOLERANCE_MM = 0.001


def srgb_to_linear(values):
    values = np.asarray(values, dtype=float)
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(values):
    values = np.clip(np.asarray(values, dtype=float), 0, 1)
    return np.where(values <= 0.0031308, 12.92 * values, 1.055 * values ** (1 / 2.4) - 0.055)


def write_meter_obj(mesh_mm, destination, unit_note):
    """SimpleImporter expects numeric vertex positions in meters, not mm."""
    mesh_m = mesh_mm.copy()
    mesh_m.apply_scale(0.001)
    text = mesh_m.export(file_type="obj", include_normals=False,
                         include_texture=False, digits=12)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("# Patient RAS; vertices in meters. Converted from mm by x0.001. "
                            + unit_note + "\n" + text, encoding="utf-8")


def decorate_usd(path, metadata, role, unit_note, *,
                 exporter="patient_digital_twin.HumanBody.export_to_usd"):
    """Keep official geometry; add provenance and the existing scene's palette."""
    stage = Usd.Stage.Open(str(path))
    if not stage:
        raise RuntimeError(f"Cannot reopen the exported USD: {path}")
    stage.GetRootLayer().customLayerData = {
        "subject": "s0011", "coordinateFrame": "RAS", "representation": role,
        "sourceLengthUnit": "mm", "unitInterpretation": unit_note,
        "sourceHeaderUnit": "unknown", "extraMeshRepair": "disabled",
        "exporter": exporter,
        "dataSource": "https://zenodo.org/records/10047263",
        "dataLicense": "CC-BY-4.0",
        "sourceScene": "outputs/07_multi_organ_scene/assumed_mm/scene_manifest.json",
    }
    root = stage.GetDefaultPrim()
    root.SetCustomDataByKey("learning:subject", "s0011")
    root.SetCustomDataByKey("learning:coordinateFrame", "RAS")
    root.SetCustomDataByKey("learning:unitInterpretation", unit_note)
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        name = prim.GetCustomDataByKey("anatomy:name")
        entry = metadata[name]
        linear = srgb_to_linear(to_rgb(entry["color"]))
        color = Gf.Vec3f(*[float(value) for value in linear])
        UsdGeom.Mesh(prim).GetDisplayColorAttr().Set([color])
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if not material:
            raise RuntimeError(f"Missing material binding: {prim.GetPath()}")
        shader = UsdShade.Shader.Get(stage, material.GetPath().AppendChild("Surface"))
        if not shader or not shader.GetInput("diffuseColor"):
            raise RuntimeError(f"Missing UsdPreviewSurface diffuse color: {prim.GetPath()}")
        shader.GetInput("diffuseColor").Set(color)
        prim.SetCustomDataByKey("learning:representationRole", role)
        prim.SetCustomDataByKey("learning:sourcePaletteSRGB", entry["color"])
        prim.SetCustomDataByKey("learning:systems", entry["systems"])
        prim.SetCustomDataByKey("learning:sourceVTP", entry[role]["vtp"])
    if not stage.GetRootLayer().Save():
        raise RuntimeError(f"Cannot save USD provenance and palette: {path}")
    return stage


def inspect_usd(path, expected_mm, palette, *, expected_meters_per_unit=1.0):
    """Reopen a real exported file; compare world-space geometry and stage metadata."""
    stage = Usd.Stage.Open(str(path))
    if not stage:
        raise RuntimeError(f"Cannot open USD: {path}")
    meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage))
    up_axis = str(UsdGeom.GetStageUpAxis(stage))
    default_prim = str(stage.GetDefaultPrim().GetPath())
    authored_unit = bool(UsdGeom.StageHasAuthoredMetersPerUnit(stage))
    external_references = list(stage.GetRootLayer().GetExternalReferences())
    layer_data = stage.GetRootLayer().customLayerData
    stage_ok = (authored_unit and np.isclose(meters_per_unit, expected_meters_per_unit, rtol=0, atol=1e-12)
                and up_axis == "Z" and default_prim == "/HumanBody"
                and layer_data.get("coordinateFrame") == "RAS"
                and not external_references)
    transform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    meshes, checks, tree = {}, [], []
    for prim in stage.Traverse():
        tree.append([str(prim.GetPath()), prim.GetTypeName(),
                     prim.GetCustomDataByKey("anatomy:name") or "",
                     prim.GetCustomDataByKey("anatomy:kind") or ""])
        if not prim.IsA(UsdGeom.Mesh):
            continue
        name = prim.GetCustomDataByKey("anatomy:name")
        if name not in expected_mm or name in meshes:
            raise ValueError(f"Unexpected or duplicate anatomy in {path.name}: {name}")
        schema = UsdGeom.Mesh(prim)
        points = np.asarray(schema.GetPointsAttr().Get(), dtype=np.float64)
        counts = np.asarray(schema.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        indices = np.asarray(schema.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        if not np.all(counts == 3) or indices.size != 3 * len(counts):
            raise ValueError(f"Expected triangular faces in {path.name}: {name}")
        faces = indices.reshape(-1, 3)
        # Gf uses row vectors: translation occupies the final matrix row.
        transform = np.asarray(transform_cache.GetLocalToWorldTransform(prim), dtype=float)
        homogeneous = np.column_stack((points, np.ones(len(points)))) @ transform
        if not np.allclose(homogeneous[:, 3], 1):
            raise ValueError("Expected affine USD transforms without perspective.")
        world_mm = homogeneous[:, :3] * meters_per_unit * 1000
        source = expected_mm[name]
        shape_match = world_mm.shape == source.vertices.shape
        maximum_error = (float(np.linalg.norm(world_mm - source.vertices, axis=1).max())
                         if shape_match else float("inf"))
        faces_match = bool(np.array_equal(faces, source.faces))
        linear = np.asarray(schema.GetDisplayColorAttr().Get(), dtype=float)
        if linear.shape != (1, 3):
            raise ValueError(f"Expected one constant display color: {name}")
        expected_color = srgb_to_linear(to_rgb(palette[name]))
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        shader = (UsdShade.Shader.Get(stage, material.GetPath().AppendChild("Surface"))
                  if material else None)
        diffuse = shader.GetInput("diffuseColor").Get() if shader else None
        material_ok = bool(diffuse is not None and np.allclose(diffuse, expected_color, rtol=0, atol=1e-6)
                           and np.allclose(linear[0], expected_color, rtol=0, atol=1e-6))
        schema_ok = (schema.GetSubdivisionSchemeAttr().Get() == UsdGeom.Tokens.none
                     and schema.GetOrientationAttr().Get() == UsdGeom.Tokens.rightHanded
                     and schema.ComputeVisibility() == UsdGeom.Tokens.inherited)
        mesh_mm = trimesh.Trimesh(vertices=world_mm, faces=faces, process=False)
        passed = bool(stage_ok and faces_match and schema_ok and material_ok
                      and maximum_error <= ROUNDTRIP_TOLERANCE_MM and mesh_mm.is_volume)
        checks.append([path.suffix, name, len(points), len(faces), faces_match,
                       f"{maximum_error:.9f}", material_ok, passed])
        meshes[name] = {
            "name": name, "color": to_hex(linear_to_srgb(linear[0])),
            "display_mesh": mesh_mm, "prim_path": str(prim.GetPath()),
        }
    if set(meshes) != set(expected_mm):
        raise ValueError(f"USD anatomy names do not match the five source organs: {path.name}")
    info = {"file": path.name, "meters_per_unit": meters_per_unit, "up_axis": up_axis,
            "default_prim": default_prim, "mesh_count": len(meshes),
            "prim_count": len(tree), "size_mib": path.stat().st_size / 1024 ** 2,
            "all_checks_pass": bool(stage_ok and all(row[-1] for row in checks))}
    return info, checks, meshes, tree
