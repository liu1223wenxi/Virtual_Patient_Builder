"""VTK mesh processing and measurements; no patient files are read on import."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import trimesh
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy


def to_polydata(mesh):
    polydata = vtk.vtkPolyData()
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.asarray(mesh.vertices), deep=True))
    cells = vtk.vtkCellArray()
    packed = np.column_stack((np.full(len(mesh.faces), 3), mesh.faces))
    cells.SetCells(len(mesh.faces), numpy_to_vtkIdTypeArray(
        np.ascontiguousarray(packed.ravel(), dtype=np.int64), deep=True))
    polydata.SetPoints(points)
    polydata.SetPolys(cells)
    return polydata


def to_mesh(polydata):
    if polydata.GetNumberOfPoints() == 0 or polydata.GetNumberOfPolys() == 0:
        raise ValueError("Expected a nonempty triangle surface.")
    offsets = vtk_to_numpy(polydata.GetPolys().GetOffsetsArray())
    if not np.all(np.diff(offsets) == 3):
        raise ValueError("Expected triangular polygons only.")
    faces = vtk_to_numpy(polydata.GetPolys().GetConnectivityArray()).reshape(-1, 3).copy()
    vertices = vtk_to_numpy(polydata.GetPoints().GetData()).astype(np.float64, copy=True)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    # Remove unused array entries only; do not weld vertices or repair topology.
    mesh.remove_unreferenced_vertices()
    return mesh


def read_baseline(path):
    if not path.is_file():
        raise FileNotFoundError(f"Run step 05 first; missing baseline: {path}")
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    polydata = reader.GetOutput()
    fields = {}
    for key in ["CoordinateFrame", "LengthUnit", "UnitInterpretation"]:
        array = polydata.GetFieldData().GetAbstractArray(key)
        if array is None or array.GetNumberOfValues() == 0:
            raise ValueError(f"Missing mesh metadata: {key}. Regenerate the step 05 VTP.")
        fields[key] = array.GetValue(0)
    if fields["CoordinateFrame"] != "RAS" or fields["LengthUnit"] != "mm":
        raise ValueError("Expected the step 05 mesh in the patient RAS frame, in mm.")
    return to_mesh(polydata), fields["UnitInterpretation"]


def smooth_mesh(mesh, iterations, pass_band):
    smoother = vtk.vtkWindowedSincPolyDataFilter()
    smoother.SetInputData(to_polydata(mesh))
    smoother.SetNumberOfIterations(iterations)
    smoother.SetPassBand(pass_band)
    smoother.BoundarySmoothingOff()
    smoother.FeatureEdgeSmoothingOff()
    smoother.NonManifoldSmoothingOff()
    smoother.NormalizeCoordinatesOn()
    smoother.Update()
    return to_mesh(smoother.GetOutput())


def simplify_mesh(mesh, reduction):
    decimator = vtk.vtkDecimatePro()
    decimator.SetInputData(to_polydata(mesh))
    decimator.SetTargetReduction(reduction)
    decimator.PreserveTopologyOn()
    decimator.SplittingOff()
    decimator.BoundaryVertexDeletionOff()
    decimator.Update()
    return to_mesh(decimator.GetOutput())


def vertex_distances(processed, baseline):
    """Return both directed vertex-to-triangle-surface distance samples, in mm."""
    distance = vtk.vtkDistancePolyDataFilter()
    distance.SetInputData(0, to_polydata(processed))
    distance.SetInputData(1, to_polydata(baseline))
    distance.SignedDistanceOff()
    distance.ComputeSecondDistanceOn()
    distance.ComputeCellCenterDistanceOff()
    distance.Update()
    forward = distance.GetOutput().GetPointData().GetArray("Distance")
    reverse = distance.GetSecondDistanceOutput().GetPointData().GetArray("Distance")
    if forward is None or reverse is None:
        raise RuntimeError("VTK did not produce both vertex-distance arrays.")
    forward = np.abs(vtk_to_numpy(forward).copy())
    reverse = np.abs(vtk_to_numpy(reverse).copy())
    if not np.isfinite(forward).all() or not np.isfinite(reverse).all():
        raise ValueError("Non-finite surface distances were generated.")
    return forward, reverse


def shell_statistics(mesh):
    adjacency = mesh.face_adjacency
    graph = coo_matrix((np.ones(len(adjacency)), (adjacency[:, 0], adjacency[:, 1])),
                       shape=(len(mesh.faces), len(mesh.faces))).tocsr()
    count, labels = connected_components(graph, directed=False)
    results = []
    for component in range(count):
        faces = mesh.faces[labels == component]
        part = trimesh.Trimesh(vertices=mesh.vertices, faces=faces, process=False)
        part.remove_unreferenced_vertices()
        volume = float(part.volume) / 1000 if part.is_watertight else None
        results.append({"faces": len(faces), "signed_volume_ml": volume,
                        "watertight": bool(part.is_watertight), "euler": int(part.euler_number)})
    results.sort(key=lambda row: row["faces"], reverse=True)
    return results


def distance_summary(values):
    return [len(values), float(np.mean(values)), float(np.sqrt(np.mean(values ** 2))),
            float(np.percentile(values, 95)), float(np.max(values))]
