"""Render a triangle mesh with VTK, without writing standalone raster images."""

from matplotlib.colors import to_rgb
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

from learning_outputs import ORGAN_COLOR


class MeshViewer:
    """Keep the original geometry; interpolate lighting normals only for display."""

    def __init__(self, mesh, unit_note):
        self.polydata = vtk.vtkPolyData()
        points = vtk.vtkPoints()
        points.SetData(numpy_to_vtk(np.asarray(mesh.vertices), deep=True))
        self.polydata.SetPoints(points)
        cells = vtk.vtkCellArray()
        connectivity = np.column_stack((np.full(len(mesh.faces), 3), mesh.faces))
        cells.SetCells(len(mesh.faces), numpy_to_vtkIdTypeArray(
            np.ascontiguousarray(connectivity.ravel(), dtype=np.int64), deep=True))
        self.polydata.SetPolys(cells)
        for name, value in [("CoordinateFrame", "RAS"), ("LengthUnit", "mm"),
                            ("UnitInterpretation", unit_note)]:
            field = vtk.vtkStringArray()
            field.SetName(name)
            field.InsertNextValue(value)
            self.polydata.GetFieldData().AddArray(field)

        normals = vtk.vtkPolyDataNormals()
        normals.SetInputData(self.polydata)
        normals.SplittingOff()
        normals.ConsistencyOff()
        normals.AutoOrientNormalsOff()
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(normals.GetOutputPort())
        mapper.ScalarVisibilityOff()
        self.mapper = mapper
        self.actor = vtk.vtkActor()
        self.actor.SetMapper(mapper)
        self.actor.GetProperty().SetColor(*to_rgb(ORGAN_COLOR))
        self.actor.GetProperty().SetInterpolationToPhong()
        self.actor.GetProperty().SetAmbient(0.20)
        self.actor.GetProperty().SetDiffuse(0.75)
        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(1, 1, 1)
        self.renderer.AddActor(self.actor)
        self.window = vtk.vtkRenderWindow()
        self.window.AddRenderer(self.renderer)
        self.window.SetSize(900, 900)
        self.window.SetMultiSamples(0)
        self.window.SetOffScreenRendering(1)
        self.center = np.asarray(mesh.bounds).mean(axis=0)
        self.radius = max(float(np.linalg.norm(mesh.extents) / 2), 1e-3)
        self.unit_note = unit_note
        self.camera((1, 1, 0.7), (0, 0, 1))

    def camera(self, direction, view_up):
        direction = np.asarray(direction, dtype=float)
        direction /= np.linalg.norm(direction)
        camera = self.renderer.GetActiveCamera()
        camera.SetFocalPoint(*self.center)
        camera.SetPosition(*(self.center + direction * self.radius * 4))
        camera.SetViewUp(*view_up)
        camera.ParallelProjectionOn()
        camera.SetParallelScale(self.radius * 1.05)
        self.renderer.ResetCameraClippingRange()

    def snapshot(self, direction, view_up):
        self.camera(direction, view_up)
        self.window.Render()
        capture = vtk.vtkWindowToImageFilter()
        capture.SetInput(self.window)
        capture.SetInputBufferTypeToRGB()
        capture.ReadFrontBufferOff()
        capture.Update()
        image = capture.GetOutput()
        width, height, _ = image.GetDimensions()
        pixels = vtk_to_numpy(image.GetPointData().GetScalars())
        pixels = pixels.reshape(height, width, 3)[::-1].copy()
        if np.ptp(pixels) == 0:
            raise RuntimeError("VTK produced a blank view. Check the OpenGL display driver.")
        return pixels

    def export_vtp(self, destination):
        writer = vtk.vtkXMLPolyDataWriter()
        writer.SetFileName(str(destination))
        writer.SetInputData(self.polydata)
        if writer.Write() != 1:
            raise OSError(f"Could not export VTP mesh: {destination}")

    def color_by_distance(self, values, limits):
        """Display unsigned vertex-to-reference-surface distances in millimeters."""
        values = np.asarray(values, dtype=float)
        if values.shape != (self.polydata.GetNumberOfPoints(),):
            raise ValueError("Expected one distance value for each mesh vertex.")
        array = numpy_to_vtk(values, deep=True)
        array.SetName("DistanceToBaseline_mm")
        self.polydata.GetPointData().SetScalars(array)
        lookup = vtk.vtkLookupTable()
        lookup.SetNumberOfTableValues(256)
        lookup.SetRange(*limits)
        lookup.Build()
        from matplotlib import colormaps
        for index, rgba in enumerate(colormaps["viridis"](np.linspace(0, 1, 256))):
            lookup.SetTableValue(index, *rgba)
        self.mapper.SetLookupTable(lookup)
        self.mapper.SetScalarRange(*limits)
        self.mapper.SetScalarModeToUsePointData()
        self.mapper.ScalarVisibilityOn()
        # Disable lighting modulation so a colorbar accurately describes the colors.
        self.actor.GetProperty().LightingOff()

    def set_mesh(self, mesh):
        """Swap geometry without changing the common comparison camera or frame fields."""
        points = vtk.vtkPoints()
        points.SetData(numpy_to_vtk(np.asarray(mesh.vertices), deep=True))
        cells = vtk.vtkCellArray()
        connectivity = np.column_stack((np.full(len(mesh.faces), 3), mesh.faces))
        cells.SetCells(len(mesh.faces), numpy_to_vtkIdTypeArray(
            np.ascontiguousarray(connectivity.ravel(), dtype=np.int64), deep=True))
        self.polydata.SetPoints(points)
        self.polydata.SetPolys(cells)
        self.polydata.GetPointData().Initialize()
        self.polydata.Modified()
        self.mapper.ScalarVisibilityOff()
        self.actor.GetProperty().LightingOn()

    def show(self, variants=None, key_callback=None, title=None):
        self.window.SetOffScreenRendering(0)
        self.window.SetSize(1100, 850)
        self.window.SetWindowName(title or "Liver reconstruction | RAS coordinates in mm")
        self.camera((1, 1, 0.7), (0, 0, 1))
        interactor = vtk.vtkRenderWindowInteractor()
        interactor.SetRenderWindow(self.window)
        interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
        if key_callback is not None:
            interactor.AddObserver("KeyPressEvent", lambda caller, _event: key_callback(caller.GetKeySym()))
        if variants:
            def switch_variant(caller, _event):
                key = caller.GetKeySym()
                if key in [f"F{n + 1}" for n in range(len(variants))]:
                    label, mesh = variants[int(key[1:]) - 1]
                    self.set_mesh(mesh)
                    self.window.SetWindowName("Liver comparison | " + label)
                    self.window.Render()
            interactor.AddObserver("KeyPressEvent", switch_variant)
            print("Switch models without moving the camera:")
            for index, (label, _) in enumerate(variants, start=1):
                print(f"  F{index}: {label}")
        axes = vtk.vtkAxesActor()
        axes.SetXAxisLabelText("R (+X)")
        axes.SetYAxisLabelText("A (+Y)")
        axes.SetZAxisLabelText("S (+Z)")
        for caption in [axes.GetXAxisCaptionActor2D(), axes.GetYAxisCaptionActor2D(),
                        axes.GetZAxisCaptionActor2D()]:
            caption.GetCaptionTextProperty().SetColor(0, 0, 0)
        orientation = vtk.vtkOrientationMarkerWidget()
        orientation.SetOrientationMarker(axes)
        orientation.SetInteractor(interactor)
        orientation.SetViewport(0, 0, 0.22, 0.22)
        interactor.Initialize()
        orientation.SetEnabled(1)
        orientation.InteractiveOff()
        print("3D controls: left drag = rotate; middle drag = pan; wheel = zoom.")
        print("Press w for wireframe, s for surface, and r to reset the camera.")
        print(self.unit_note)
        self.window.Render()
        interactor.Start()

    def close(self):
        self.window.Finalize()
