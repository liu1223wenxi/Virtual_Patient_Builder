"""Native VTK four-view patient explorer, with SVG learning snapshots."""

import json
import time

from matplotlib.colors import to_rgb
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import trimesh
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from learning_outputs import grayscale_limits, intensity_sample, save_svg, save_table, write_csv
from mesh_processing import to_polydata


# Each panel is a native voxel plane, not a radiological left/right convention.
PLANES = [("Axial", 2, 0, 1, (0, .5, .5, 1)),
          ("Coronal", 1, 0, 2, (0, 0, .5, .5)),
          ("Sagittal", 0, 1, 2, (.5, 0, 1, .5))]
GUIDE_COLORS = [(0.90, .35, .30), (.30, .65, .35), (.30, .55, .90)]


class PatientViewer:
    def __init__(self, bundle, directory, *, offscreen=False):
        self.bundle, self.directory = bundle, directory
        self.started = time.perf_counter()
        self.events, self.widgets, self.panels = [], [], []
        self.snapshots = 0
        self.visible = {name: record["enabled"] for name, record in bundle.records.items()}
        self.opacity = .35
        center_mesh = bundle.records.get("liver", next(iter(bundle.records.values())))["display_mesh"]
        center = nib.affines.apply_affine(bundle.inverse_affine, center_mesh.center_mass)
        self.initial_cursor = np.clip(np.rint(center).astype(int), 0, np.array(bundle.volume.shape) - 1)
        self.cursor = self.initial_cursor.copy()
        low, high = grayscale_limits(intensity_sample(bundle.volume))
        self.initial_window_level = (float(high - low), float((high + low) / 2))
        self.width, self.level = self.initial_window_level
        self.window = vtk.vtkRenderWindow()
        self.window.SetWindowName("Virtual Patient Builder - Bundle Explorer")
        self.window.SetSize(1500, 1000)
        self.window.SetMultiSamples(0)
        self.window.SetAlphaBitPlanes(1)
        self.window.SetNumberOfLayers(2)
        self.window.SetOffScreenRendering(int(offscreen))
        self.interactor = vtk.vtkRenderWindowInteractor()
        self.interactor.SetRenderWindow(self.window)
        self.style = vtk.vtkInteractorStyleTrackballCamera()
        self.interactor.SetInteractorStyle(self.style)
        self.scene = self.renderer((.5, .63, 1, 1), (1, 1, 1))
        self.scene.SetUseDepthPeeling(True)
        self.scene.SetMaximumNumberOfPeels(80)
        self.scene.SetOcclusionRatio(.1)
        self.controls = self.renderer((.5, .5, 1, .63), (.93, .96, .98))
        # Slider2D draws its internal actors in viewport coordinates. A full-window
        # overlay keeps their display coordinates consistent across all panels.
        self.overlay = self.renderer((0, 0, 1, 1), (1, 1, 1))
        self.overlay.SetLayer(1)
        self.overlay.SetPreserveColorBuffer(True)
        self.overlay.InteractiveOff()
        self.text(self.scene, "3D anatomy | patient RAS (mm)\nLeft: rotate | middle: pan | wheel: zoom", .025, .97, 15)
        self.hud = self.text(self.controls, "", .02, .95, 13)
        self.help_text = self.text(self.controls, "F1-F5 organs | F6 all | F7 liver opacity\nF8 reset | F9 save SVG + state | Q quit", .02, .39, 12)
        self.actors, self.index_polydata = {}, {}
        bounds = []
        for name, record in bundle.records.items():
            mesh = record["display_mesh"]
            normals = vtk.vtkPolyDataNormals()
            normals.SetInputData(to_polydata(mesh))
            normals.SplittingOff()
            normals.ConsistencyOff()
            normals.AutoOrientNormalsOff()
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputConnection(normals.GetOutputPort())
            mapper.ScalarVisibilityOff()
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            actor.GetProperty().SetColor(*to_rgb(record["color"]))
            actor.GetProperty().SetInterpolationToPhong()
            self.scene.AddActor(actor)
            self.actors[name] = actor
            index_mesh = trimesh.Trimesh(vertices=nib.affines.apply_affine(bundle.inverse_affine, mesh.vertices),
                                         faces=mesh.faces, process=False)
            self.index_polydata[name] = to_polydata(index_mesh)
            bounds.append(index_mesh.bounds)
        self.index_bounds = np.array([np.min(np.array(bounds)[:, 0], axis=0),
                                      np.max(np.array(bounds)[:, 1], axis=0)])
        self.marker = vtk.vtkSphereSource()
        self.marker.SetRadius(2.5)
        marker_mapper = vtk.vtkPolyDataMapper()
        marker_mapper.SetInputConnection(self.marker.GetOutputPort())
        marker_actor = vtk.vtkActor()
        marker_actor.SetMapper(marker_mapper)
        marker_actor.GetProperty().SetColor(.0, .65, .75)
        self.scene.AddActor(marker_actor)
        self.guides = []
        for label, fixed, horizontal, vertical, viewport in PLANES:
            self.panels.append(self.make_panel(label, fixed, horizontal, vertical, viewport))
            points = vtk.vtkPoints()
            points.SetNumberOfPoints(4)
            lines = vtk.vtkCellArray()
            lines.InsertNextCell(5)
            for number in (0, 1, 2, 3, 0):
                lines.InsertCellPoint(number)
            outline = vtk.vtkPolyData()
            outline.SetPoints(points)
            outline.SetLines(lines)
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputData(outline)
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            actor.GetProperty().SetColor(*GUIDE_COLORS[fixed])
            actor.GetProperty().SetLineWidth(1.5)
            self.scene.AddActor(actor)
            self.guides.append((points, outline, actor))
        self.slice_sliders = []
        for panel in self.panels:
            viewport = panel["renderer"].GetViewport()
            fixed = panel["fixed"]
            widget = self.slider(panel["renderer"], "ijk"[fixed] + " slice", 0,
                                 bundle.volume.shape[fixed] - 1, self.cursor[fixed],
                                 (viewport[0] + .08, viewport[1] + .035),
                                 (viewport[2] - .04, viewport[1] + .035),
                                 lambda value, axis=fixed: self.change_slice(axis, value))
            self.slice_sliders.append(widget)
        self.width_slider = self.slider(self.controls, "Window", 1, max(4000, self.width * 2), self.width,
                                        (.75, .60), (.97, .60), self.change_width)
        self.level_slider = self.slider(self.controls, "Level", min(-1200, low), max(2000, high), self.level,
                                        (.75, .56), (.97, .56), self.change_level)
        self.opacity_slider = self.slider(self.controls, "Liver opacity", .05, 1, self.opacity,
                                          (.75, .52), (.97, .52), self.change_opacity)
        self.interactor.AddObserver("KeyPressEvent", self.key_press, 1.0)
        # Suppress VTK's built-in W/S shortcuts, which can accidentally hide CT faces.
        self.style.AddObserver("CharEvent", lambda caller, event: None)
        self.style.AddObserver("LeftButtonPressEvent", self.left_press)
        self.style.AddObserver("LeftButtonReleaseEvent", lambda caller, event: self.style.OnLeftButtonUp())
        self.style.AddObserver("MouseWheelForwardEvent", lambda caller, event: self.wheel(1))
        self.style.AddObserver("MouseWheelBackwardEvent", lambda caller, event: self.wheel(-1))
        self.interactor.AddObserver("ConfigureEvent", lambda caller, event: self.fit_slices())
        self.update_cursor()
        self.apply_visibility()
        self.reset_cameras()
        self.record("opened")

    def renderer(self, viewport, background):
        renderer = vtk.vtkRenderer()
        renderer.SetViewport(*viewport)
        renderer.SetBackground(*background)
        self.window.AddRenderer(renderer)
        return renderer

    @staticmethod
    def text(renderer, value, x, y, size):
        actor = vtk.vtkTextActor()
        actor.SetInput(value)
        actor.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        actor.GetPositionCoordinate().SetValue(x, y)
        prop = actor.GetTextProperty()
        prop.SetFontSize(size)
        prop.SetColor(.12, .22, .28)
        prop.SetVerticalJustificationToTop()
        renderer.AddViewProp(actor)
        return actor

    def slider(self, renderer, title, low, high, value, first, second, callback):
        representation = vtk.vtkSliderRepresentation2D()
        representation.SetMinimumValue(float(low))
        representation.SetMaximumValue(float(high))
        representation.SetValue(float(value))
        representation.SetTitleText(title)
        representation.SetTitleHeight(.011)
        representation.SetLabelHeight(.010)
        representation.SetSliderLength(.009)
        representation.SetSliderWidth(.010)
        representation.SetTubeWidth(.002)
        representation.SetEndCapLength(.003)
        representation.SetEndCapWidth(.008)
        representation.GetTitleProperty().SetColor(.12, .22, .28)
        representation.GetLabelProperty().SetColor(.12, .22, .28)
        representation.GetSliderProperty().SetColor(.16, .40, .55)
        representation.GetTubeProperty().SetColor(.65, .72, .78)
        representation.GetPoint1Coordinate().SetCoordinateSystemToNormalizedDisplay()
        representation.GetPoint1Coordinate().SetValue(*first)
        representation.GetPoint2Coordinate().SetCoordinateSystemToNormalizedDisplay()
        representation.GetPoint2Coordinate().SetValue(*second)
        widget = vtk.vtkSliderWidget()
        widget.SetInteractor(self.interactor)
        widget.SetDefaultRenderer(self.overlay)
        widget.SetCurrentRenderer(self.overlay)
        widget.SetRepresentation(representation)
        widget.SetAnimationModeToJump()
        widget.AddObserver("InteractionEvent", lambda caller, event: callback(caller.GetRepresentation().GetValue()))
        self.widgets.append(widget)
        return widget

    def make_panel(self, label, fixed, horizontal, vertical, viewport):
        renderer = self.renderer(viewport, (.98, .98, .98))
        image = vtk.vtkImageData()
        shape = self.bundle.volume.shape
        spacing = self.bundle.spacing
        image.SetDimensions(shape[horizontal], shape[vertical], 1)
        image.SetSpacing(spacing[horizontal], spacing[vertical], 1)
        colors = vtk.vtkImageMapToWindowLevelColors()
        colors.SetInputData(image)
        colors.SetOutputFormatToRGB()
        actor = vtk.vtkImageActor()
        actor.GetMapper().SetInputConnection(colors.GetOutputPort())
        actor.InterpolateOff()
        renderer.AddActor(actor)
        camera = renderer.GetActiveCamera()
        camera.ParallelProjectionOn()
        title = self.text(renderer, "", .025, .97, 16)
        directions = self.bundle.directions
        self.text(renderer, f"Native axes: {'ijk'[horizontal]} -> {directions[horizontal]}, "
                  f"{'ijk'[vertical]} -> {directions[vertical]}\nWheel: slices | left drag: pan | slider: fixed index",
                  .025, .89, 12)
        plane = vtk.vtkPlane()
        normal = np.eye(3)[fixed]
        plane.SetNormal(*normal)
        transform = vtk.vtkTransform()
        contours = {}
        for name, polydata in self.index_polydata.items():
            cutter = vtk.vtkCutter()
            cutter.SetInputData(polydata)
            cutter.SetCutFunction(plane)
            projected = vtk.vtkTransformPolyDataFilter()
            projected.SetInputConnection(cutter.GetOutputPort())
            projected.SetTransform(transform)
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputConnection(projected.GetOutputPort())
            mapper.ScalarVisibilityOff()
            contour_actor = vtk.vtkActor()
            contour_actor.SetMapper(mapper)
            contour_actor.GetProperty().SetColor(*to_rgb(self.bundle.records[name]["color"]))
            contour_actor.GetProperty().SetLineWidth(2)
            contour_actor.GetProperty().LightingOff()
            renderer.AddActor(contour_actor)
            contours[name] = contour_actor
        crosshairs = []
        for unused in range(2):
            line = vtk.vtkLineSource()
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputConnection(line.GetOutputPort())
            crosshair_actor = vtk.vtkActor()
            crosshair_actor.SetMapper(mapper)
            crosshair_actor.GetProperty().SetColor(.0, .8, .85)
            crosshair_actor.GetProperty().LightingOff()
            renderer.AddActor(crosshair_actor)
            crosshairs.append(line)
        return dict(label=label, fixed=fixed, horizontal=horizontal, vertical=vertical,
                    renderer=renderer, image=image, colors=colors, title=title, plane=plane,
                    transform=transform, contours=contours, crosshairs=crosshairs, last_index=None)

    def update_cursor(self):
        spacing, shape = self.bundle.spacing, self.bundle.volume.shape
        for number, panel in enumerate(self.panels):
            fixed, h, v = panel["fixed"], panel["horizontal"], panel["vertical"]
            index = int(self.cursor[fixed])
            if panel["last_index"] != index:
                remaining = [axis for axis in range(3) if axis != fixed]
                pixels = np.take(self.bundle.volume, index, axis=fixed)
                pixels = pixels.transpose(remaining.index(v), remaining.index(h))
                panel["image"].GetPointData().SetScalars(numpy_to_vtk(
                    np.ascontiguousarray(pixels, dtype=np.float32).ravel(), deep=True))
                panel["image"].Modified()
                origin = np.zeros(3)
                origin[fixed] = index
                panel["plane"].SetOrigin(*origin)
                # IJK -> panel physical coordinates; keep a tiny positive depth for contours.
                matrix = np.zeros((4, 4))
                matrix[0, h], matrix[1, v], matrix[2, fixed] = spacing[h], spacing[v], 1
                matrix[2, 3], matrix[3, 3] = .02 - index, 1
                vtk_matrix = vtk.vtkMatrix4x4()
                for row in range(4):
                    for column in range(4):
                        vtk_matrix.SetElement(row, column, matrix[row, column])
                panel["transform"].SetMatrix(vtk_matrix)
                panel["last_index"] = index
            panel["title"].SetInput(f"{panel['label']} | {'ijk'[fixed]} = {index} / {shape[fixed] - 1}")
            panel["colors"].SetWindow(self.width)
            panel["colors"].SetLevel(self.level)
            u, w = self.cursor[h] * spacing[h], self.cursor[v] * spacing[v]
            panel["crosshairs"][0].SetPoint1(u, 0, .05)
            panel["crosshairs"][0].SetPoint2(u, (shape[v] - 1) * spacing[v], .05)
            panel["crosshairs"][1].SetPoint1(0, w, .05)
            panel["crosshairs"][1].SetPoint2((shape[h] - 1) * spacing[h], w, .05)
            points, outline, guide = self.guides[number]
            for corner, (a, b) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
                ijk = np.zeros(3)
                ijk[fixed] = index
                ijk[h], ijk[v] = self.index_bounds[a, h], self.index_bounds[b, v]
                points.SetPoint(corner, nib.affines.apply_affine(self.bundle.affine_mm, ijk))
            points.Modified()
            outline.Modified()
            guide.SetVisibility(bool(self.index_bounds[0, fixed] <= index <= self.index_bounds[1, fixed]))
        world = nib.affines.apply_affine(self.bundle.affine_mm, self.cursor)
        self.marker.SetCenter(*world)
        intensity = float(self.bundle.volume[tuple(self.cursor)])
        self.hud.SetInput(f"IJK: {tuple(int(i) for i in self.cursor)}\n"
                          f"RAS mm: {world[0]:.1f}, {world[1]:.1f}, {world[2]:.1f}\n"
                          f"CT value: {intensity:.1f} (reader declares HU)")
        for panel, widget in zip(self.panels, self.slice_sliders):
            widget.GetRepresentation().SetValue(float(self.cursor[panel["fixed"]]))

    def fit_slices(self):
        window_width, window_height = self.window.GetSize()
        for panel in self.panels:
            h, v = panel["horizontal"], panel["vertical"]
            physical = (np.array(self.bundle.volume.shape) - 1) * self.bundle.spacing
            cx, cy = physical[h] / 2, physical[v] / 2
            viewport = panel["renderer"].GetViewport()
            aspect = max(1, window_width * (viewport[2] - viewport[0])) / max(1, window_height * (viewport[3] - viewport[1]))
            camera = panel["renderer"].GetActiveCamera()
            camera.SetFocalPoint(cx, cy, 0)
            camera.SetPosition(cx, cy, 1500)
            camera.SetViewUp(0, 1, 0)
            # Reserve space for the title and slider, with equal physical scale on both axes.
            camera.SetParallelScale(max(physical[v] / .66, physical[h] / (aspect * .90)) / 2)
            panel["renderer"].ResetCameraClippingRange()

    def reset_cameras(self):
        self.fit_slices()
        meshes = [record["display_mesh"] for record in self.bundle.records.values()]
        bounds = np.array([np.min([mesh.bounds[0] for mesh in meshes], axis=0),
                           np.max([mesh.bounds[1] for mesh in meshes], axis=0)])
        center = bounds.mean(axis=0)
        radius = np.linalg.norm(bounds[1] - bounds[0]) / 2
        camera = self.scene.GetActiveCamera()
        camera.SetFocalPoint(*center)
        camera.SetPosition(*(center + np.array([1.5, -2, 1.2]) * radius * 3))
        camera.SetViewUp(0, 0, 1)
        camera.ParallelProjectionOn()
        viewport = self.scene.GetViewport()
        size = self.window.GetSize()
        aspect = size[0] * (viewport[2] - viewport[0]) / (size[1] * (viewport[3] - viewport[1]))
        camera.SetParallelScale(radius * 1.12 / min(1, aspect))
        self.scene.ResetCameraClippingRange()

    def apply_visibility(self):
        for name, actor in self.actors.items():
            actor.SetVisibility(self.visible[name])
            actor.GetProperty().SetOpacity(self.opacity if name == "liver" else 1)
            for panel in self.panels:
                panel["contours"][name].SetVisibility(self.visible[name])

    def change_slice(self, axis, value):
        index = int(np.clip(np.floor(value + .5), 0, self.bundle.volume.shape[axis] - 1))
        if self.cursor[axis] == index:
            return
        self.cursor[axis] = index
        self.update_cursor()
        self.record("slice_" + "ijk"[axis])
        self.window.Render()

    def change_width(self, value):
        self.width = max(1., value)
        self.update_display("window")

    def change_level(self, value):
        self.level = value
        self.update_display("level")

    def change_opacity(self, value):
        self.opacity = float(value)
        self.apply_visibility()
        self.record("liver_opacity")
        self.window.Render()

    def update_display(self, event):
        for panel in self.panels:
            panel["colors"].SetWindow(self.width)
            panel["colors"].SetLevel(self.level)
        self.record(event)
        self.window.Render()

    def hovered_panel(self):
        x, y = self.interactor.GetEventPosition()
        renderer = self.interactor.FindPokedRenderer(x, y)
        return next((panel for panel in self.panels if panel["renderer"] == renderer), None)

    def left_press(self, caller, event):
        shift = self.interactor.GetShiftKey()
        if self.hovered_panel() is not None:
            self.interactor.SetShiftKey(1)
        self.style.OnLeftButtonDown()
        self.interactor.SetShiftKey(shift)

    def wheel(self, direction):
        panel = self.hovered_panel()
        if panel is not None:
            axis = panel["fixed"]
            self.change_slice(axis, self.cursor[axis] + direction)
        elif direction > 0:
            self.style.OnMouseWheelForward()
        else:
            self.style.OnMouseWheelBackward()

    def key_press(self, caller, event):
        key = self.interactor.GetKeySym()
        names = list(self.actors)
        if key in [f"F{i + 1}" for i in range(len(names))]:
            name = names[int(key[1:]) - 1]
            self.visible[name] = not self.visible[name]
            self.apply_visibility()
            self.record("toggle_" + name)
        elif key == "F6":
            self.visible = dict.fromkeys(names, True)
            self.apply_visibility()
            self.record("show_all")
        elif key == "F7":
            self.opacity = 1. if self.opacity < .99 else .35
            self.opacity_slider.GetRepresentation().SetValue(self.opacity)
            self.apply_visibility()
            self.record("liver_opacity")
        elif key == "F8":
            self.cursor = self.initial_cursor.copy()
            self.width, self.level = self.initial_window_level
            self.opacity = .35
            self.visible = {name: record["enabled"] for name, record in self.bundle.records.items()}
            for widget, value in ((self.width_slider, self.width), (self.level_slider, self.level),
                                  (self.opacity_slider, self.opacity)):
                widget.GetRepresentation().SetValue(value)
            self.update_cursor()
            self.apply_visibility()
            self.reset_cameras()
            self.record("reset")
        elif key == "F9":
            try:
                self.snapshot("manual")
            except Exception as error:
                print(f"Snapshot failed: {error}")
        elif key.lower() == "q":
            self.interactor.TerminateApp()
            return
        self.window.Render()

    def state(self):
        world = nib.affines.apply_affine(self.bundle.affine_mm, self.cursor)
        camera = self.scene.GetActiveCamera()
        return dict(patient_manifest=str(self.bundle.manifest_path),
                    patient_id=self.bundle.manifest["patient_id"], cursor_ijk=self.cursor.tolist(),
                    cursor_ras_mm=world.tolist(), intensity=float(self.bundle.volume[tuple(self.cursor)]),
                    window=float(self.width), level=float(self.level),
                    black_value=float(self.level - self.width / 2), white_value=float(self.level + self.width / 2),
                    organ_visibility=self.visible.copy(), liver_opacity=float(self.opacity),
                    unit_interpretation=self.bundle.unit_note,
                    camera_3d=dict(position=list(camera.GetPosition()), focal_point=list(camera.GetFocalPoint()),
                                   view_up=list(camera.GetViewUp()), parallel_scale=camera.GetParallelScale()))

    def record(self, event):
        self.events.append([f"{time.perf_counter() - self.started:.3f}", event, *self.cursor.tolist(),
                            f"{self.width:.3f}", f"{self.level:.3f}", f"{self.opacity:.3f}",
                            ", ".join(name for name, visible in self.visible.items() if visible)])

    def save_state(self, stem):
        state = self.state()
        (self.directory / f"{stem}.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
        rows = [[key, value] for key, value in state.items() if key not in {"camera_3d", "organ_visibility"}]
        rows.extend([["Visible: " + name, visible] for name, visible in state["organ_visibility"].items()])
        rows.extend([["3D camera: " + name, value] for name, value in state["camera_3d"].items()])
        save_table(self.directory, stem, "Viewer state: " + stem.replace("_", " "), ["Field", "Value"], rows,
                   "Display settings do not modify CT intensities, mesh geometry, or the source bundle.", widths=[.28, .72])

    def snapshot(self, reason):
        self.window.Render()
        capture = vtk.vtkWindowToImageFilter()
        capture.SetInput(self.window)
        capture.SetInputBufferTypeToRGB()
        capture.ReadFrontBufferOff()
        capture.ShouldRerenderOff()
        capture.Update()
        result = capture.GetOutput()
        width, height, unused = result.GetDimensions()
        pixels = vtk_to_numpy(result.GetPointData().GetScalars()).reshape(height, width, 3)[::-1].copy()
        if np.ptp(pixels) < 3:
            raise RuntimeError("The render is blank. No learning snapshot was saved.")
        self.snapshots += 1
        stem = f"snapshot_{self.snapshots:03d}_{reason}"
        figure = plt.figure(figsize=(15, 10), layout="constrained")
        axis = figure.add_subplot()
        axis.imshow(pixels)
        axis.set_axis_off()
        figure.suptitle("Patient Bundle explorer | " + self.bundle.manifest["patient_id"], color="#18384b")
        save_svg(figure, self.directory / f"{stem}.svg", "CT slices and anatomy from the saved Patient Bundle")
        plt.close(figure)
        self.save_state(stem + "_state")
        self.record("snapshot_" + reason)
        self.flush_events()
        print("Saved SVG snapshot and matching state:", self.directory / f"{stem}.svg")

    def flush_events(self):
        write_csv(self.directory / "interaction_events.csv",
                  ["Elapsed seconds", "Event", "i", "j", "k", "Window", "Level", "Liver opacity", "Visible organs"], self.events)

    def run(self, *, no_show=False):
        self.interactor.Initialize()
        for widget in self.widgets:
            widget.EnabledOn()
        self.window.Render()
        self.snapshot("initial")
        if not no_show:
            print("F1-F5:", ", ".join(self.actors))
            print("F6: all | F7: " + self.opacity_slider.GetRepresentation().GetTitleText()
                  + " | F8: reset | F9: save SVG/state | Q: quit")
            self.interactor.Start()

    def close(self):
        # Do not render after the native window has been closed.
        self.record("closed")
        self.flush_events()
        self.save_state("session_final_state")
        counts = {}
        for row in self.events:
            counts[row[1]] = counts.get(row[1], 0) + 1
        rows = [[event, count] for event, count in counts.items()]
        rows.append(["Saved SVG snapshots", self.snapshots])
        save_table(self.directory, "session_summary", "What changed during this learning session",
                   ["Event", "Count"], rows,
                   "See interaction_events.csv for the ordered controls. Each snapshot has its own matching state table.")
        self.window.Finalize()
