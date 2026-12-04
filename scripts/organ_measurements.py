"""Whole-mesh measurements and selection tools for the Patient Bundle viewer."""

import numpy as np
import nibabel as nib
import vtk

from learning_outputs import save_table
from patient_viewer import PatientViewer


def geometry_metrics(mesh):
    """Measure the stored RAS-mm triangle surface, including internal shells."""
    if not mesh.is_volume:
        raise ValueError("Whole-organ volume requires a consistently oriented, closed positive-volume mesh.")
    return {
        "volume_ml": float(mesh.volume) / 1000,
        "area_cm2": float(mesh.area) / 100,
        "extent_ras_mm": np.asarray(mesh.extents).tolist(),
        "bounds_ras_mm": np.asarray(mesh.bounds).tolist(),
        "centroid_ras_mm": np.asarray(mesh.center_mass).tolist(),
        "vertices": len(mesh.vertices), "triangles": len(mesh.faces),
    }


def save_measurement_outputs(bundle, metrics, directory):
    rows, cursor_rows = [], []
    for name, item in metrics.items():
        rows.append([name, f"{item['volume_ml']:.6f}", f"{item['area_cm2']:.6f}",
                     *[f"{value:.3f}" for value in item["extent_ras_mm"]], item["triangles"]])
        continuous = nib.affines.apply_affine(bundle.inverse_affine, item["centroid_ras_mm"])
        nearest = np.rint(continuous).astype(int)
        clamped = np.clip(nearest, 0, np.array(bundle.volume.shape) - 1)
        cursor_rows.append([name, ", ".join(f"{value:.3f}" for value in item["centroid_ras_mm"]),
                            ", ".join(f"{value:.3f}" for value in continuous), str(tuple(int(x) for x in clamped)),
                            bool(np.any(nearest != clamped))])
    save_table(directory, "whole_organ_measurements", "Measurements from the exact meshes stored in the Bundle",
               ["Organ", "Mesh volume (mL)", "Surface area (cm2)", "R extent (mm)", "A extent (mm)", "S extent (mm)", "Triangles"],
               rows, "All measurements use the complete saved mesh, regardless of visibility, opacity, camera or selected CT slice. "
               + bundle.unit_note, widths=[.17, .16, .16, .12, .12, .12, .15])
    save_table(directory, "centroid_to_ct_cursor", "Locate each organ's volume centroid on the native CT grid",
               ["Organ", "Centroid RAS (mm)", "Continuous IJK", "Nearest displayed IJK", "Clamped to CT bounds"], cursor_rows,
               "The volume centroid may fall outside a nonconvex organ. C moves the cursor to its nearest in-bounds voxel center; "
               "it does not find an interior point or move the anatomy.", widths=[.16, .28, .24, .22, .10])
    save_table(directory, "measurement_definitions", "How to interpret the new numbers",
               ["Quantity", "Computation", "Meaning and limits"], [
                   ["Mesh volume (mL)", "Signed enclosed volume in mm3 / 1000",
                    "Uses consistent triangle winding. Inward-oriented cavity shells subtract volume. It is not a fresh mask voxel count."],
                   ["Surface area (cm2)", "Sum of triangle areas in mm2 / 100",
                    "Includes all stored surfaces, including internal cavity walls. Resolution and smoothing affect this value."],
                   ["R / A / S extents (mm)", "Maximum coordinate minus minimum coordinate on each patient RAS axis",
                    "Axis-aligned bounding-box extents, not anatomical length, diameter, or an oriented minimum box."],
                   ["Volume centroid", "Volume-weighted center of the closed mesh",
                    "Different from the average vertex position and bounding-box center. A nonconvex shape can have an exterior centroid."],
                   ["Selection outline", "RAS-aligned box around the selected whole mesh",
                    "A visual extent guide. It does not clip, smooth, recolor, or modify the stored geometry."],
                   ["USD -> RAS mm", "Full USD world transform, then meters_per_unit x 1000",
                    "Measurements use physical coordinates already checked by the Bundle reader. Original unknown header units remain an explicit mm assumption."],
               ], "These are geometric measurements of this representation. Closed topology and numerical checks do not establish clinical accuracy.",
               widths=[.20, .32, .48])
    save_table(directory, "selection_controls", "Explore one organ at a time",
               ["Control", "Action", "Try this"], [
                   ["Tab", "Select the next named organ, including hidden organs", "Read the selected organ's volume and surface area in the control panel."],
                   ["Shift + left click in 3D", "Select the nearest visible organ surface along the viewing ray", "A transparent liver can still be picked first. Hide it with F1, or use Tab to select deeper organs."],
                   ["C", "Move the linked CT cursor to the selected organ's nearest centroid voxel", "Inspect the organ contours in three planes; the camera stays where it was."],
                   ["F1-F5 / F6", "Toggle organ visibility / show all", "Select an organ, hide it, and verify that its whole-mesh measurements stay unchanged."],
                   ["F9", "Save a four-view SVG and matching state tables", "The selected organ and its full measurements are now included in every state JSON/SVG/CSV."],
                   ["F8", "Reset views and select the first organ", "Return to the starting selection and display settings."],
               ], "All step 10 controls remain available. Changing slices, transparency or selection does not recalculate a cropped volume.",
               widths=[.23, .31, .46])


class MeasurementViewer(PatientViewer):
    def __init__(self, bundle, directory, metrics, *, offscreen=False):
        self.metrics = metrics
        self.selected_name = next(iter(bundle.records))
        self.selection_label = None
        super().__init__(bundle, directory, offscreen=offscreen)
        self.scene.SetViewport(.5, .70, 1, 1)
        self.controls.SetViewport(.5, .5, 1, .70)
        self.help_text.GetPositionCoordinate().SetValue(.02, .23)
        self.help_text.SetInput("Tab: select | Shift+click: pick | C: center CT\n"
                                "F1-F5 hide | F6 all | F7 opacity | F8 reset\nF9 save SVG + state | Q quit")
        self.selection_label = self.text(self.controls, "", .02, .60, 12)
        # Use the extra control-band height for legible, non-overlapping sliders.
        for widget, y in ((self.width_slider, .66), (self.level_slider, .61), (self.opacity_slider, .56)):
            widget.GetRepresentation().GetPoint1Coordinate().SetValue(.75, y)
            widget.GetRepresentation().GetPoint2Coordinate().SetValue(.97, y)
        self.outline = vtk.vtkOutlineSource()
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(self.outline.GetOutputPort())
        self.outline_actor = vtk.vtkActor()
        self.outline_actor.SetMapper(mapper)
        self.outline_actor.GetProperty().SetColor(.85, .57, .08)
        self.outline_actor.GetProperty().SetLineWidth(2)
        self.outline_actor.GetProperty().LightingOff()
        self.outline_actor.PickableOff()
        self.scene.AddActor(self.outline_actor)
        self.picker = vtk.vtkCellPicker()
        self.picker.SetTolerance(.0005)
        self.picker.PickFromListOn()
        self.update_selection()
        self.reset_cameras()
        self.record("select_" + self.selected_name)

    def update_selection(self):
        if self.selection_label is None:
            return
        item = self.metrics[self.selected_name]
        bounds = np.array(item["bounds_ras_mm"])
        self.outline.SetBounds(*bounds.T.ravel())
        self.outline_actor.SetVisibility(self.visible[self.selected_name])
        for panel in self.panels:
            for name, actor in panel["contours"].items():
                actor.GetProperty().SetLineWidth(3 if name == self.selected_name else 1.5)
        extent = " x ".join(f"{x:.1f}" for x in item["extent_ras_mm"])
        status = "visible" if self.visible[self.selected_name] else "hidden"
        self.selection_label.SetInput(f"Selected: {self.selected_name} ({status})\n"
                                     f"Volume: {item['volume_ml']:.2f} mL\n"
                                     f"Area: {item['area_cm2']:.2f} cm2\n"
                                     f"RAS box: {extent} mm")

    def apply_visibility(self):
        super().apply_visibility()
        self.update_selection()

    def select(self, name):
        self.selected_name = name
        self.update_selection()
        self.record("select_" + name)
        self.window.Render()

    def left_press(self, caller, event):
        x, y = self.interactor.GetEventPosition()
        if self.interactor.GetShiftKey() and self.interactor.FindPokedRenderer(x, y) == self.scene:
            self.picker.InitializePickList()
            for name, actor in self.actors.items():
                if self.visible[name]:
                    self.picker.AddPickList(actor)
            if self.picker.Pick(x, y, 0, self.scene):
                actor = self.picker.GetActor()
                for name, candidate in self.actors.items():
                    if actor == candidate:
                        self.select(name)
                        break
            return
        super().left_press(caller, event)

    def key_press(self, caller, event):
        key = self.interactor.GetKeySym()
        if key == "Tab":
            names = list(self.metrics)
            self.select(names[(names.index(self.selected_name) + 1) % len(names)])
            return
        if key.lower() == "c":
            center = self.metrics[self.selected_name]["centroid_ras_mm"]
            ijk = np.rint(nib.affines.apply_affine(self.bundle.inverse_affine, center)).astype(int)
            self.cursor = np.clip(ijk, 0, np.array(self.bundle.volume.shape) - 1)
            self.update_cursor()
            self.record("center_" + self.selected_name)
            self.window.Render()
            return
        if key == "F8":
            self.selected_name = next(iter(self.metrics))
        super().key_press(caller, event)

    def state(self):
        state = super().state()
        state["selected_organ"] = self.selected_name
        state["selected_whole_mesh_measurements"] = self.metrics[self.selected_name]
        return state
