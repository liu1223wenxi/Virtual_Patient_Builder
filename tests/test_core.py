"""Core regression checks. No patient data, native window, or rendering is used."""

from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import matplotlib
matplotlib.use("Agg")
import numpy as np
import trimesh
import vtk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from application_config import DEFAULT_CONFIG, resolve_input, validate_config
from organ_appearance import AppearanceViewer, PALETTE, preset_document, validate_appearance
from organ_measurements import geometry_metrics
from patient_viewer import PatientViewer


class CoreChecks(unittest.TestCase):
    def test_solid_physical_measurements(self):
        mesh = trimesh.creation.box(extents=[20, 20, 20])
        mesh.apply_translation([3, -4, 7])
        values = geometry_metrics(mesh)
        self.assertAlmostEqual(values["volume_ml"], 8)
        self.assertAlmostEqual(values["area_cm2"], 24)
        np.testing.assert_allclose(values["extent_ras_mm"], [20, 20, 20])
        np.testing.assert_allclose(values["centroid_ras_mm"], [3, -4, 7])

    def test_cavity_sign_and_surface_area(self):
        outer = trimesh.creation.box(extents=[20, 20, 20])
        inner = trimesh.creation.box(extents=[10, 10, 10])
        inner.invert()
        values = geometry_metrics(trimesh.util.concatenate([outer, inner]))
        self.assertAlmostEqual(values["volume_ml"], 7)
        self.assertAlmostEqual(values["area_cm2"], 30)

    def test_open_surface_rejected(self):
        mesh = trimesh.creation.box()
        mesh.update_faces(np.arange(len(mesh.faces) - 1))
        with self.assertRaises(ValueError):
            geometry_metrics(mesh)

    def preset(self):
        return {"liver": dict(color=PALETTE[0], opacity=.35, visible=True),
                "heart": dict(color=PALETTE[1], opacity=1., visible=True)}

    def test_preset_roundtrip_and_copy_isolation(self):
        original = self.preset()
        restored = validate_appearance(json.loads(json.dumps(preset_document(original))), original)
        self.assertEqual(restored, original)
        restored["heart"]["opacity"] = 0
        self.assertEqual(original["heart"]["opacity"], 1)

    def test_invalid_presets_rejected(self):
        base = preset_document(self.preset())
        for field, value in [("opacity", -.1), ("opacity", 1.1), ("opacity", float("nan")),
                             ("opacity", float("inf")), ("opacity", True), ("visible", 1), ("color", "red")]:
            with self.subTest(field=field, value=value):
                bad = deepcopy(base)
                bad["organs"]["heart"][field] = value
                with self.assertRaises(ValueError):
                    validate_appearance(bad, self.preset())
        with self.assertRaises(ValueError):
            validate_appearance(base, ["liver"])

    def test_independent_actor_appearance(self):
        viewer = AppearanceViewer.__new__(AppearanceViewer)
        viewer.appearance = self.preset()
        viewer.visible = dict.fromkeys(viewer.appearance, True)
        viewer.actors = {name: vtk.vtkActor() for name in viewer.appearance}
        viewer.panels = [{"contours": {name: vtk.vtkActor() for name in viewer.appearance}}]
        viewer.selection_label = None
        viewer.selected_name = "heart"
        viewer.opacity = .35
        viewer.window = SimpleNamespace(Render=lambda: None)
        viewer.record = lambda event: None
        viewer.apply_visibility()
        viewer.change_opacity(.2)
        self.assertAlmostEqual(viewer.actors["liver"].GetProperty().GetOpacity(), .35)
        self.assertAlmostEqual(viewer.actors["heart"].GetProperty().GetOpacity(), .2)
        viewer.cycle_color()
        contour = viewer.panels[0]["contours"]["heart"]
        self.assertEqual(contour.GetProperty().GetColor(), viewer.actors["heart"].GetProperty().GetColor())
        self.assertEqual(contour.GetProperty().GetOpacity(), 1)

    def test_text_attachment_current_vtk(self):
        renderer = vtk.vtkRenderer()
        actor = PatientViewer.text(renderer, "Compatibility check", .02, .98, 12)
        self.assertTrue(renderer.HasViewProp(actor))

    def test_configuration_and_input_paths(self):
        self.assertEqual(validate_config(DEFAULT_CONFIG), DEFAULT_CONFIG)
        self.assertIsNone(resolve_input("latest", "latest", ROOT))
        self.assertIsNone(resolve_input("default", "default", ROOT))
        self.assertEqual(resolve_input("latest", "default", ROOT), "latest")
        self.assertEqual(Path(resolve_input("configs/app.json", "latest", ROOT)), ROOT / "configs" / "app.json")
        for override in [{"unknown": 1}, {"no_show": 1}, {"window_size": [100, 100]}, {"schema_version": True}]:
            with self.subTest(override=override), self.assertRaises(ValueError):
                validate_config(dict(DEFAULT_CONFIG, **override))


if __name__ == "__main__":
    unittest.main()
