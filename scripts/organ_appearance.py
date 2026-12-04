"""Independent organ display settings; the patient Bundle is read-only."""

from copy import deepcopy
import json
from pathlib import Path
import re

from matplotlib.colors import to_rgb
import numpy as np

from learning_outputs import save_table
from organ_measurements import MeasurementViewer


PALETTE = ("#ef694c", "#b14b6f", "#8963a8", "#387cab", "#409d87", "#d6a02d", "#667785")


def validate_appearance(document, names):
    """Validate completely before applying any part of a saved display preset."""
    if not isinstance(document, dict) or document.get("schema_version") != 1:
        raise ValueError("Appearance preset must use schema_version 1.")
    if document.get("scope") != "organ_display_only":
        raise ValueError("Expected an organ_display_only appearance preset, not a viewer state or patient manifest.")
    organs = document.get("organs")
    if not isinstance(organs, dict) or set(organs) != set(names):
        raise ValueError("Preset organ names must exactly match the loaded Bundle: " + ", ".join(names))
    result = {}
    for name in names:
        entry = organs[name]
        if not isinstance(entry, dict) or set(entry) != {"color", "opacity", "visible"}:
            raise ValueError(f"{name}: expected only color, opacity and visible.")
        color, opacity, visible = entry["color"], entry["opacity"], entry["visible"]
        if not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            raise ValueError(f"{name}: color must be a six-digit #RRGGBB string.")
        if isinstance(opacity, bool) or not isinstance(opacity, (int, float)) or not np.isfinite(opacity) or not 0 <= opacity <= 1:
            raise ValueError(f"{name}: opacity must be a finite number from 0 to 1.")
        if not isinstance(visible, bool):
            raise ValueError(f"{name}: visible must be true or false.")
        result[name] = dict(color=color.lower(), opacity=float(opacity), visible=visible)
    return result


def default_appearance(bundle):
    return {name: dict(color=record["color"], opacity=.35 if name == "liver" else 1., visible=record["enabled"])
            for name, record in bundle.records.items()}


def preset_document(appearance):
    return {"schema_version": 1, "scope": "organ_display_only", "organs": deepcopy(appearance)}


def read_appearance(path, names):
    return validate_appearance(json.loads(Path(path).read_text(encoding="utf-8-sig")), names)


def latest_appearance_path(parent):
    pointer = json.loads((parent / "latest_appearance.json").read_text(encoding="utf-8"))
    path = (parent / pointer["file"]).resolve()
    if not path.is_relative_to(parent.resolve()) or not path.is_file():
        raise ValueError("The latest saved appearance preset is missing or outside this application's output directory.")
    return path


def save_appearance_table(directory, stem, appearance, title):
    rows = [[name, entry["color"], f"{entry['opacity']:.3f}", entry["visible"]] for name, entry in appearance.items()]
    save_table(directory, stem, title, ["Organ", "Display color (#RRGGBB)", "3D opacity", "Visible"], rows,
               "Colors affect the 3D surface and its 2D contours. Opacity affects only the 3D surface; contour lines stay opaque. "
               "These settings do not change geometry, CT intensities, patient coordinates or the original USD materials.")


class AppearanceViewer(MeasurementViewer):
    def __init__(self, bundle, directory, metrics, appearance, *, offscreen=False):
        self.appearance = deepcopy(appearance)
        self.initial_appearance = deepcopy(appearance)
        self.preset_count = 0
        super().__init__(bundle, directory, metrics, offscreen=offscreen)
        self.visible = {name: entry["visible"] for name, entry in appearance.items()}
        self.opacity_slider.GetRepresentation().SetMinimumValue(0)
        self.help_text.GetPositionCoordinate().SetValue(.02, .28)
        self.help_text.GetTextProperty().SetFontSize(11)
        self.help_text.SetInput("Tab select | C center CT | P color\n"
                                "F7 opacity | F10 save | F11 load preset\n"
                                "F1-F5 hide | F6 all | F8 reset\nF9 SVG | Shift+click pick | Q quit")
        self.apply_visibility()
        self.record("initial_appearance_applied")

    def current_appearance(self):
        return {name: dict(color=entry["color"], opacity=entry["opacity"], visible=self.visible[name])
                for name, entry in self.appearance.items()}

    def apply_visibility(self):
        super().apply_visibility()
        for name, entry in self.appearance.items():
            self.actors[name].GetProperty().SetColor(*to_rgb(entry["color"]))
            self.actors[name].GetProperty().SetOpacity(entry["opacity"])
            for panel in self.panels:
                panel["contours"][name].GetProperty().SetColor(*to_rgb(entry["color"]))
        # Retain the legacy liver-opacity state field alongside the full new settings.
        if "liver" in self.appearance:
            self.opacity = self.appearance["liver"]["opacity"]

    def update_selection(self):
        super().update_selection()
        if self.selection_label is not None:
            representation = self.opacity_slider.GetRepresentation()
            representation.SetTitleText("Selected opacity")
            representation.SetValue(self.appearance[self.selected_name]["opacity"])

    def change_opacity(self, value):
        self.appearance[self.selected_name]["opacity"] = float(np.clip(value, 0, 1))
        self.apply_visibility()
        self.record("opacity_" + self.selected_name)
        self.window.Render()

    def cycle_color(self):
        entry = self.appearance[self.selected_name]
        index = PALETTE.index(entry["color"]) if entry["color"] in PALETTE else -1
        entry["color"] = PALETTE[(index + 1) % len(PALETTE)]
        self.apply_visibility()
        self.record("color_" + self.selected_name)
        self.window.Render()

    def save_preset(self):
        self.preset_count += 1
        stem = f"appearance_{self.preset_count:03d}"
        appearance = self.current_appearance()
        path = self.directory / f"{stem}.json"
        path.write_text(json.dumps(preset_document(appearance), indent=2), encoding="utf-8")
        save_appearance_table(self.directory, stem, appearance, "Saved organ appearance preset")
        parent = self.directory.parent
        (parent / "latest_appearance.json").write_text(json.dumps({
            "file": path.relative_to(parent).as_posix()}, indent=2), encoding="utf-8")
        self.record("appearance_saved_" + stem)
        self.flush_events()
        print("Saved reusable appearance preset:", path)

    def load_latest_preset(self):
        path = latest_appearance_path(self.directory.parent)
        appearance = read_appearance(path, self.bundle.records)
        # Validation has finished; now apply all entries together.
        self.appearance = appearance
        self.visible = {name: entry["visible"] for name, entry in appearance.items()}
        self.apply_visibility()
        self.record("appearance_loaded")
        self.window.Render()
        print("Loaded appearance preset:", path)

    def key_press(self, caller, event):
        key = self.interactor.GetKeySym()
        if key.lower() == "p":
            self.cycle_color()
            return
        if key == "F7":
            opacity = self.appearance[self.selected_name]["opacity"]
            self.change_opacity(1. if opacity < .99 else .35)
            return
        if key in {"F10", "F11"}:
            try:
                self.save_preset() if key == "F10" else self.load_latest_preset()
            except (OSError, ValueError, KeyError) as error:
                print(f"Appearance preset action failed: {error}")
            return
        if key == "F8":
            self.appearance = deepcopy(self.initial_appearance)
            super().key_press(caller, event)
            self.visible = {name: entry["visible"] for name, entry in self.initial_appearance.items()}
            self.apply_visibility()
            self.record("initial_appearance_restored")
            self.window.Render()
            return
        super().key_press(caller, event)

    def state(self):
        state = super().state()
        state["organ_appearance"] = self.current_appearance()
        return state

    def close(self):
        appearance = self.current_appearance()
        (self.directory / "appearance_final.json").write_text(json.dumps(preset_document(appearance), indent=2), encoding="utf-8")
        save_appearance_table(self.directory, "appearance_final", appearance, "Final organ appearance (also loadable with --appearance)")
        super().close()
