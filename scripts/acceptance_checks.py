"""Evidence helpers for final acceptance. Missing evidence remains pending."""

import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET


MANUAL_CHECKS = [
    ("ct_alignment", "After Tab and C for heart and kidneys, did CT contours and the 3D marker remain spatially consistent?"),
    ("navigation_selection", "Did 3D rotation/pan/zoom and organ selection (Tab and Shift+click) work as expected?"),
    ("readable_controls", "Were all six sliders, labels, measurement values and keyboard hints readable without overlap?"),
    ("preset_restore", "Did independent opacity/color edits, F10 save, further edits and F11 restore visibly work?"),
    ("powerpoint_svg", "Did both a saved four-view SVG and a learning-table SVG display correctly when inserted into PowerPoint?"),
]


def validate_svg(path):
    root = ET.parse(path).getroot()
    if root.tag != "{http://www.w3.org/2000/svg}svg":
        raise ValueError("Not an SVG root")
    for item in root.iter():
        tag = item.tag.rsplit("}", 1)[-1]
        if tag in {"script", "foreignObject", "filter", "text"}:
            raise ValueError("Unexpected SVG element: " + tag)
        for key, value in item.attrib.items():
            if key.rsplit("}", 1)[-1] == "href" and not value.startswith(("#", "data:image/")):
                raise ValueError("External SVG reference")


def resolve_session(parent, explicit=None):
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_dir():
            raise ValueError("Session directory does not exist: " + str(path))
        return path
    pointer_path = parent / "latest_run.json"
    if not pointer_path.is_file():
        return None
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    path = (parent / pointer["directory"]).resolve()
    if not path.is_relative_to(parent.resolve()) or not path.is_dir():
        raise ValueError("Invalid latest application session directory")
    return path


def inspect_session(session, signature):
    rows, events = [], []
    if session is None:
        rows.append(["Application", "Unified app session", "PENDING", "Run python app.py interactively before final acceptance."])
        return rows, events, False
    manifest = json.loads((session / "application_session.json").read_text(encoding="utf-8"))
    matched = manifest.get("bundle_identity", {}).get("signature") == signature
    rows.append(["Application", "Session matches the checked Bundle", "PASS" if matched else "FAIL", str(session)])
    rows.append(["Application", "Session completed and preserved geometry", "PASS" if manifest.get("completed") and manifest.get("geometry_unchanged") else "FAIL",
                 f"status={manifest.get('status')}; geometry_unchanged={manifest.get('geometry_unchanged')}"])
    rows.append(["Application", "Interactive session completed", "PASS" if manifest.get("interactive_requested") and manifest.get("completed") else "PENDING",
                 "Offscreen rendering alone does not verify the interactive controls."])
    rows.append(["Application", "Initial render and state saved", "PASS" if (session / "snapshot_001_initial.svg").is_file() and (session / "snapshot_001_initial_state.json").is_file() else "FAIL",
                 "Automatic four-view snapshot plus matching state JSON"])
    svg_files = sorted(session.glob("*.svg"))
    errors = []
    for path in svg_files:
        try:
            validate_svg(path)
        except (ET.ParseError, ValueError) as error:
            errors.append(f"{path.name}: {error}")
    rows.append(["Application", "All session SVG files structurally portable", "PASS" if svg_files and not errors else "FAIL",
                 "; ".join(errors) if errors else f"{len(svg_files)} SVGs checked; actual PowerPoint appearance requires manual review."])
    if matched:
        with (session / "interaction_events.csv").open(encoding="utf-8-sig", newline="") as stream:
            events = list(csv.DictReader(stream))
    return rows, events, matched


def interaction_evidence(events):
    names = [row["Event"] for row in events]
    definitions = [
        ("Browse CT slices", any(name.startswith("slice_") for name in names)),
        ("Select an organ beyond initialization", sum(name.startswith("select_") for name in names) >= 2),
        ("Center CT near the selected organ", any(name.startswith("center_") for name in names)),
        ("Change an organ color", any(name.startswith("color_") for name in names)),
        ("Change an organ opacity", any(name.startswith("opacity_") for name in names)),
        ("Toggle organ visibility", any(name.startswith("toggle_") for name in names)),
        ("Save an appearance preset", any(name.startswith("appearance_saved_") for name in names)),
        ("Reload an appearance preset", "appearance_loaded" in names),
        ("Save a manual F9 snapshot", "snapshot_manual" in names),
    ]
    return [[name, "RECORDED" if present else "PENDING",
             "Event found in this Bundle's application session" if present else "Perform this action in app.py, then rerun acceptance"]
            for name, present in definitions]


def overall_status(automatic, interactions, manual):
    if any(row[2] == "FAIL" for row in automatic) or any(row[2] == "FAIL" for row in manual):
        return "FAIL"
    if any(row[2] != "PASS" for row in automatic) or any(row[1] != "RECORDED" for row in interactions) or any(row[2] != "PASS" for row in manual):
        return "PENDING"
    return "PASS"
