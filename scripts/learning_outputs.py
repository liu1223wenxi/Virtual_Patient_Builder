"""Shared SVG export, numeric tables, and CT display helpers for learning scripts."""

import csv
from pathlib import Path
import textwrap
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = (
    PROJECT_ROOT / "external" / "i4h-digital-twin"
    / "patient-digital-twin" / "examples" / "data" / "s0011"
)
ORGAN_COLOR = "#ef694c"
BLUE = "#28658c"
SOURCE = (
    "Source: TotalSegmentator small dataset v2.0.1, subject s0011; "
    "Jakob Wasserthal, University Hospital Basel; CC BY 4.0. "
    "https://zenodo.org/records/10047263"
)
VIEW_NAMES = ("Axial", "Coronal", "Sagittal")
AXIS_LABELS = (
    ("i (toward Right)", "j (toward Anterior)"),
    ("i (toward Right)", "k (toward Superior)"),
    ("j (toward Anterior)", "k (toward Superior)"),
)


def configure_figures():
    """Use self-contained SVGs with outlined lettering and a white background."""
    plt.rcParams.update({
        "svg.fonttype": "path",
        "svg.image_inline": True,
        "svg.hashsalt": "virtual-patient-builder",
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.transparent": False,
        "savefig.format": "svg",
    })


def output_directory(step, organ=None):
    directory = PROJECT_ROOT / "outputs" / step
    if organ is not None:
        directory /= organ
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_svg(figure, destination, title):
    """Save SVG and check portable structure, without claiming a PowerPoint test."""
    figure.savefig(
        destination, format="svg", dpi=160, facecolor="white",
        metadata={"Title": title, "Creator": "Virtual Patient Builder",
                  "Description": SOURCE},
    )
    root = ET.parse(destination).getroot()
    if root.tag != "{http://www.w3.org/2000/svg}svg":
        raise ValueError(f"Invalid SVG root: {destination}")
    for element in root.iter():
        tag = element.tag.rsplit("}", 1)[-1]
        if tag in {"script", "foreignObject", "filter", "text"}:
            raise ValueError(f"Unexpected SVG element {tag}: {destination}")
        for key, value in element.attrib.items():
            if key.rsplit("}", 1)[-1] == "href":
                if not value.startswith(("#", "data:image/")):
                    raise ValueError(f"External SVG reference: {value}")


def write_csv(destination, columns, rows):
    # The BOM lets Excel on Windows recognize UTF-8 when opening a CSV directly.
    with destination.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def save_table(directory, stem, title, columns, rows, caption="", widths=None):
    """Save identical values as a CSV and a slide-ready SVG table."""
    rows = [list(row) for row in rows]
    write_csv(directory / f"{stem}.csv", columns, rows)
    widths = widths or [1 / len(columns)] * len(columns)
    widths = np.asarray(widths, dtype=float)
    widths /= widths.sum()
    font_size = 9
    figure_width = 14
    wrap_limits = [max(8, int(figure_width * 0.92 * w * 0.84 * 72 / (font_size * 0.56)))
                   for w in widths]

    def wrapped(row):
        return [textwrap.fill(str(value), width=limit, break_long_words=True)
                for value, limit in zip(row, wrap_limits)]

    cells = [wrapped(columns)] + [wrapped(row) for row in rows]
    heights = [0.20 + 0.18 * max(cell.count("\n") + 1 for cell in row)
               for row in cells]
    caption_text = textwrap.fill(caption, width=150)
    footer_height = 0.25 + 0.16 * (caption_text.count("\n") + 1) if caption else 0.2
    body_height = sum(heights)
    figure_height = body_height + footer_height + 0.8
    figure = plt.figure(figsize=(figure_width, figure_height))
    figure.text(0.04, 1 - 0.30 / figure_height, title,
                fontsize=15, fontweight="bold", va="top", color="#18384b")
    axis = figure.add_axes([0.04, footer_height / figure_height,
                            0.92, body_height / figure_height])
    axis.set_axis_off()
    table = axis.table(cellText=cells[1:], colLabels=cells[0], colWidths=widths,
                       cellLoc="left", colLoc="left", bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    for (row_index, _), cell in table.get_celld().items():
        cell.set_height(heights[row_index] / body_height)
        cell.set_edgecolor("#d6e0e6")
        cell.set_linewidth(0.5)
        cell.PAD = 0.08
        if row_index == 0:
            cell.set_facecolor("#234b63")
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor("#f0f5f8" if row_index % 2 else "white")
    if caption:
        figure.text(0.04, 0.12 / figure_height, caption_text, fontsize=9,
                    va="bottom", color="#44535d")
    save_svg(figure, directory / f"{stem}.svg", title)
    plt.close(figure)


def write_notes(directory, title, command, paragraphs, *, rerun_policy=None):
    """Keep learning goals, the exact command, sources, and a file index together."""
    inventory = "\n".join(f"- `{path.relative_to(directory).as_posix()}`" for path in sorted(directory.rglob("*"))
                          if path.suffix in {".svg", ".csv", ".obj", ".vtp", ".json", ".usd", ".usda", ".usdc", ".yaml", ".yml", ".npy", ".txt"})
    policy = rerun_policy or (
        "Rerunning the same step and organ replaces its named outputs. "
        "Other step and organ directories are preserved."
    )
    content = (
        f"# {title}\n\nRun from the project root:\n\n```bat\n{command}\n```\n\n"
        + "\n\n".join(paragraphs)
        + f"\n\n## Files\n\n{inventory}\n\n## Source\n\n{SOURCE}\n\n"
        "SVG lettering is outlined; CT pixels and full 3D surface renders are embedded in the SVG. "
        "No external image files or fonts are needed. Structure checks run on export; "
        "actual appearance in your PowerPoint version still needs a manual check.\n\n"
        + policy + "\n"
    )
    (directory / "README.md").write_text(content, encoding="utf-8")
    print("Learning outputs:", directory)


def intensity_sample(volume):
    sample = volume[::4, ::4, ::4].ravel()
    sample = sample[np.isfinite(sample)]
    if sample.size == 0:
        raise ValueError("No finite intensities were found in the sampled CT.")
    return sample


def grayscale_limits(sample):
    low, high = (float(value) for value in np.percentile(sample, [1, 99]))
    return low, (high if high > low else low + 1)


def orthogonal_slices(array, indices):
    i, j, k = indices
    return (array[:, :, k].T, array[:, j, :].T, array[i, :, :].T)


def slice_aspects(spacing):
    return (float(spacing[1] / spacing[0]), float(spacing[2] / spacing[0]),
            float(spacing[2] / spacing[1]))


def slice_titles(indices):
    i, j, k = indices
    return (f"Axial: k = {k}", f"Coronal: j = {j}", f"Sagittal: i = {i}")


def draw_ct(axis, pixels, aspect, limits, mask=None):
    low, high = limits
    if mask is None:
        return axis.imshow(pixels, cmap="gray", origin="lower",
                           interpolation="nearest", vmin=low, vmax=high, aspect=aspect)
    # Preblend the colored mask into RGB to avoid layered image transparency in PPT.
    gray = np.clip((pixels - low) / (high - low), 0, 1)
    rgb = np.repeat(gray[..., np.newaxis], 3, axis=-1)
    rgb[mask] = 0.55 * rgb[mask] + 0.45 * np.asarray(to_rgb(ORGAN_COLOR))
    return axis.imshow(rgb, origin="lower", interpolation="nearest", aspect=aspect)


def slice_figure(volume, spacing, indices, limits, title, mask=None):
    figure, axes = plt.subplots(1, 3, figsize=(15, 7), layout="constrained")
    pixels = orthogonal_slices(volume, indices)
    masks = orthogonal_slices(mask, indices) if mask is not None else (None,) * 3
    for n, axis in enumerate(axes):
        draw_ct(axis, pixels[n], slice_aspects(spacing)[n], limits, masks[n])
        axis.set_title(slice_titles(indices)[n])
        axis.set_xlabel(AXIS_LABELS[n][0])
        axis.set_ylabel(AXIS_LABELS[n][1])
    figure.suptitle(title)
    return figure


def save_slice_selection(directory, shape, indices, reason):
    i, j, k = indices
    rows = [
        ["Axial", f"k = {k}", f"volume[:, :, {k}].T",
         f"{shape[1]} rows x {shape[0]} columns", "i / j"],
        ["Coronal", f"j = {j}", f"volume[:, {j}, :].T",
         f"{shape[2]} rows x {shape[0]} columns", "i / k"],
        ["Sagittal", f"i = {i}", f"volume[{i}, :, :].T",
         f"{shape[2]} rows x {shape[1]} columns", "j / k"],
    ]
    save_table(directory, "slice_selection", "How the three slices were selected",
               ["Plane", "Fixed index", "Array extraction", "Displayed image", "X / Y axes"],
               rows, reason + " All indices refer to the RAS-oriented array and start at zero.",
               widths=[0.12, 0.12, 0.29, 0.29, 0.18])
