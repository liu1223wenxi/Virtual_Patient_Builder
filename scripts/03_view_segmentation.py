"""Overlay organ masks and save learning figures, alignment checks, and statistics."""

import argparse

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np

from learning_outputs import (
    AXIS_LABELS, BLUE, ORGAN_COLOR, SAMPLE_DIR, VIEW_NAMES, configure_figures,
    draw_ct, grayscale_limits, intensity_sample, orthogonal_slices,
    output_directory, save_slice_selection, save_svg, save_table, slice_aspects,
    slice_figure, slice_titles, write_csv, write_notes,
)


mask_dir = SAMPLE_DIR / "segmentations"
available_organs = sorted(path.name[:-7] for path in mask_dir.glob("*.nii.gz"))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--organ", default="liver", choices=available_organs,
                    help="Organ mask to display (default: liver).")
parser.add_argument("--no-show", action="store_true", help="Save outputs without opening a figure window.")
args = parser.parse_args()
configure_figures()
directory = output_directory("03_segmentation", args.organ)
command = f"python scripts\\03_view_segmentation.py --organ {args.organ}"

# Reorder or flip both arrays to the same orientation without interpolation.
ct_image = nib.as_closest_canonical(nib.load(SAMPLE_DIR / "ct.nii.gz"))
mask_image = nib.as_closest_canonical(nib.load(mask_dir / f"{args.organ}.nii.gz"))
ct_unit = ct_image.header.get_xyzt_units()[0]
mask_unit = mask_image.header.get_xyzt_units()[0]
shape_match = ct_image.shape == mask_image.shape
max_affine_difference = float(np.max(np.abs(ct_image.affine - mask_image.affine)))
affine_match = bool(np.allclose(ct_image.affine, mask_image.affine, rtol=0, atol=1e-4))
unit_match = ct_unit == mask_unit

alignment_rows = [
    ["RAS-oriented array shape", str(ct_image.shape), str(mask_image.shape), "PASS" if shape_match else "FAIL"],
    ["RAS-oriented axis directions", str(nib.aff2axcodes(ct_image.affine)),
     str(nib.aff2axcodes(mask_image.affine)), "Compare with affine, not in isolation"],
    ["Spatial unit", ct_unit, mask_unit, "PASS" if unit_match else "FAIL"],
    ["Maximum affine element difference", "Reference affine", f"{max_affine_difference:.8g}",
     "PASS" if affine_match else "FAIL"],
    ["Affine comparison tolerance", "Relative: 0", "Absolute: 0.0001", "Numeric comparison in header coordinates"],
    ["Physical unit established", ct_unit, mask_unit,
     "Not established" if "unknown" in {ct_unit, mask_unit} else "Declared in headers"],
]
save_table(directory, "alignment_checks", f"Check CT and {args.organ} mask alignment",
           ["Check", "CT", "Mask / comparison", "Result"], alignment_rows,
           "Matching array shape alone is insufficient. The affine must also agree. Matching 'unknown' units do not establish millimeters.",
           widths=[0.28, 0.20, 0.24, 0.28])
if not (shape_match and affine_match and unit_match):
    write_notes(directory, "Alignment check failed", command, [
        "Read alignment_checks.svg before attempting an overlay. No new overlay was generated.",
        "The code does not silently resample a mismatched mask or guess its spatial units.",
    ])
    raise ValueError("CT and mask grids or units differ. See the saved alignment checks.")

volume = ct_image.get_fdata(dtype=np.float32)
mask_data = np.asanyarray(mask_image.dataobj)
labels = np.unique(mask_data)
if not np.all(np.isin(labels, [0, 1])):
    raise ValueError(f"Expected a binary mask with values 0 and 1; found {labels}.")
mask = mask_data == 1
voxel_count = int(np.count_nonzero(mask))
if voxel_count == 0:
    raise ValueError(f"The selected mask is empty: {args.organ}.")

# Count organ voxels in every slice, then select each direction's largest section.
profiles = [mask.sum(axis=(1, 2)), mask.sum(axis=(0, 2)), mask.sum(axis=(0, 1))]
indices = tuple(int(profile.argmax()) for profile in profiles)
spacing = tuple(float(value) for value in ct_image.header.get_zooms()[:3])
limits = grayscale_limits(intensity_sample(volume))
aspects = slice_aspects(spacing)
pixels = orthogonal_slices(volume, indices)
mask_slices = orthogonal_slices(mask, indices)

figure = slice_figure(volume, spacing, indices, limits,
                      f"Step 03: CT with {args.organ} segmentation", mask=mask)
figure.axes[0].legend(handles=[Patch(facecolor=ORGAN_COLOR, label=f"{args.organ} mask")])
save_svg(figure, directory / "segmentation_overlay.svg", f"CT with {args.organ} segmentation")
save_slice_selection(directory, volume.shape, indices,
                      "For each direction, choose the slice containing the most organ voxels. "
                      "Ties use the first index. These are three independently selected sections.")

comparison, axes = plt.subplots(3, 3, figsize=(15, 15), layout="constrained")
mask_cmap = ListedColormap(["#151b24", ORGAN_COLOR])
row_labels = ("CT", "Mask: 0 = dark, 1 = orange", "CT + mask")
for col in range(3):
    draw_ct(axes[0, col], pixels[col], aspects[col], limits)
    axes[1, col].imshow(mask_slices[col].astype(np.uint8), cmap=mask_cmap,
                        vmin=0, vmax=1, origin="lower", interpolation="nearest", aspect=aspects[col])
    draw_ct(axes[2, col], pixels[col], aspects[col], limits, mask_slices[col])
    axes[0, col].set_title(slice_titles(indices)[col])
    for row in range(3):
        axes[row, col].set_xlabel(AXIS_LABELS[col][0])
        label = AXIS_LABELS[col][1]
        axes[row, col].set_ylabel(f"{row_labels[row]}\n{label}" if col == 0 else label)
comparison.suptitle(f"Understand segmentation: CT, binary mask, and overlay ({args.organ})")
save_svg(comparison, directory / "ct_mask_overlay_comparison.svg",
         f"CT, binary mask, and overlay comparison for {args.organ}")
plt.close(comparison)

profile_figure, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
profile_rows = []
for axis, plane, fixed_axis in zip(axes, VIEW_NAMES, [2, 1, 0]):
    profile = profiles[fixed_axis]
    selected = indices[fixed_axis]
    axis_name = "ijk"[fixed_axis]
    axis.plot(np.arange(profile.size), profile, color=BLUE, linewidth=1.5)
    axis.axvline(selected, color=ORGAN_COLOR, linestyle="--", label=f"Selected: {selected}")
    axis.set_title(f"{plane}: fix {axis_name}")
    axis.set_xlabel(f"{axis_name} slice index")
    axis.set_ylabel("Organ voxels in this slice")
    axis.legend()
    profile_rows.extend([plane, axis_name, n, int(value), n == selected]
                        for n, value in enumerate(profile))
profile_figure.suptitle(f"Why these slices were selected: {args.organ} voxel counts by slice")
save_svg(profile_figure, directory / "mask_voxels_by_slice.svg", f"{args.organ} voxel counts by slice")
write_csv(directory / "mask_voxels_by_slice.csv",
           ["plane", "fixed_axis", "slice_index", "organ_voxel_count", "selected"], profile_rows)
plt.close(profile_figure)

voxel_volume = float(abs(np.linalg.det(ct_image.affine[:3, :3])))
# Convert to mL only when the header explicitly declares a recognized length unit.
ml_per_unit_cubed = {"mm": 0.001, "meter": 1_000_000, "micron": 1e-12}
physical_volume = (f"{voxel_count * voxel_volume * ml_per_unit_cubed[ct_unit]:.3f} mL"
                   if ct_unit in ml_per_unit_cubed else "Not computed: spatial unit is unknown")
stats = [
    ["Organ", args.organ, "Existing dataset annotation; no new model inference is performed."],
    ["Mask values", str(labels.tolist()), "0 = background; 1 = organ."],
    ["Total grid voxels", int(mask.size), "All voxels in the shared CT and mask grid."],
    ["Organ voxels", voxel_count, "Number of voxels whose mask value equals 1."],
    ["Background voxels", int(mask.size) - voxel_count, "Number of voxels whose mask value equals 0."],
    ["Grid occupied by organ", f"{100 * voxel_count / mask.size:.4f}%", "This percentage includes the entire image grid, including air outside the body."],
    ["Spatial unit", ct_unit, "Only explicitly declared units are used for physical-volume conversion."],
    ["Voxel volume (numeric)", f"{voxel_volume:.6g}", "Absolute affine determinant, in the header's coordinate units cubed."],
    ["Mask physical volume", physical_volume, "Foreground count times voxel volume; not a surface-mesh volume."],
]
for axis_name, profile in zip("ijk", profiles):
    nonzero = np.flatnonzero(profile)
    stats.append([f"Occupied {axis_name} indices (inclusive)", f"{nonzero[0]} to {nonzero[-1]}",
                  "Extent of the mask along this RAS-oriented array axis."])
save_table(directory, "mask_statistics", f"Understand the {args.organ} binary mask",
           ["Quantity", "Value", "Meaning"], stats,
           "Voxel counts are exact for this supplied binary mask. A physical volume is reported only if header units are known.",
           widths=[0.25, 0.25, 0.50])

write_notes(directory, f"Step 03: {args.organ} segmentation", command, [
    "Start with ct_mask_overlay_comparison.svg: each column shows one plane, and the rows "
    "show the original CT, the binary mask, and their overlay at identical voxel indices.",
    "segmentation_overlay.svg keeps the compact three-view layout. The overlay is preblended "
    "with 45% organ color into a single image per panel to reduce transparency issues in PowerPoint.",
    "Read alignment_checks.svg before trusting an overlay. Shape, affine, and units are checked "
    "after both images are placed in the closest RAS orientation, without interpolation.",
    "mask_voxels_by_slice.svg explains the slice selection: the dashed line is the first "
    "largest cross-section in each direction. Counts are voxel counts, not areas in square millimeters.",
    "mask_statistics.svg distinguishes the mask's foreground count, bounding index ranges, "
    "and physical volume. If the header unit is unknown, no milliliters are invented.",
    "CSV files contain all table values and per-slice voxel counts. Different organs have separate "
    "output directories. Use --no-show to save outputs without opening a window.",
])
print("Organ:", args.organ)
print("Mask values:", labels.tolist())
print("Organ voxel count:", voxel_count)
print("CT and mask shapes and affines match.")
print("Spatial unit:", ct_unit)
print("Mask physical volume:", physical_volume)
print("Selected slice indices (i, j, k):", indices)
if args.no_show:
    plt.close(figure)
else:
    print("Close the figure window to finish.")
    plt.show()
