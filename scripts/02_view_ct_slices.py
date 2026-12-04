"""View CT slices and save figures and tables explaining slice and grayscale choices."""

import argparse

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from learning_outputs import (
    BLUE, SAMPLE_DIR, configure_figures, grayscale_limits, intensity_sample,
    output_directory, save_slice_selection, save_svg, save_table, slice_figure,
    write_csv, write_notes,
)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--no-show", action="store_true", help="Save outputs without opening a figure window.")
args = parser.parse_args()
configure_figures()
directory = output_directory("02_ct_slices")

image = nib.as_closest_canonical(nib.load(SAMPLE_DIR / "ct.nii.gz"))
volume = image.get_fdata(dtype=np.float32)
spacing = tuple(float(value) for value in image.header.get_zooms()[:3])
indices = tuple(size // 2 for size in volume.shape)
sample = intensity_sample(volume)
limits = grayscale_limits(sample)

figure = slice_figure(volume, spacing, indices, limits,
                      "Step 02: central orthogonal CT slices (voxel indices)")
save_svg(figure, directory / "ct_slices.svg", "Central CT slices")
save_slice_selection(directory, volume.shape, indices,
                      "Select the central index along each fixed axis: size // 2.")

stats = [
    ["Sampling rule", "volume[::4, ::4, ::4]", "One voxel every four indices along each axis; this is not the full volume."],
    ["Finite sampled voxels", int(sample.size), "Non-finite samples are excluded from the histogram and percentile calculation."],
    ["Sample minimum", f"{float(np.min(sample)):.3f}", "Smallest sampled intensity."],
    ["Sample P1 / display black", f"{limits[0]:.3f}", "The first percentile sets the display lower limit."],
    ["Sample median", f"{float(np.median(sample)):.3f}", "Half of sampled values fall at or below this value."],
    ["Display white", f"{limits[1]:.3f}", "Normally sample P99; increased to black + 1 if the range would be zero."],
    ["Sample maximum", f"{float(np.max(sample)):.3f}", "Largest sampled intensity."],
    ["Display behavior", "Shared range for all three slices", "Values below black or above white are clipped only in the display; source data stay unchanged."],
    ["Intensity unit", "As stored by NiBabel", "No independent HU calibration is established by this script."],
]
save_table(directory, "intensity_statistics", "Understand the shared grayscale range",
           ["Quantity", "Value", "Meaning"], stats,
           "The histogram and percentiles describe a regularly subsampled image, not exact full-volume statistics.",
           widths=[0.24, 0.26, 0.50])

histogram, axis = plt.subplots(figsize=(11, 5), layout="constrained")
counts, edges, _ = axis.hist(sample, bins=100, color=BLUE, edgecolor="white", linewidth=0.3)
axis.axvline(limits[0], color="#bb4935", linestyle="--", label=f"Display black: {limits[0]:.1f}")
axis.axvline(limits[1], color="#826535", linestyle="--", label=f"Display white: {limits[1]:.1f}")
axis.set_xlabel("CT intensity (as stored; HU calibration not independently verified)")
axis.set_ylabel("Sampled voxel count (linear scale)")
axis.set_title("Why the CT uses this grayscale range")
axis.legend()
histogram.suptitle(f"Regular sampling: every fourth voxel along each axis; n = {sample.size:,}")
save_svg(histogram, directory / "intensity_histogram.svg", "Sampled CT intensity histogram")
write_csv(directory / "histogram_bins.csv", ["bin_left", "bin_right", "sampled_voxel_count"],
           [[float(left), float(right), int(count)]
            for left, right, count in zip(edges[:-1], edges[1:], counts)])
plt.close(histogram)

write_notes(directory, "Step 02: CT slices and display intensities",
            "python scripts\\02_view_ct_slices.py", [
                "ct_slices.svg shows the central axial, coronal, and sagittal planes. "
                "slice_selection.svg explains which array axis was fixed and why the slice is transposed.",
                "Read intensity_histogram.svg with intensity_statistics.svg. "
                "The dashed lines set the same grayscale range in every view. "
                "Clipping changes appearance, not the stored CT values.",
                "All plotted coordinate axes use zero-based voxel indices in the RAS-oriented array. "
                "Image aspect ratios account for voxel spacing. No millimeter labels are invented.",
                "The displayed horizontal direction is stated explicitly on each axis; "
                "these figures use an array-learning layout, not a clinical reading convention.",
                "CSV files preserve the table values and all histogram bins. "
                "Use --no-show to regenerate outputs without opening a window.",
            ])
print("Canonical array shape:", volume.shape)
print("Slice indices (i, j, k):", indices)
print(f"Grayscale range: {limits[0]:.1f} to {limits[1]:.1f}")
if args.no_show:
    plt.close(figure)
else:
    print("Close the figure window to finish.")
    plt.show()
