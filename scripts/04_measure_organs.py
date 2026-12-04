"""Compare organ voxel counts and volumes while recording spatial-unit assumptions."""

import argparse

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from learning_outputs import (
    BLUE, ORGAN_COLOR, SAMPLE_DIR, configure_figures, output_directory,
    save_svg, save_table, write_notes,
)


UNIT_REFERENCE = "https://isaac-for-healthcare.github.io/digital-twin-pipelines/patient-digital-twin/"
MM_PER_UNIT = {"mm": 1.0, "meter": 1000.0, "micron": 0.001}
DEFAULT_ORGANS = ["liver", "heart", "spleen", "kidney_left", "kidney_right"]
mask_directory = SAMPLE_DIR / "segmentations"
available_organs = sorted(path.name[:-7] for path in mask_directory.glob("*.nii.gz"))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--organs", nargs="+", choices=available_organs, default=DEFAULT_ORGANS,
                    help="Masks to measure (default: liver, heart, spleen, and both kidneys).")
parser.add_argument("--assume-unit", choices=list(MM_PER_UNIT),
                    help="Explicit length-unit assumption, used only when header units are unknown.")
parser.add_argument("--no-show", action="store_true", help="Save outputs without opening the comparison chart.")
args = parser.parse_args()
if len(set(args.organs)) != len(args.organs):
    parser.error("Select each organ only once.")
configure_figures()

# Use only the CT header as the reference grid; no CT intensity array is needed.
ct_image = nib.as_closest_canonical(nib.load(SAMPLE_DIR / "ct.nii.gz"))
header_unit = ct_image.header.get_xyzt_units()[0]
if len(ct_image.shape) != 3:
    raise ValueError("Expected a three-dimensional CT reference grid.")
if args.assume_unit and header_unit != "unknown" and args.assume_unit != header_unit:
    parser.error("The requested assumption conflicts with the unit declared in the CT header.")
assumed = header_unit == "unknown" and args.assume_unit is not None
effective_unit = args.assume_unit if assumed else header_unit
known_scale = effective_unit in MM_PER_UNIT
mode = f"assumed_{effective_unit}" if assumed else ("header_units" if known_scale else "unknown_units")
directory = output_directory("04_organ_volumes", mode)
unit_note = (f"Header unit unknown; {effective_unit} explicitly assumed."
             if assumed else f"Unit declared in the header: {header_unit}.")
if not known_scale:
    unit_note = "Header unit unknown; no assumption supplied. Physical volumes are not computed."
command = "python scripts\\04_measure_organs.py --organs " + " ".join(args.organs)
if args.assume_unit:
    command += f" --assume-unit {args.assume_unit}"

voxel_volume_numeric = float(abs(np.linalg.det(ct_image.affine[:3, :3])))
if not np.isfinite(voxel_volume_numeric) or voxel_volume_numeric <= 0:
    raise ValueError("The CT affine does not define a finite, positive voxel volume.")
voxel_volume_mm3 = (voxel_volume_numeric * MM_PER_UNIT[effective_unit] ** 3
                    if known_scale else None)

policy_rows = [
    ["Original CT header unit", header_unit, "Read from the NIfTI header; the source file is not changed."],
    ["Requested unit assumption", args.assume_unit or "None", "Only applied when the header unit is unknown."],
    ["Unit used for calculations", effective_unit, unit_note],
    ["Affine determinant magnitude", f"{voxel_volume_numeric:.9g}", "Voxel volume in header-coordinate units cubed."],
    ["Length conversion to mm", MM_PER_UNIT.get(effective_unit, "Not available"), "The length conversion factor is cubed for volumes."],
    ["Voxel volume in mm^3", f"{voxel_volume_mm3:.9g}" if known_scale else "Not computed", "abs(det(affine[:3, :3])) * (mm per coordinate unit)^3."],
    ["Mask volume in mL", "foreground voxels * voxel volume in mm^3 / 1000", "1000 mm^3 = 1 mL."],
    ["Interpretation status", "Conditional on the explicit unit assumption" if assumed else "Based on header metadata" if known_scale else "Counts only", "An importer convention is not independent verification of the original acquisition units."],
]
save_table(directory, "unit_policy", "Read this first: how spatial units are handled",
           ["Item", "Value", "Interpretation"], policy_rows, unit_note,
           widths=[0.26, 0.30, 0.44])

alignment_rows = []
records = []
for organ in args.organs:
    mask_path = mask_directory / f"{organ}.nii.gz"
    image = nib.as_closest_canonical(nib.load(mask_path))
    mask_unit = image.header.get_xyzt_units()[0]
    shape_match = image.shape == ct_image.shape
    difference = float(np.max(np.abs(image.affine - ct_image.affine)))
    affine_match = bool(np.allclose(image.affine, ct_image.affine, rtol=0, atol=1e-4))
    grid_ok = shape_match and affine_match and mask_unit == header_unit
    if not grid_ok:
        alignment_rows.append([organ, str(image.shape), difference, mask_unit, "Not loaded", "FAIL"])
        save_table(directory, "alignment_checks", "Organ mask alignment checks",
                   ["Organ", "Array shape", "Max affine difference", "Header unit", "Mask values", "Result"],
                   alignment_rows, "CT reference shape: " + str(ct_image.shape))
        raise ValueError(f"{organ} is not aligned to the CT grid; see alignment_checks.svg.")

    # Load one full mask at a time. Count the supplied annotation without inference.
    values = np.asanyarray(image.dataobj)
    labels = np.unique(values)
    binary = bool(np.all(np.isin(labels, [0, 1])))
    alignment_rows.append([organ, str(image.shape), difference, mask_unit,
                           str(labels.tolist()), "PASS" if binary else "FAIL: nonbinary"])
    if not binary:
        save_table(directory, "alignment_checks", "Organ mask alignment checks",
                   ["Organ", "Array shape", "Max affine difference", "Header unit", "Mask values", "Result"],
                   alignment_rows, "All masks must contain only binary values 0 and 1.")
        raise ValueError(f"{organ} is not a binary mask.")
    count = int(np.count_nonzero(values == 1))
    records.append({
        "organ": organ, "count": count,
        "volume_ml": count * voxel_volume_mm3 / 1000 if known_scale else None,
        "status": "Nonempty annotation" if count else "Empty annotation",
    })
    del values

save_table(directory, "alignment_checks", "Organ mask alignment checks",
           ["Organ", "Array shape", "Max affine difference", "Header unit", "Mask values", "Result"],
           alignment_rows,
           "All masks use the CT grid after closest-RAS orientation. Affine tolerance: absolute 0.0001, relative 0. " + unit_note,
           widths=[0.18, 0.24, 0.18, 0.13, 0.15, 0.12])

records.sort(key=lambda record: record["count"], reverse=True)
summary_rows = [[record["organ"], record["count"],
                 f"{voxel_volume_mm3:.6f}" if known_scale else "Not computed",
                 f"{record['volume_ml']:.6f}" if known_scale else "Not computed",
                 record["status"]] for record in records]
save_table(directory, "organ_summary", "Step 04: from binary masks to organ volumes",
           ["Organ", "Foreground voxels", "Voxel volume (mm^3)", "Mask volume (mL)", "Annotation status"],
           summary_rows, unit_note + " Values describe these supplied labels within the scan coverage.",
           widths=[0.22, 0.18, 0.20, 0.20, 0.20])

calculation_rows = []
for record in records:
    if known_scale:
        expression = f"{record['count']} x {voxel_volume_mm3:.6f} / 1000"
        result = f"{record['volume_ml']:.6f} mL"
    else:
        expression = "Foreground count is known; millimeter scale is not."
        result = "Physical volume not computed"
    calculation_rows.append([record["organ"], expression, result])
save_table(directory, "volume_calculation", "Worked calculations: count x voxel volume",
           ["Organ", "Calculation (mm^3 to mL)", "Result"], calculation_rows,
           unit_note + " These are voxel-mask volumes, before any surface extraction or smoothing.",
           widths=[0.22, 0.50, 0.28])

figure, axis = plt.subplots(figsize=(11, 6), layout="constrained")
names = [record["organ"].replace("_", " ") for record in records]
numbers = [record["volume_ml"] if known_scale else record["count"] for record in records]
bars = axis.barh(names, numbers, color=[ORGAN_COLOR if n == 0 else BLUE for n in range(len(names))])
axis.invert_yaxis()
axis.bar_label(bars, labels=[f"{value:,.2f}" if known_scale else f"{value:,}" for value in numbers], padding=5)
axis.set_xlim(0, max(numbers) * 1.24 if max(numbers) > 0 else 1)
axis.set_xlabel("Mask volume (mL)" if known_scale else "Foreground voxel count")
axis.set_title(unit_note, fontsize=10)
figure.suptitle("Compare the supplied organ masks", fontsize=15)
save_svg(figure, directory / "organ_comparison.svg", "Organ mask comparison")

write_notes(directory, "Step 04: organ voxel counts and mask volumes", command, [
    "Read unit_policy.svg first. An explicit --assume-unit mm follows the NVIDIA importer "
    "convention for unspecified NIfTI units. It does not repair or independently verify the original metadata. "
    "Without that option, unknown units yield counts only. Known header units take precedence.",
    "NVIDIA documents the unspecified-unit convention under 'Optionally attach CT': " + UNIT_REFERENCE,
    "Read organ_summary.svg with volume_calculation.svg. For an orthogonal 1.5 mm isotropic grid, "
    "one voxel occupies 1.5 x 1.5 x 1.5 = 3.375 mm^3. Count the mask's 1-valued voxels, "
    "multiply by voxel volume, and divide by 1000 to express the result in mL.",
    "The calculation uses the affine determinant rather than just multiplying header spacings, "
    "so the geometric definition also accounts for a general nonsingular affine.",
    "alignment_checks.svg records each mask's grid and binary values. Only mask arrays are "
    "loaded; the CT header supplies the reference geometry. No new segmentation is generated.",
    "organ_comparison.svg compares this subject's supplied labels. Volumes refer to labeled "
    "voxels inside the scan coverage, and do not establish complete-organ coverage or normality. "
    "An empty annotation does not establish the absence of an organ.",
    "This mask-volume result will be the baseline for comparison with later reconstructed meshes. "
    "A surface volume may differ after boundary interpolation, smoothing, or simplification.",
    "All figures are SVG; table values are also CSV. Separate assumed-unit and unknown-unit "
    "subdirectories preserve the distinction between declared information and explicit assumptions.",
])
print(unit_note)
for record in records:
    result = f"{record['volume_ml']:.3f} mL" if known_scale else "physical volume not computed"
    print(f"{record['organ']}: {record['count']:,} voxels; {result}")
if args.no_show:
    plt.close(figure)
else:
    print("Close the figure window to finish.")
    plt.show()
