"""Inspect the CT header and export metadata and coordinate learning tables."""

import nibabel as nib
import numpy as np

from learning_outputs import (
    SAMPLE_DIR, configure_figures, output_directory, save_table, write_notes,
)


configure_figures()
directory = output_directory("01_metadata")
ct_path = SAMPLE_DIR / "ct.nii.gz"
image = nib.load(ct_path)
shape = image.shape
spacing = tuple(float(value) for value in image.header.get_zooms()[:3])
unit = image.header.get_xyzt_units()[0]
directions = nib.aff2axcodes(image.affine)
coordinate_unit = "unspecified coordinate units" if unit == "unknown" else unit

print("CT file:", ct_path.name)
print("Array shape:", shape)
print("Voxel spacing:", spacing)
print("Spatial unit:", unit)
print("Stored data type:", image.get_data_dtype())
print("Axis directions:", directions)
print("Voxel-to-world affine matrix:")
print(image.affine)

rows = [
    ["Sample", "s0011 / ct.nii.gz", "The source patient image; the original file is unchanged."],
    ["Array shape (i, j, k)", str(shape), "Voxel counts along the three stored array axes."],
    ["Total voxels", int(np.prod(shape)), "The product of the array dimensions."],
    ["Voxel spacing", str(spacing), "Distances between neighboring voxel centers along each axis."],
    ["Spatial unit", unit, "If unknown, do not silently interpret distances as millimeters."],
    ["Stored data type", str(image.get_data_dtype()), "The stored numeric type; it does not alone establish HU calibration."],
    ["Axis directions", str(directions), "Directions reached by increasing i, j, k; R=Right, A=Anterior, S=Superior."],
    ["First voxel center", str(tuple(float(x) for x in image.affine[:3, 3])),
     "World coordinate of voxel index (0, 0, 0), not a corner of the voxel."],
    ["Spatial voxel volume (numeric)", f"{abs(np.linalg.det(image.affine[:3, :3])):.6g}",
     f"Absolute determinant of the affine linear part, in ({coordinate_unit}) cubed."],
    ["Data loading", "Header and affine only", "The full voxel array is not loaded in this step."],
]
save_table(directory, "metadata", "Step 01: understand the CT image header",
           ["Property", "Value", "How to interpret it"], rows,
           "Shape describes how many voxels there are; spacing describes the distance between their centers.",
           widths=[0.23, 0.26, 0.51])

affine_rows = [[label, *[f"{value:.8f}" for value in row]]
               for label, row in zip(["world x", "world y", "world z", "homogeneous"], image.affine)]
save_table(directory, "affine_matrix", "Voxel indices become world coordinates through the affine",
           ["Output component", "i coefficient", "j coefficient", "k coefficient", "Offset"],
           affine_rows,
           "[x, y, z, 1]^T = affine @ [i, j, k, 1]^T. The final column is translation; spatial units come from the header.")

examples = [
    ("First voxel", (0, 0, 0)),
    ("One step along i", (1, 0, 0)),
    ("One step along j", (0, 1, 0)),
    ("One step along k", (0, 0, 1)),
    ("Central voxel", tuple(size // 2 for size in shape)),
    ("Last voxel", tuple(size - 1 for size in shape)),
]
coordinate_rows = []
for label, index in examples:
    world = nib.affines.apply_affine(image.affine, index)
    coordinate_rows.append([label, str(index), *[f"{value:.6f}" for value in world]])
save_table(directory, "coordinate_examples", "Worked examples: voxel index to world coordinate",
           ["Example", "Voxel index (i, j, k)", "World x", "World y", "World z"],
           coordinate_rows,
           f"World coordinates use {coordinate_unit}. These are voxel-center coordinates, not image-edge coordinates.",
           widths=[0.23, 0.26, 0.17, 0.17, 0.17])

write_notes(directory, "Step 01: CT metadata and spatial coordinates",
            "python scripts\\01_inspect_patient.py", [
                "Start with metadata.svg, then read affine_matrix.svg and coordinate_examples.svg. "
                "Each SVG table has a CSV containing the same numeric values.",
                "Compare the first voxel with the three one-axis steps: the differences are the "
                "first three affine columns. Compare the center and last voxel with the image shape.",
                "The file is read in its stored orientation. Later viewers reorder or flip the array "
                "to the closest RAS orientation and use the corresponding updated affine.",
                "An unknown spatial unit is missing metadata, not proof that the spacing is in mm. "
                "No physical organ volume or HU calibration is inferred here.",
            ])
