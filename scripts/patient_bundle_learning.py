"""Patient Bundle validation and CT/mesh learning figures; no work runs on import."""

import itertools

from matplotlib.collections import LineCollection
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import trimesh

from learning_outputs import (
    grayscale_limits, intensity_sample, orthogonal_slices, save_svg, save_table,
    slice_aspects, slice_titles,
)


def new_run_directory(parent):
    for number in itertools.count(1):
        directory = parent / f"run_{number:03d}"
        try:
            directory.mkdir()
            return directory
        except FileExistsError:
            continue


def artifact_path(bundle_directory, value):
    destination = (bundle_directory / value).resolve()
    if not destination.is_relative_to(bundle_directory.resolve()) or not destination.is_file():
        raise ValueError(f"Invalid or missing bundle artifact: {value}")
    return destination


def maximum_array_difference(first, second):
    if first.shape != second.shape:
        return float("inf")
    # Bound temporary allocations when checking the entire CT.
    return max(float(np.max(np.abs(first[start:start + 16] - second[start:start + 16])))
               for start in range(0, first.shape[0], 16))


def save_affine_tables(directory, scan, unit_note):
    rows = []
    for name, matrix in [("IJK -> native RAS mm", scan.ijk_to_world),
                          ("IJK -> RAS m", scan.ijk_to_ras_m)]:
        for row_index, row in enumerate(matrix):
            rows.append([name, row_index, *[f"{value:.9f}" for value in row]])
    save_table(directory, "scan_affines", "One CT grid, two explicit physical unit conventions",
               ["Mapping", "Row", "i coefficient", "j coefficient", "k coefficient", "Offset"], rows,
               "The affine maps voxel centers. Its first three rows, including translation, change scale between mm and m. " + unit_note,
               widths=[0.27, 0.05, 0.17, 0.17, 0.17, 0.17])


def save_ct_mesh_figure(directory, source_scan, restored_scan, usd_records, unit_note):
    """Cut reread USD triangles in CT index space; draw contours on reread CT data."""
    source_ijk = source_scan.values.transpose([source_scan.array_axes.index(c) for c in "ijk"])
    restored_ijk = restored_scan.values.transpose([restored_scan.array_axes.index(c) for c in "ijk"])
    ras_mm = restored_scan.ijk_to_ras_m.copy()
    ras_mm[:3, :] *= 1000
    world_to_ijk = np.linalg.inv(ras_mm)
    liver_center = usd_records["liver"]["display_mesh"].center_mass
    center_index = nib.affines.apply_affine(world_to_ijk, liver_center)
    indices = np.clip(np.rint(center_index).astype(int), 0, np.asarray(restored_ijk.shape) - 1)
    spacing = np.linalg.norm(ras_mm[:3, :3], axis=0)
    aspects = slice_aspects(spacing)
    limits = grayscale_limits(intensity_sample(source_ijk))
    source_slices = orthogonal_slices(source_ijk, indices)
    restored_slices = orthogonal_slices(restored_ijk, indices)
    figure, axes = plt.subplots(2, 3, figsize=(15, 11), layout="constrained")
    contour_rows = []
    for plane, fixed_axis, horizontal_axis, vertical_axis in [(0, 2, 0, 1), (1, 1, 0, 2), (2, 0, 1, 2)]:
        for row, slices in [(0, source_slices), (1, restored_slices)]:
            axis = axes[row, plane]
            axis.imshow(slices[plane], cmap="gray", origin="lower", interpolation="nearest",
                        vmin=limits[0], vmax=limits[1], aspect=aspects[plane])
            axis.set_xlabel("ijk"[horizontal_axis] + " voxel index")
            axis.set_ylabel("ijk"[vertical_axis] + " voxel index")
        axes[0, plane].set_title(slice_titles(indices)[plane])
        for name, record in usd_records.items():
            mesh = record["display_mesh"]
            index_mesh = trimesh.Trimesh(
                vertices=nib.affines.apply_affine(world_to_ijk, mesh.vertices),
                faces=mesh.faces, process=False,
            )
            normal = np.eye(3)[fixed_axis]
            origin = np.zeros(3)
            origin[fixed_axis] = indices[fixed_axis]
            segments = trimesh.intersections.mesh_plane(index_mesh, normal, origin)
            contour_rows.append([name, ["Axial", "Coronal", "Sagittal"][plane],
                                 "ijk"[fixed_axis], int(indices[fixed_axis]), len(segments)])
            if len(segments):
                lines = segments[:, :, [horizontal_axis, vertical_axis]]
                axes[1, plane].add_collection(LineCollection(lines, colors=record["color"], linewidths=1.1))
        axes[1, plane].set_xlim(axes[0, plane].get_xlim())
        axes[1, plane].set_ylim(axes[0, plane].get_ylim())
    axes[0, 0].set_ylabel("Input CT\nj voxel index")
    axes[1, 0].set_ylabel("Bundle CT + USD contours\nj voxel index")
    figure.suptitle("Check CT and anatomy after reloading the Patient Bundle\n" + unit_note, fontsize=13)
    figure.legend(handles=[Patch(facecolor=record["color"], label=name.replace("_", " "))
                           for name, record in usd_records.items()],
                   loc="outside lower center", ncol=5, frameon=False)
    save_svg(figure, directory / "ct_mesh_alignment.svg", "Source CT and bundle CT with reread USD mesh contours")
    save_table(directory, "ct_contour_planes", "Which planes intersect which organ meshes?",
               ["Organ", "Plane", "Fixed index axis", "Slice index", "Intersection segments"], contour_rows,
               "Contours are intersections of the actual bundle USD triangles with CT-index planes. An organ need not appear in every selected plane; these planes pass near the liver volume centroid.")
    return figure
