"""Extract a baseline mask surface without smoothing, decimation, or recentering."""

from dataclasses import dataclass

import nibabel as nib
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import marching_cubes
import trimesh


@dataclass
class Reconstruction:
    mesh: trimesh.Trimesh
    vertices_padded: np.ndarray
    vertices_ijk: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    padded_shape: tuple
    voxel_count: int
    voxel_volume_mm3: float
    global_winding_reversed: bool
    original_signed_volume: float


def reconstruct_binary_mask(mask, affine_mm):
    """March in voxel-index space, restore the crop offset, then apply the affine once."""
    mask = np.asarray(mask)
    if mask.ndim != 3 or not np.all(np.isin(mask, [0, 1])):
        raise ValueError("Expected a three-dimensional binary mask containing only 0 and 1.")
    mask = mask.astype(bool, copy=False)
    voxel_count = int(np.count_nonzero(mask))
    if voxel_count == 0:
        raise ValueError("The segmentation mask is empty.")
    affine_mm = np.asarray(affine_mm, dtype=float)
    if (affine_mm.shape != (4, 4) or not np.isfinite(affine_mm).all()
            or not np.allclose(affine_mm[3], [0, 0, 0, 1])):
        raise ValueError("Expected a finite 4x4 spatial affine with a homogeneous last row.")
    voxel_volume_mm3 = float(abs(np.linalg.det(affine_mm[:3, :3])))
    if voxel_volume_mm3 <= 0 or not np.isfinite(voxel_volume_mm3):
        raise ValueError("The affine must define a finite, nonzero voxel volume.")

    occupied = [np.flatnonzero(mask.any(axis=axes)) for axes in [(1, 2), (0, 2), (0, 1)]]
    lower = np.array([positions[0] for positions in occupied], dtype=int)
    upper = np.array([positions[-1] + 1 for positions in occupied], dtype=int)
    if np.any(lower == 0) or np.any(upper == mask.shape):
        raise ValueError(
            "The mask touches the original image border. This baseline script refuses "
            "to close a possibly truncated organ with artificial background padding."
        )
    cropped = mask[tuple(slice(start, stop) for start, stop in zip(lower, upper))]
    # The organ is interior to the scan, so the added zero layer represents known background.
    padded = np.pad(cropped.astype(np.uint8), 1, mode="constant", constant_values=0)
    vertices_padded, faces, _, _ = marching_cubes(
        padded, level=0.5, spacing=(1, 1, 1), gradient_direction="descent",
        step_size=1, allow_degenerate=False, method="lewiner",
    )
    vertices_ijk = vertices_padded.astype(np.float64) + lower - 1
    # Spacing, orientation, and translation all come from this one transformation.
    vertices_world = nib.affines.apply_affine(affine_mm, vertices_ijk)
    mesh = trimesh.Trimesh(vertices=vertices_world, faces=faces, process=False)
    original_signed_volume = float(mesh.volume)
    reverse = bool(mesh.is_watertight and mesh.is_winding_consistent and original_signed_volume < 0)
    if reverse:
        # Flip every face together, preserving relative orientations of cavity boundaries.
        mesh.invert()
    return Reconstruction(mesh, vertices_padded, vertices_ijk, lower, upper,
                           padded.shape, voxel_count, voxel_volume_mm3,
                           reverse, original_signed_volume)


def topology_statistics(mesh):
    edge_uses = np.bincount(mesh.edges_unique_inverse, minlength=len(mesh.edges_unique))
    adjacency = mesh.face_adjacency
    graph = coo_matrix((np.ones(len(adjacency), dtype=np.uint8),
                        (adjacency[:, 0], adjacency[:, 1])),
                       shape=(len(mesh.faces), len(mesh.faces))).tocsr()
    component_count, _ = connected_components(graph, directed=False)
    return {
        "vertices": len(mesh.vertices), "triangles": len(mesh.faces),
        "unique_edges": len(mesh.edges_unique),
        "boundary_edges": int(np.count_nonzero(edge_uses == 1)),
        "nonmanifold_edges": int(np.count_nonzero(edge_uses > 2)),
        "connected_face_components": int(component_count),
        "euler_number": int(mesh.euler_number),
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "valid_volume": bool(mesh.is_volume),
    }
