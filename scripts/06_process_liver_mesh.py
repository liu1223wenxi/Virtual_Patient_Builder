"""Compare baseline, smoothing, and topology-preserving simplification of the liver."""

import argparse

from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import matplotlib.pyplot as plt
import numpy as np

from learning_outputs import (
    PROJECT_ROOT, configure_figures, output_directory, save_svg, save_table, write_notes,
)
from mesh_processing import (
    distance_summary, read_baseline, shell_statistics, simplify_mesh, smooth_mesh,
    vertex_distances,
)
from mesh_viewer import MeshViewer
from surface_reconstruction import topology_statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=20,
                        help="Windowed-sinc polynomial degree (default: 20).")
    parser.add_argument("--pass-band", type=float, default=0.1,
                        help="Smoothing pass band; smaller generally means stronger smoothing (default: 0.1).")
    parser.add_argument("--no-show", action="store_true", help="Save outputs without opening the interactive comparison.")
    args = parser.parse_args()
    if not 2 <= args.iterations <= 1000:
        parser.error("Use an iteration count between 2 and 1000.")
    if not 0 < args.pass_band <= 2:
        parser.error("Use a pass band greater than 0 and at most 2.")
    configure_figures()
    source = PROJECT_ROOT / "outputs" / "05_liver_reconstruction" / "assumed_mm" / "liver.vtp"
    baseline, unit_note = read_baseline(source)
    directory = output_directory("06_mesh_processing", "assumed_mm")
    baseline_quality = topology_statistics(baseline)
    if not baseline_quality["valid_volume"]:
        raise ValueError("The step 05 reference must pass the closed-surface volume checks.")

    print("Smoothing the existing step 05 mesh...")
    smoothed = smooth_mesh(baseline, args.iterations, args.pass_band)
    variants = [
        {"name": "baseline", "label": "Baseline", "mesh": baseline, "target": 0.0},
        {"name": "smoothed", "label": "Smoothed", "mesh": smoothed, "target": 0.0},
    ]
    for target in [0.5, 0.8]:
        print(f"Simplifying the smoothed mesh: target removal {100 * target:.0f}%...")
        variants.append({"name": f"smoothed_reduced_{int(100 * target)}pct",
                         "label": f"Smoothed + remove {100 * target:.0f}%",
                         "mesh": simplify_mesh(smoothed, target), "target": target})

    parameter_rows = [
        ["Source", str(source.relative_to(PROJECT_ROOT)), "The exported baseline is read; step 05 outputs are not rewritten."],
        ["Coordinate frame and units", "Patient RAS, mm", unit_note],
        ["Smoother", "vtkWindowedSincPolyDataFilter", "Moves existing vertices to attenuate high-frequency surface variation."],
        ["Smoothing iterations", args.iterations, "Polynomial degree controlling filter approximation; not a physical accuracy setting."],
        ["Smoothing pass band", args.pass_band, "Lower values generally apply stronger smoothing; compare the measured shape changes."],
        ["Smoothing constraints", "Boundary/feature/nonmanifold smoothing off; normalize coordinates on", "Normalization is reversed by VTK, retaining the original patient coordinate frame."],
        ["Simplifier", "vtkDecimatePro", "Both simplifications start independently from the same smoothed mesh."],
        ["Target triangle removal", "50% and 80%", "Target reduction is a removal fraction, not a remaining fraction. Actual removal is measured."],
        ["Simplification constraints", "Preserve topology on; splitting off; boundary vertex deletion off", "Topology constraints can prevent a requested reduction from being reached."],
        ["Surface displacement samples", "Both vertex-to-triangle directions", "Processed vertices to baseline surface, and baseline vertices to processed surface."],
        ["Distance interpretation", "Unsigned distances in mm", "Vertex sampling is not an exact continuous Hausdorff distance or an area-weighted statistic."],
        ["Component handling", "Retain all shells; no orientation repairs or hole filling", "Small inward-oriented shells may bound cavities and must not be silently treated as debris."],
    ]
    save_table(directory, "processing_parameters", "Step 06: understand the processing experiment",
               ["Setting", "Value", "Meaning"], parameter_rows, unit_note,
               widths=[0.23, 0.31, 0.46])

    summary_rows, topology_rows, component_rows, distance_rows = [], [], [], []
    baseline_shells = shell_statistics(baseline)

    def signature(quality, shells):
        return (quality["connected_face_components"], quality["euler_number"],
                sum(row["signed_volume_ml"] is not None and row["signed_volume_ml"] > 0 for row in shells),
                sum(row["signed_volume_ml"] is not None and row["signed_volume_ml"] < 0 for row in shells))

    baseline_signature = signature(baseline_quality, baseline_shells)
    base_volume = float(baseline.volume)
    for number, variant in enumerate(variants):
        mesh = variant["mesh"]
        quality = topology_statistics(mesh)
        shells = shell_statistics(mesh)
        indicators_match = signature(quality, shells) == baseline_signature
        variant["quality"] = quality
        variant["volume_change"] = (100 * (float(mesh.volume) / base_volume - 1)
                                     if quality["valid_volume"] else np.nan)
        variant["area_change"] = 100 * (float(mesh.area) / float(baseline.area) - 1)
        variant["actual_removal"] = 100 * (1 - len(mesh.faces) / len(baseline.faces))
        print("Measuring:", variant["label"])
        if number == 0:
            forward = np.zeros(len(mesh.vertices))
            reverse = forward.copy()
        else:
            forward, reverse = vertex_distances(mesh, baseline)
        variant["distances"] = forward
        variant["max_distance"] = max(float(forward.max()), float(reverse.max()))
        summary_rows.append([
            variant["label"], len(mesh.vertices), len(mesh.faces),
            f"{variant['actual_removal']:.3f}",
            f"{float(mesh.volume) / 1000:.6f}" if quality["valid_volume"] else "Withheld",
            f"{variant['volume_change']:+.5f}" if quality["valid_volume"] else "Withheld",
            f"{float(mesh.area):.3f}", f"{variant['area_change']:+.3f}",
        ])
        topology_rows.append([
            variant["label"], quality["boundary_edges"], quality["nonmanifold_edges"],
            quality["connected_face_components"], quality["euler_number"],
            quality["valid_volume"], "MATCH" if indicators_match else "CHANGED",
        ])
        for rank, shell in enumerate(shells, start=1):
            signed = shell["signed_volume_ml"]
            component_rows.append([variant["label"], rank, shell["faces"], shell["euler"],
                                   shell["watertight"], f"{signed:+.9f}" if signed is not None else "Withheld"])
        for direction, values in [("Processed vertices -> baseline triangles", forward),
                                   ("Baseline vertices -> processed triangles", reverse)]:
            n, mean, rms, p95, maximum = distance_summary(values)
            distance_rows.append([variant["label"], direction, n, *[f"{x:.6f}" for x in [mean, rms, p95, maximum]]])

        viewer = MeshViewer(mesh, unit_note)
        try:
            obj_path = directory / f"{variant['name']}.obj"
            mesh.export(str(obj_path), file_type="obj")
            text = obj_path.read_text(encoding="utf-8")
            obj_path.write_text("# Frame: RAS; coordinates in mm. " + unit_note + "\n" + text, encoding="utf-8")
            # VTP also preserves per-vertex unsigned distances for future inspection.
            viewer.color_by_distance(forward, (0, max(variant["max_distance"], 1e-6)))
            viewer.export_vtp(directory / f"{variant['name']}.vtp")
        finally:
            viewer.close()

    save_table(directory, "processing_summary", "Compare geometry size, volume, and area",
               ["Variant", "Vertices", "Triangles", "Removed (%)", "Volume (mL)", "Volume change (%)", "Area (mm^2)", "Area change (%)"],
               summary_rows, "Changes are measured against the baseline triangle mesh, not the voxel-mask volume. " + unit_note,
               widths=[0.24, 0.09, 0.10, 0.10, 0.13, 0.12, 0.12, 0.10])
    save_table(directory, "topology_checks", "Check closure and topology indicators after processing",
               ["Variant", "Boundary edges", "Nonmanifold edges", "Face components", "Euler V-E+F", "Volume valid", "Indicators vs baseline"],
               topology_rows,
               "Indicators compare component count, Euler number, and signs of closed-shell volumes. Matching indicators do not rule out self-intersection or prove anatomical correctness.",
               widths=[0.25, 0.11, 0.13, 0.12, 0.12, 0.10, 0.17])
    save_table(directory, "component_statistics", "Inspect all connected surface shells",
               ["Variant", "Size rank", "Triangles", "Euler V-E+F", "Watertight", "Signed volume (mL)"],
               component_rows,
               "Ranks are local to each variant, ordered by triangle count. Negative signed shell volume describes orientation, and may correspond to a cavity boundary; it is not a negative organ size. " + unit_note,
               widths=[0.28, 0.10, 0.13, 0.13, 0.13, 0.23])
    save_table(directory, "surface_distances", "Measure shape changes in both directions",
               ["Variant", "Sample direction", "Vertices sampled", "Mean (mm)", "RMS (mm)", "P95 (mm)", "Max (mm)"],
               distance_rows,
               "Distances use triangle interiors, not just nearest vertices. Statistics are unweighted vertex samples; the maximum is not an exact continuous-surface Hausdorff distance. " + unit_note,
               widths=[0.23, 0.27, 0.10, 0.10, 0.10, 0.10, 0.10])

    # Fix the camera center and scale to the baseline for all four variants.
    center = baseline.bounds.mean(axis=0)
    radius = float(np.linalg.norm(baseline.extents) / 2)
    anterior_target = center + np.array([0, baseline.extents[1] / 2, 0])
    focus = baseline.vertices[np.linalg.norm(baseline.vertices - anterior_target, axis=1).argmin()]
    zoom_scale = float(min(baseline.extents) * 0.12)
    maximum_color = max(max(float(v["distances"].max()) for v in variants[1:]), 1e-6)
    comparison, axes = plt.subplots(2, 4, figsize=(17, 9), layout="constrained")
    heatmap, heat_axes = plt.subplots(1, 3, figsize=(15, 5.5), layout="constrained")
    for number, variant in enumerate(variants):
        viewer = MeshViewer(variant["mesh"], unit_note)
        try:
            viewer.center, viewer.radius = center.copy(), radius
            axes[0, number].imshow(viewer.snapshot((1, 1, 0.7), (0, 0, 1)))
            axes[0, number].set_title(variant["label"], fontsize=11)
            viewer.center, viewer.radius = focus.copy(), zoom_scale / 1.05
            viewer.actor.GetProperty().SetRepresentationToWireframe()
            viewer.actor.GetProperty().BackfaceCullingOn()
            axes[1, number].imshow(viewer.snapshot((0, 1, 0), (0, 0, 1)))
            axes[1, number].set_xlabel(f"{len(variant['mesh'].faces):,} triangles", fontsize=10)
            if number:
                viewer.actor.GetProperty().SetRepresentationToSurface()
                viewer.actor.GetProperty().BackfaceCullingOff()
                viewer.center, viewer.radius = center.copy(), radius
                viewer.color_by_distance(variant["distances"], (0, maximum_color))
                heat_axes[number - 1].imshow(viewer.snapshot((1, 1, 0.7), (0, 0, 1)))
                heat_axes[number - 1].set_title(variant["label"], fontsize=11)
        finally:
            viewer.close()
    for axis in list(axes.ravel()) + list(heat_axes):
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
    comparison.suptitle("Same camera and scale: surface overview and anterior wireframe close-up\n" + unit_note,
                         fontsize=13)
    axes[0, 0].set_ylabel("Oblique surface view", fontsize=11)
    axes[1, 0].set_ylabel(f"Common wireframe close-up\nView height: {2 * zoom_scale:.2f} mm", fontsize=10)
    save_svg(comparison, directory / "processing_comparison.svg", "Four liver mesh variants with a common camera")
    plt.close(comparison)
    heatmap.colorbar(ScalarMappable(norm=Normalize(0, maximum_color), cmap=colormaps["viridis"]),
                     ax=list(heat_axes), location="bottom", shrink=0.75,
                     label="Processed vertex to baseline surface distance (mm); shared color scale")
    heatmap.suptitle("Where does processing move the surface?\n" + unit_note, fontsize=13)
    save_svg(heatmap, directory / "surface_distance_maps.svg", "Unsigned surface displacement maps")
    plt.close(heatmap)

    tradeoffs, trade_axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
    colors = ["#6e8391", "#28658c", "#429c8b", "#ef694c"]
    labels = [v["label"] for v in variants]
    for axis, values, title, unit, digits in [
        (trade_axes[0], [len(v["mesh"].faces) for v in variants], "Rendering complexity", "Triangle count", 0),
        (trade_axes[1], [v["volume_change"] for v in variants], "Enclosed volume change", "% vs baseline mesh", 4),
        (trade_axes[2], [v["area_change"] for v in variants], "Surface area change", "% vs baseline mesh", 3),
    ]:
        plotted_values = [value if np.isfinite(value) else 0 for value in values]
        bars = axis.barh(labels, plotted_values, color=colors)
        axis.invert_yaxis()
        axis.axvline(0, color="#526775", linewidth=0.7)
        axis.margins(x=0.30)
        axis.bar_label(bars, labels=[f"{value:,.{digits}f}" if np.isfinite(value) else "Withheld" for value in values],
                       padding=4, fontsize=9)
        axis.set_title(title)
        axis.set_xlabel(unit)
    tradeoffs.suptitle("Fewer triangles and a smoother surface can change geometric measurements", fontsize=14)
    save_svg(tradeoffs, directory / "processing_tradeoffs.svg", "Mesh complexity and geometric changes")
    plt.close(tradeoffs)

    command = f"python scripts\\06_process_liver_mesh.py --iterations {args.iterations} --pass-band {args.pass_band}"
    write_notes(directory, "Step 06: smoothing and simplification comparison", command, [
        "Start with processing_comparison.svg. The top row uses one shared oblique camera; "
        "the bottom row uses one shared anterior wireframe close-up. Models are not rescaled "
        "individually, and all exported coordinates remain in the patient RAS frame. " + unit_note,
        "Read processing_parameters.svg to distinguish vertex smoothing from triangle removal. "
        "Windowed-sinc smoothing changes vertex positions. Both decimation targets are applied "
        "independently to the same smoothed mesh. Targets are requested removals, not guaranteed results.",
        "processing_summary.svg and processing_tradeoffs.svg compare actual triangle counts, "
        "volume changes, and area changes against the baseline triangle mesh. Mask volume is not "
        "the reference in this experiment. Invalid mesh volume calculations are withheld.",
        "Read component_statistics.svg with topology_checks.svg. The source has multiple "
        "connected shells, including inward-oriented small shells. Such orientations are "
        "consistent with cavity boundaries. No shell is manually deleted or independently "
        "flipped outward, and no holes are filled. Shell ranks do not track identities across variants.",
        "surface_distance_maps.svg uses one color scale for every processed variant, with "
        "lighting disabled so colors match the colorbar. It shows distances at processed vertices "
        "to baseline triangles, interpolated for rendering. It does not visualize the reverse direction "
        "or reveal hidden interior shells; read surface_distances.svg for both directed statistics.",
        "The distance statistics are unsigned, unweighted vertex samples to the other triangle "
        "surface, not nearest-vertex distances. A sampled maximum is not the exact continuous "
        "Hausdorff distance. Good volume agreement alone does not establish local shape agreement.",
        "Each variant has an OBJ and VTP. The VTP includes DistanceToBaseline_mm at vertices. "
        "Original step 05 files are retained. No single processed variant is automatically selected as best.",
        "The interactive viewer starts with the baseline. Keys F1, F2, F3, F4 switch between "
        "the four variants while retaining the camera. Use w for wireframe, s for surface, "
        "left drag to rotate, middle drag to pan, and the wheel to zoom. --no-show skips this window.",
        "VTK method references:\n\n"
        "https://vtk.org/doc/nightly/html/classvtkWindowedSincPolyDataFilter.html\n\n"
        "https://vtk.org/doc/nightly/html/classvtkDecimatePro.html\n\n"
        "https://vtk.org/doc/nightly/html/classvtkDistancePolyDataFilter.html",
    ])
    for variant in variants:
        volume_text = (f"{variant['volume_change']:+.5f}%" if np.isfinite(variant["volume_change"]) else "withheld")
        print(f"{variant['label']}: {len(variant['mesh'].faces):,} triangles; "
              f"removed {variant['actual_removal']:.2f}%; volume change {volume_text}; "
              f"bidirectional vertex-sampled max distance {variant['max_distance']:.6f} mm")
    if not args.no_show:
        viewer = MeshViewer(baseline, unit_note)
        try:
            viewer.show(variants=[(variant["label"], variant["mesh"]) for variant in variants])
        finally:
            viewer.close()


if __name__ == "__main__":
    main()
