# Learning outputs

Every learning step saves its figures and numerical tables here. The scripts are
written in English and are run manually by the learner. No output data have been
generated just by creating this directory.

## Generate the outputs

Run these commands from the project root in the activated `isaac` environment:

```bat
python scripts\01_inspect_patient.py
python scripts\02_view_ct_slices.py
python scripts\03_view_segmentation.py --organ liver
python scripts\04_measure_organs.py --assume-unit mm
python scripts\05_reconstruct_liver.py --assume-unit mm
python scripts\06_process_liver_mesh.py
python scripts\07_build_organ_scene.py --assume-unit mm
python scripts\08_export_patient_usd.py
python scripts\09_export_patient_bundle.py --assume-unit mm
python scripts\10_launch_patient_viewer.py
python scripts\11_explore_organ_measurements.py
python scripts\12_customize_organ_appearance.py
python app.py
python scripts\14_finalize_project.py --review
```

Close each viewer window to return to the terminal. Optionally add `--no-show` to
steps 02 through 12 to save outputs without opening a window. Run step 03 again with
`--organ heart` to create a separate heart directory.

## Output map and recommended reading order

| Directory | Figures and tables | Learning question |
|---|---|---|
| `01_metadata/` | `metadata.svg` + CSV | What do image shape, spacing, orientation, and data type mean? |
| `01_metadata/` | `affine_matrix.svg` + CSV | How does an array index become a world coordinate? |
| `01_metadata/` | `coordinate_examples.svg` + CSV | What changes when we move one voxel along each axis? |
| `02_ct_slices/` | `ct_slices.svg` | What do axial, coronal, and sagittal sections show? |
| `02_ct_slices/` | `slice_selection.svg` + CSV | Which axis is fixed, and why is the extracted array transposed? |
| `02_ct_slices/` | `intensity_histogram.svg`, `histogram_bins.csv` | How are voxel intensities distributed in a regular subsample? |
| `02_ct_slices/` | `intensity_statistics.svg` + CSV | Why do the views share these black and white limits? |
| `03_segmentation/<organ>/` | `alignment_checks.svg` + CSV | Is it valid to place this mask on this CT grid? |
| `03_segmentation/<organ>/` | `ct_mask_overlay_comparison.svg` | What is the difference between the CT, mask, and overlay? |
| `03_segmentation/<organ>/` | `segmentation_overlay.svg` | Where does the selected organ lie in three planes? |
| `03_segmentation/<organ>/` | `slice_selection.svg` + CSV | Which sections through the organ were selected? |
| `03_segmentation/<organ>/` | `mask_voxels_by_slice.svg` + CSV | How does organ cross-section size change with slice index? |
| `03_segmentation/<organ>/` | `mask_statistics.svg` + CSV | How many voxels are labeled, and which index ranges contain them? |
| `04_organ_volumes/<unit-mode>/` | `unit_policy.svg` + CSV | Which unit is declared, and which unit is only assumed? |
| `04_organ_volumes/<unit-mode>/` | `alignment_checks.svg` + CSV | Do all selected masks share the CT grid and contain only binary values? |
| `04_organ_volumes/<unit-mode>/` | `organ_summary.svg` + CSV | How do the supplied organ masks compare in count and volume? |
| `04_organ_volumes/<unit-mode>/` | `volume_calculation.svg` + CSV | How does count x voxel volume become milliliters? |
| `04_organ_volumes/<unit-mode>/` | `organ_comparison.svg` | How do the selected mask sizes compare visually? |
| `05_liver_reconstruction/<unit-mode>/` | `reconstruction_steps.svg` + CSV | How do cropping, padding, interpolation, and the affine create a surface? |
| `05_liver_reconstruction/<unit-mode>/` | `boundary_interpolation.svg`, `boundary_crossings.svg` + CSV | Why do surface vertices lie between voxel centers? |
| `05_liver_reconstruction/<unit-mode>/` | `liver_3d_views.svg` | What does the baseline liver surface look like from three viewpoints? |
| `05_liver_reconstruction/<unit-mode>/` | `mesh_patch.svg`, `vertex_coordinates.svg`, `triangle_indices.svg` + CSV tables | How do positions and vertex indices define a triangle mesh? |
| `05_liver_reconstruction/<unit-mode>/` | `mesh_statistics.svg`, `volume_comparison.svg` + CSV | Is the surface closed, and how does its enclosed volume compare with the voxel mask? |
| `05_liver_reconstruction/<unit-mode>/` | `liver.obj`, `liver.vtp` | Full mesh geometry in the patient RAS frame, expressed in mm. |
| `06_mesh_processing/assumed_mm/` | `processing_parameters.svg` + CSV | Which settings move vertices and which settings remove triangles? |
| `06_mesh_processing/assumed_mm/` | `processing_comparison.svg` | What changes in identical full views and wireframe close-ups? |
| `06_mesh_processing/assumed_mm/` | `processing_summary.svg`, `processing_tradeoffs.svg` + summary CSV | How do complexity, volume, and area change? |
| `06_mesh_processing/assumed_mm/` | `topology_checks.svg`, `component_statistics.svg` + CSV | Are closure and connected-shell indicators retained? |
| `06_mesh_processing/assumed_mm/` | `surface_distance_maps.svg`, `surface_distances.svg` + CSV | Where does the processed surface depart from the baseline? |
| `06_mesh_processing/assumed_mm/` | One OBJ and VTP per variant | Full processed geometry; the VTP also stores vertex-to-baseline distances. |
| `07_multi_organ_scene/assumed_mm/` | `liver_representation_review.svg` + CSV | Why is the 50% processed liver used for display while the baseline is retained? |
| `07_multi_organ_scene/assumed_mm/` | `patient_scene_views.svg`, `organ_gallery.svg` | How do five organs fit together in one patient coordinate frame? |
| `07_multi_organ_scene/assumed_mm/` | `alignment_checks.svg`, `voxel_surface_volumes.svg` + CSV | Do all organ masks share the CT grid, and do their fresh voxel counts match step 04? |
| `07_multi_organ_scene/assumed_mm/` | `organ_summary.svg`, `organ_positions.svg`, `asset_roles.svg` + CSV | Which geometry is displayed, which is measured, and where is each organ located? |
| `07_multi_organ_scene/assumed_mm/` | `scene_manifest.json`, `meshes/*.obj`, `meshes/*.vtp` | Named baseline and display assets with an explicit patient frame and unit policy. |
| `08_patient_digital_twin_usd/assumed_mm/` | `patient_twin_pipeline.svg`, `pdt_object_model.svg`, `anatomy_catalog.svg` + CSV tables | How do SimpleImporter, AnatomyCollection, AnatomicalStructure, and HumanBody organize these meshes? |
| `08_patient_digital_twin_usd/assumed_mm/` | `units_and_frames.svg`, `coordinate_examples.svg` + CSV | How are patient mm coordinates converted to the framework's meter convention? |
| `08_patient_digital_twin_usd/assumed_mm/` | `visibility_demo.svg` + CSV | How can a structure be hidden without deleting its stored mesh? |
| `08_patient_digital_twin_usd/assumed_mm/` | `patient_baseline.usda/.usdc`, `patient_display.usda/.usdc` | Real USD geometry and material assets, exported by HumanBody. |
| `08_patient_digital_twin_usd/assumed_mm/` | `usd_scene_tree.svg`, `usd_stage_metadata.svg`, `usd_file_sizes.svg` + CSV | What prims, units, materials, and encodings were actually written? |
| `08_patient_digital_twin_usd/assumed_mm/` | `pdt_import_checks.svg`, `usd_roundtrip_baseline.svg`, `usd_roundtrip_display.svg` + CSV | Does geometry survive the import and both USD encodings within numerical tolerance? |
| `08_patient_digital_twin_usd/assumed_mm/` | `usd_readback_comparison.svg`, `export_summary.json`, `inputs_meters/` | Compare source with reread USD geometry and retain the actual converted import files. |
| `09_patient_bundle/assumed_mm/run_###/` | `patient_bundle/` | Official CT-plus-anatomy bundle with patient manifest, anatomy USD, native CT array, and scan sidecar. |
| `09_patient_bundle/assumed_mm/run_###/` | `bundle_file_map.svg`, `ct_array_and_metadata.svg`, `ct_index_examples.svg`, `scan_affines.svg` + CSV | Understand native arrays, body API views, physical affines, and the artifact structure. |
| `09_patient_bundle/assumed_mm/run_###/` | `bundle_units_and_registration.svg`, `bundle_roundtrip_checks.svg`, `anatomy_usd_checks.svg` + CSV | Verify the native-mm USD convention, complete CT values, hashes, and anatomy geometry. |
| `09_patient_bundle/assumed_mm/run_###/` | `ct_mesh_alignment.svg`, `ct_contour_planes.svg` + CSV | Check reread CT against contours cut from the actual bundle USD meshes. |
| `10_patient_viewer/run_###/` | `viewer_data_flow.svg`, `bundle_load_checks.svg` + CSV | How can a standalone bundle supply both CT views and a physical anatomy scene? |
| `10_patient_viewer/run_###/` | `controls_and_experiments.svg`, `organ_controls.svg`, `cursor_coordinate_examples.svg` + CSV | Learn shared IJK indices, physical cursor coordinates, display settings, and organ toggles. |
| `10_patient_viewer/run_###/` | `snapshot_001_initial.svg`, `snapshot_###_manual.svg` | Initial four-view render and any additional views explicitly saved with F9. |
| `10_patient_viewer/run_###/` | `snapshot_*_state.svg/.csv/.json`, `session_final_state.svg/.csv/.json`, `interaction_events.csv`, `session_summary.svg/.csv` | Relate each saved view to exact display parameters and review the session after closing the viewer. |
| `11_organ_measurements/run_###/` | `whole_organ_measurements.svg/.csv/.json`, `measurement_definitions.svg/.csv` | Measure complete Bundle surfaces: volume, total area and RAS bounding-box extents. |
| `11_organ_measurements/run_###/` | `centroid_to_ct_cursor.svg/.csv`, `selection_controls.svg/.csv` | Select organs by name or 3D picking and locate their volume centroids in CT index space. |
| `11_organ_measurements/run_###/` | `snapshot_*.svg`, `snapshot_*_state.svg/.csv/.json`, `session_final_state.svg/.csv/.json` | Save selected organs, whole-mesh measurements, and linked CT views alongside exact display state. |
| `12_organ_appearance/run_###/` | `appearance_controls.svg/.csv`, `appearance_scope.svg/.csv`, `keyboard_palette.svg/.csv` | Learn independent color, 3D opacity and visibility, and separate display presets from patient data. |
| `12_organ_appearance/run_###/` | `appearance_initial.json`, `appearance_###.json`, `appearance_final.json` + SVG/CSV tables | Reuse explicitly saved appearance presets with F11 or --appearance; any six-digit hex color is supported in JSON. |
| `12_organ_appearance/run_###/` | `display_geometry_checks.svg/.csv`, `snapshot_*.svg`, state SVG/CSV/JSON, session records | Compare whole-mesh geometry hashes and measurements before/after display editing, with all per-organ appearance values in each snapshot state. |
| `13_application/run_###/` | All linked-view, measurement, appearance and session records; `application_session.json` | Unified app.py entry point with resolved configuration, Bundle content identity, runtime versions and explicit completion state. |
| `14_final_acceptance/run_###/` | `acceptance_summary.svg/.csv/.json`, `automatic_checks.svg/.csv`, `interaction_evidence.svg/.csv`, `manual_review.svg/.csv/.json` | Separate automatic correctness, recorded feature use and actual human observations; missing evidence stays pending. |
| `14_final_acceptance/run_###/` | `project_pipeline.svg`, `project_scope.svg/.csv`, measurement tables | Summarize the implemented path and first-version limits using the checked input. |
| `14_final_acceptance/run_###/` | `environment_versions.svg/.csv`, `source_code_hashes.svg/.csv`, `core_tests.txt`, `pip_check.txt`, `acceptance_preset_roundtrip.json` | Retain reproducibility records, regression diagnostics and a real display-preset disk roundtrip. |

Each generated step directory also receives an English `README.md` with the
command, interpretation notes, source credit, and a file list. CSV files can be
opened in Excel; SVG versions of summary tables can be inserted directly into a
PowerPoint presentation. Raw histogram bins and full per-slice counts are kept in
CSV because they are more useful as searchable numeric tables than as long images.

## SVG export policy

- SVG is the only exported image format. No standalone PNG, JPG, or PDF is saved.
- Text is converted to vector paths to prevent missing-font substitutions. It is
  therefore not editable as ordinary text in PowerPoint; edit the script to change it.
- CT slices are inherently pixel data and are embedded inside each SVG. Outlined
  labels, plot lines, and table borders remain vector elements.
- Full 3D surface overview renders are also embedded inside SVG files, preserving
  all mesh triangles while keeping slide files manageable. Small triangle-patch
  diagrams remain vector. OBJ and VTP files are geometry outputs, not image files.
- Figures use a white background. Mask overlays are preblended into their CT pixels
  rather than relying on several transparent image layers.
- The exporter parses each SVG and checks for external file references, live text,
  scripts, filters, and foreign objects. These are structural portability checks,
  not a test in PowerPoint itself.
- To inspect in PowerPoint, use **Insert > Pictures > This Device**, then select the
  SVG. First confirm that a CT panel and a table both appear correctly in your version.
- Microsoft's SVG insertion guide:
  <https://support.microsoft.com/en-us/office/graphics-visuals/edit-svg-images-in-microsoft-365>
- Matplotlib's SVG configuration reference:
  <https://matplotlib.org/stable/users/explain/customizing.html>

## Interpretation and reproducibility

- The metadata step reads the stored orientation. Viewer steps use the closest RAS
  orientation, with zero-based array indices on the displayed axes. They do not
  resample the original image.
- Unknown spatial units remain unknown in the original files. Steps 01 to 03
  withhold physical-volume estimates when units are unspecified. Step 04 can
  explicitly adopt a unit with `--assume-unit mm`, following the NVIDIA NIfTI
  importer convention. Those results are labeled as conditional on the assumption
  and stored under `04_organ_volumes/assumed_mm/`. Omitting the option retains
  counts only under `unknown_units/`. Declared header units take precedence.
- CT values are used as read by NiBabel; storage type alone does not verify HU calibration.
- Histograms use every fourth voxel along each axis, not every voxel. Mask voxel
  counts and slice profiles use the entire binary mask.
- Rerunning steps 01 through 08 replaces their named files for the same organ.
  Other step and organ directories remain separate. Step 09 instead creates a new
  numbered run directory each time, preserving earlier bundles and learning records.
  Steps 10 through 13 also create a new run directory for every viewer session.
  Step 14 creates a new final-acceptance report directory each time.
- Step 10 reads only the saved Bundle, displays native IJK planes without resampling,
  and derives contours from the USD triangles. Its native-axis display is not a
  clinical radiological left/right convention. All 3D coordinates use patient RAS mm.
- New learning scripts should use `scripts/learning_outputs.py` to save a useful
  result figure, its supporting numerical tables, and interpretation notes before
  opening an interactive viewer.

## Data attribution

TotalSegmentator small dataset v2.0.1, subject `s0011`.
Creator: Jakob Wasserthal, University Hospital Basel. License: CC BY 4.0.
Source: <https://zenodo.org/records/10047263>.
The source repository includes this attribution in the sample's `provenance.json`.
