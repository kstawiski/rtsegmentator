# Target construction from the command line

`build_targets.py` constructs separate target and derived masks on one DICOM series. It exports nonempty structures through the checked RTSTRUCT converter. Read each structure’s outcome in `target_result.json` to see which inputs contributed and which structures were omitted. A successful command can produce only a subset of the requested structures.

All examples are synthetic. They contain no clinical rules or recommended margins.

## Command line

```bash
python build_targets.py --spec synthetic_spec.json --dicom synthetic_series \
  --model-input synthetic_model.nii.gz --masks-json synthetic_masks.json \
  --rtstruct synthetic_supplied.dcm --declarations synthetic_declarations.json \
  --output-dir synthetic_output
```

The RTSTRUCT and declarations are optional. Use a dedicated output directory. The command replaces its earlier outputs on reuse. `target_result.json` appears last: without it, the export did not finish. It writes independent NIfTI files under `masks/`, the result record and, when any structure is constructed, `targets.rtstruct.dcm` with the converter’s orientation sidecar. Overlap is retained. The converter checks saved contours against the original planes and input masks before publication.

An invalid specification, unusable source grid or foreign RTSTRUCT requested by the specification stops the command. An unsuccessful structure leaves independent structures available. An export that fails the converter’s checks is never published.

## Inputs

Use `--model-rtstruct TASK=FILE` once per task to read model contours on the acquired DICOM grid. The same reference and contour checks apply as for `--rtstruct`, which supplies only explicitly declared supplied contours. A mapped NIfTI takes precedence for the same task and ROI. A specification that asks for a structure from `total` also accepts `total_v3`, except for [three spine names](guideline-targets.md#whole-body-ct-models). `target_result.json` names the model that was used. Without NIfTI masks, omit `--model-input` and `--masks-json`. Each resolved input records `source_kind` and the file’s SHA-256.

In `synthetic_masks.json`, map each model task to ROI names and each ROI name to a NIfTI path. Relative paths start at the mapping file’s directory.

```json
{
  "synthetic_task": {
    "synthetic_seed": "synthetic_seed.nii.gz",
    "synthetic_barrier": "synthetic_barrier.nii.gz"
  }
}
```

Every mapped file must exist and contain only finite values, including files skipped during source selection. A missing file or non-finite value stops the command and reports the path. Values above zero are foreground. The model input and predictions must match the source grid up to a lossless permutation or flip. Masks use [column, row, slice] order with a RAS NIfTI affine. Patient coordinates for operations and contours come from the acquired DICOM planes in LPS millimetres.

The supplied RTSTRUCT must reference the source frame and series. Image references, including those in other ROIs, must belong to that series. ROI names, ROI numbers and contour sequence entries per ROI must be unique. A requested ROI must contain closed contours. The reader rejects points and open contours in requested ROIs. A known limit is that each requested closed contour needs exactly one source image in `ContourImageSequence`, even when the plane could be inferred. The series-level image list may be empty.

The reader projects vertices onto each acquired plane. It includes centres inside a polygon and centres on any boundary, including hole boundaries, within the [boundary tolerance](guideline-targets.md#contour-boundaries). A vertex within this tolerance of a voxel centre moves to that centre. This retains the foreground edges written by `add_roi`. On each slice, overlapping or separate `CLOSED_PLANAR` polygons form a union. Identical closed polygons count once. A hole must lie strictly inside its parent without touching its boundary. Nested holes alternate with islands. The reader rejects self-intersections and names the ROI and slice. If any polygon on the slice uses `CLOSEDPLANAR_XOR`, all interiors on that slice combine by exclusive or. Boundary centres remain foreground.

A declaration overrides all sources for its input. The optional top-level `declarations` object in the specification and the optional `--declarations` file use the same mapping. The engine combines them and rejects conflicting statuses. The [guideline planner](guideline-protocols.md) embeds its declarations in the specification. Only the caller can assign `outside_field_of_view`, `anatomically_absent`, `not_supported` or `failed`.

```json
{"synthetic_exclusion": "not_supported"}
```

The engine tries the primary source and then its alternatives in order. It uses the first nonempty mask. A mask touching any image face is `truncated_at_field_edge` and remains available. Other nonempty masks are `segmented`. If none is available, the status is `not_found`. The record identifies the selected source, the first empty source if all returned masks were empty, or null if no mask was read.

## Specification

The format is defined in `schemas/target-spec-1.0.schema.json`. This example expands a seed, removes an optional barrier and restores the seed explicitly.

```json
{
  "schema": "rtsegmentator.target-spec",
  "schema_version": "1.0",
  "declarations": {"synthetic_exclusion": "not_supported"},
  "inputs": {
    "synthetic_base": {
      "source": {"kind": "model", "task": "synthetic_task", "roi": "synthetic_seed"},
      "alternatives": [{"kind": "supplied_rtstruct", "roi": "synthetic_contour"}],
      "required": true
    },
    "synthetic_exclusion": {
      "source": {"kind": "model", "task": "synthetic_task", "roi": "synthetic_barrier"},
      "required": false
    }
  },
  "structures": [
    {
      "name": "synthetic_target",
      "dicom_type": "CTV",
      "role": "synthetic_example",
      "rule_refs": [{"source_id": "synthetic_source", "locator": "synthetic_section"}],
      "steps": [
        {"id": "synthetic_growth", "op": "expand", "inputs": ["synthetic_base"], "margin_mm": 3},
        {"id": "synthetic_edit", "op": "subtract", "inputs": ["synthetic_growth", "synthetic_exclusion"]},
        {"id": "synthetic_restore", "op": "preserve", "inputs": ["synthetic_edit", "synthetic_base"]}
      ]
    }
  ]
}
```

Input and structure names use Latin-1 without control characters. Structure names must fit the writer’s 64-character ROI name field. The guideline planner limits output names to 16 characters including alternative suffixes. Unused input entries are allowed.

The planner requests only inputs used by executed steps, clip references and exported organs. Visual references for manual rules stay in the plan.

A rule reference requires `source_id` and `locator` and can include `rule_id` and `quote`. A structure can carry `annotations` with `protocol_id`, `variant`, `alternative_of`, `parameters`, `constructibility` and `rules_not_executed`, plus `part_of_target` with the companion statuses, constructibility and planned outputs. Each omitted rule gives its `reason` and `rule_refs`. Inherited rules keep `volume`, `organ` and `anatomy` where applicable. The specification and result identify excluded operands under `dropped_operands`. The result preserves references and adds `target_part_missing` to the group warnings if a companion fails during construction.

The validator enforces graph rules beyond the JSON Schema. Input and structure names must be unique across the specification. Step IDs are local to one structure and cannot shadow global names. A step can use any named input, an earlier local step or the final mask of another structure. The engine orders structures by dependency and returns them in specification order. The last step defines the output. Every earlier step must feed a later step in the same structure. Only the final step may use preserve. The validator rejects duplicate step IDs, cycles, unknown references and forward local references.

## Operations

Supply parameters directly on the step. Distances are in patient millimetres. All radii and thicknesses are nonnegative. An offset may be signed.

| Operation | Inputs and parameters |
| --- | --- |
| `expand` | One mask and either `margin_mm` or all six of `left_mm`, `right_mm`, `anterior_mm`, `posterior_mm`, `superior_mm` and `inferior_mm`. |
| `contract` | Same parameters as expansion. Keep a foreground centre only if no background centre lies within its margin. Each directional margin erodes the named face. |
| `wall` | One mask minus its contraction by `thickness_mm`. |
| `union`, `intersection` | One or more masks. |
| `subtract` | First mask minus the union of all subsequent masks. |
| `preserve` | Final step only. Unite a nonempty edited mask with one or more named regions. An empty or missing first input stays empty. |
| `limit_extent` | Mask, then reference. Set `direction` to the side to keep and `landmark` to `centroid` or either extreme on that axis. Positive `offset_mm` moves the plane toward the kept side. The default offset is zero. |
| `split_side` | Mask, then reference. Keep `side` equal to `left` or `right` relative to the reference centroid. |
| `slicewise_hull` | Convex hull of the union of one or more masks on each acquired axial plane. Include voxel centres on the boundary. The closest anatomical axis to the plane normal must be superior–inferior. |
| `fill_holes` | One mask. Set `mode` to `slice` for each acquired plane or `3d` for the volume. Background connectivity uses shared edges in 2D and shared faces in 3D. |
| `keep_largest_component` | One mask. Keep the largest face-connected component by voxel count. Ties go to the component containing the lexicographically smallest LPS centre after rounding coordinates to 0.000001 mm. |
| `keep_components_touching` | Mask, then reference. Keep whole face-connected components that overlap or share a face with the reference. |

Expansion includes a voxel if its centre lies within the margin of at least one source voxel centre. For unequal margins, choose the radius on each patient axis according to the displacement from source to candidate. Divide each displacement by its radius. Include the candidate when the sum of the three squared ratios is at most one. A zero radius allows only zero displacement on that side.

Only background inside the image contributes to contraction. A mask touching the image border does not erode from that border, so the border alone creates no wall.

Margins and walls return `unsupported_grid` for a tilted stack, changing in-plane geometry, nonmonotonic planes or a difference greater than 0.01 mm between the largest and smallest slice gaps. A stack is tilted if any slice origin lies more than 0.01 mm from the line through the first origin along its plane normal. Accepted variations use the actual plane positions, including lateral displacement. Plane cuts use each acquired origin, orientation and pixel spacing directly. Directions are `left`, `right`, `anterior`, `posterior`, `superior` and `inferior`. Centroids average foreground voxel centres. Both clipping operations include centres on the plane.

## Results

Check each structure’s `truncated_inputs` for masks that touch an image face, including masks used through other structures. These masks remain available for construction.

A constructed mask can still need manual editing. For a partial rating, construction with omissions or a truncated input, DICOM ROI Description (3006,0028) reads `Partial: manual editing required`. The optional converter argument `--partial-rois-json` takes a file containing the list of these ROI names. A missing companion adds the incomplete target name. Derived volumes inherit incompleteness. The specification and result carry the protocol verification status. The description flags an unverified protocol, qualified distances and manual evidence after any partial marking. For a selection above a printed minimum range or below a printed maximum range, the description and the `notice` on the qualified distance identify the bound that permits it. Read `qualified_distances` and `manual_evidence` in the structure annotations for details.

The record follows `schemas/target-result-1.0.schema.json`. It carries the engine version, source series and frame UIDs, input statuses, structure roles, unchanged rule references and each step’s parameters and output voxel count. Each step’s `omitted_inputs` lists its unavailable operands in input order, including unavailable local step IDs. It is empty when all operands were available or the step was never reached. A null count means the step produced no mask. Zero means it ran and returned an empty mask. The specification digest is SHA-256 of UTF-8 JSON with sorted keys, unescaped Unicode, compact separators and no trailing newline. No timestamp or generated RTSTRUCT UID enters the record. Keep patient identifiers out of names, roles and rule references.

- `constructed` means the final mask is nonempty and all referenced inputs were available.
- `constructed_with_omissions` lists missing optional inputs and their statuses, including omissions inherited from other structures. Union and hull use available operands. Preservation requires its first operand. Subtraction skips unavailable subtrahends. Computed empty masks follow the [protocol operation table](guideline-protocols.md#steps-and-excluded-inputs).
- `not_constructed` gives the reason below. When an operation can drop an empty or failed prerequisite structure, the surviving result names it in `omissions` and carries the partial marking. A planned exclusion alone does not count as a build failure.

| Reason | Meaning |
| --- | --- |
| `missing_required_input` | A required input was unavailable. |
| `missing_reference_input` | A reference for `limit_extent`, `split_side` or `keep_components_touching`, or any operand of `intersection`, was unavailable. |
| `unsupported_grid` | The grid cannot support the requested operation. |
| `empty_result` | The final step yielded no mask or no foreground voxels. |
| `reference_excluded` | A clipping reference was computed but empty. |
| `invalid_step` | The operation failed. |

`bounds_lps_mm` gives the minimum and maximum foreground centre coordinates. Volume sums each plane’s foreground area times the local distance between adjacent midplanes, extending the outer planes by half their nearest gap. A single plane uses SliceThickness when available and otherwise has null volume.

For standalone typed conversion, pass `--roi-types-json` to `convert_masks_validate_rtstruct.py` with a mapping such as `{"synthetic_target": "CTV"}`. Each key matches the converter’s ROI name after removal of leading and trailing whitespace. Omitted types retain the existing writer default.
