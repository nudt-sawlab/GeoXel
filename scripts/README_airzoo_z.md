# AirZoo camera-height diagnostics

See the [dataset guide](../datasets/README.md) for the public input layout.
The Brazil example selects 1,300 available frames starting at frame ID 200
with stride 1. The frontend includes segment PGO. The calibrated map stage
refines camera poses and point depths using synchronized image and map
observations. It estimates a shared focal factor using the first selected
pose. Global PGO keeps the calibrated segment rotations and scales fixed.
The camera AGL weight is zero because the crop pose supplies that prior.

## Gaps in map coverage

Inspect `calibrated_map` in the sequence's `metadata.json`. Each SynCity-6
segment needs at least two accepted pose and depth samples (one for a
single-frame segment). The maximum spacing between samples and the
distance to either endpoint must be at most 12 frames. Overlapping frames
can use an earlier segment's pose if the later match fails. See
`unsupported_segment_details` for the failed checks and sample counts.

The solver retains calibrated segments and uses shared camera positions
and any reliable map poses to align short gaps. In those gaps, isolated
vertical spikes are replaced using a shared camera height or the mean of
adjacent heights. `repaired_height_indices` gives zero-based indices in
the selected sequence. Four or more consecutive
unsupported segments trigger an additional CPU pass over the sequence.
The pass tracks image motion between nadir keyframes and checks the
footprint against the DOM. The first camera, intrinsics and DEM set the
metric reference. A large frame ID jump requires a fresh map match.
Use `--no-nadir-recovery` during inference to skip that pass.

`nadir_recovery` records the registration status when the pass is considered.
`recovered_segments` lists segments that used the auxiliary camera track.
Weak matches can leave gaps, and camera drift can persist. If neither
calibration nor camera recovery succeeds, the solver uses the original graph.
Only `fully_applied: true` allows export of `calibrated_map.npz` and optional
dense depth. Camera recovery supplies positions without estimating depths.

## Repeat inference

```bash
bash scripts/eval_syncity6.sh --sequence Brazil_seq1@300@0@sunny \
  --start-frame 200 --stride 1 --num-frames 1300 --save-pgo-bundle
```

The evaluator prints frontend, pre-PGO, post-PGO and final metrics. It writes
the resolved configuration, solver status and sparse `pgo_bundle.npz`.
Add `--export-calibrated-depth` for dense axial depth output.

## Replay on CPU

Set `RESULT` to the variant result directory from the new run.

```bash
RESULT=/path/to/new_run/Brazil/Brazil_seq1/Brazil_seq1@300@0@sunny
python -B scripts/replay_airzoo_pgo.py \
  --bundle "$RESULT/pgo_bundle.npz" --output-dir "$RESULT/replay_fixed_rs" \
  --fix-rotation --fix-scale
```

Replay defaults to the saved settings. Use `--no-pgo` to inspect the
calibrated trajectory before global PGO or `--no-calibrated-map --no-pgo`
for the frontend. Replay loads the reference trajectory after the solve.
New bundles include the auxiliary camera track and diagnostics when
available. Replay reuses the saved track by default. To compare against
overlap alone, pass `--no-nadir-recovery` to the replay script and choose
a new output directory. Older bundles without a track
can still use segment overlap but cannot run image recovery. Bundles
omit network states and dense depths.

The existing camera-only vertical calibration can be tested explicitly with
`--vertical-scale-propagation`. It uses the first camera/DEM anchor and shared
frames, preserves XY and dense points, and is experimental. It is disabled in
the repeat-inference command above.
