# AirZoo camera-height diagnostics

See the [dataset guide](../datasets/README.md) for the public input layout.
The Brazil example selects 1,300 available frames starting at frame ID 200
with stride 1. The frontend includes segment PGO. The calibrated map stage
refines camera poses and point depths using synchronized image and map
observations. It estimates a shared focal factor using the first selected
pose. Global PGO keeps the calibrated segment rotations and scales fixed.
The camera AGL weight is zero because the crop pose supplies that prior.

Inspect `calibrated_map.applied` in the sequence's `metadata.json`. If
map observations are insufficient, the original graph is used for the
entire sequence. See `calibrated_map.unsupported_segments` for details.

## Repeat inference

```bash
bash scripts/eval_syncity6.sh --sequence Brazil_seq1@300@0@sunny \
  --start-frame 200 --stride 1 --num-frames 1300 --save-pgo-bundle
```

The evaluator prints frontend, pre-PGO, post-PGO and final metrics. It writes
the resolved configuration, solver status and sparse `pgo_bundle.npz`.
Add `--export-calibrated-depth` for dense axial depth output.

## Replay on CPU

Set `RESULT` to the variant result directory from the new run:

```bash
RESULT=/path/to/new_run/Brazil/Brazil_seq1/Brazil_seq1@300@0@sunny
python -B scripts/replay_airzoo_pgo.py \
  --bundle "$RESULT/pgo_bundle.npz" --output-dir "$RESULT/replay_fixed_rs" \
  --fix-rotation --fix-scale
```

Replay defaults to the saved settings. Use `--no-pgo` to inspect the
calibrated trajectory before global PGO or `--no-calibrated-map --no-pgo`
for the frontend. Replay loads the reference trajectory after the solve.
Bundles omit network states and dense depths.

The existing camera-only vertical calibration can be tested explicitly with
`--vertical-scale-propagation`. It uses the first camera/DEM anchor and shared
frames, preserves XY and dense points, and is experimental. It is disabled in
the repeat-inference command above.
