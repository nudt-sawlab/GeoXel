# AirZoo-real evaluation

Run from the public GeoXel checkout with its dependencies installed. This
entry imports only this checkout's `src/` code. A compatible StreamVGGT
checkpoint must be supplied separately.

```bash
CHECKPOINT=/path/to/checkpoints.pth bash scripts/run_airzoo_real.sh
```

The default selects 200 RGB frames from `biandian/06-08`, starting at original
frame ID 0 with stride 1. It uses 32-frame segments, 8-frame overlap, layers
17 and 23, 15 token adaptation steps, full RoMa, segment PGO and final PGO.
The configuration follows the public AMtown entry with AirZoo-real camera
geometry. It is not a claim of reproducing the paper's full benchmark table.

Validate every recording without loading the model:

```bash
SEQUENCES=all DRY_RUN=1 NUM_FRAMES=0 bash scripts/run_airzoo_real.sh
```

Process all recordings at stride 5, without a frame limit:

```bash
CHECKPOINT=/path/to/checkpoints.pth \
SEQUENCES=all NUM_FRAMES=0 STRIDE=5 DEVICE=cuda:0 \
bash scripts/run_airzoo_real.sh
```

`SEQUENCES` also accepts a comma-separated list such as
`biandian/06-08,guangchang/06-08`. Override the dataset root with
`AIRZOO_REAL_ROOT`, the interpreter with `PYTHON_BIN`, or the result root with
`OUTPUT_ROOT`. Each sequence gets its own output directory. Existing results
are preserved; choose a new directory for a rerun. `SAVE_MATCHES=1` saves map
matching visualizations. Additional Python arguments are forwarded by the
shell entry (see `python scripts/run_airzoo_real.py --help`).

Expected dataset layout:

```text
airzoo_real/
  <site>/<date>/images/<frame_id>_0.png
  <site>/<date>/poses/times/time.txt
  dom/allfeicuiwan/DOM.tif
  dom/allfeicuiwan/DEM/allfeicuiwan.tif
  dom/allfeicuiwan/road_mask.tif
```

Only `_0.png` RGB images are used, ordered by numeric frame ID. GPS and
orientation come from `time.txt`; `_1.png` and `_2.png` are not inputs. The
first selected GPS position and orientation initialize inference; subsequent
GPS positions are used only to evaluate the final trajectory. Default
intrinsics match the original AirZoo-real evaluator's 1008 × 756 images:
`fx=fy=650, cx=504, cy=378`. They can be overridden with `--fx/--fy/--cx/--cy`.

The full-area DOM and DEM share EPSG:3857. The supplied road mask uses a
different CRS/grid, so the script reprojects it onto the DOM grid in the run
output. Both custom DOM and DEM must declare the same CRS. The loader reads
the full maps and all selected RGB images into memory; use fewer frames for
an initial run. The smaller `fcw_hangtian_*` maps do not cover every sequence.

The terminal reports ATE, horizontal XY RMSE and vertical Z RMSE, in metres,
after aligning only the first position. No scale or rotation is fitted to GPS.
Outputs are `trajectory_enu.npy`, `trajectory_before_pgo.npy`, `gps_enu.npy`,
`per_frame_errors.csv`, and `metadata.json` (metrics, configuration and frame
IDs). `config.json` is written before inference to diagnose incomplete runs.
