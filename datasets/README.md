# GeoXel evaluation datasets

Run the commands below from the repository root after installing the
[environment and map dependencies](../README.md#environment). Use the
directories shown here or create symbolic links to existing data. The
repository ignores local datasets, weights and outputs.

For a new flight, see [Try GeoXel on your own data](../README.md#try-geoxel-on-your-own-data)
for frame extraction, map preparation and inference.

## Downloads

| Resource | Download or access | What to prepare |
| --- | --- | --- |
| UAVScenes | [Google Drive](https://drive.google.com/drive/folders/1HSJWc5qmIKLdpaS8w8pqrWch4F9MHIeN?usp=sharing) · [Official download options](https://github.com/sijieaaa/UAVScenes#download) | Choose the full `interval=1` release. The [UAVScenes evaluator](#uavscenes) applies stride 5 during frame selection. |
| AirZoo (synthetic) | [Official GitHub repository](https://github.com/nudt-sawlab/AirZoo) · [Request access to AirZoo-Data](https://huggingface.co/datasets/choyaa/AirZoo-Data) | Follow the [SynCity-6 layout](#syncity-6) for variants with the exact `@0@` pitch field. |
| AirZoo-Real | [Hugging Face](https://huggingface.co/datasets/RingoWRW97/AirZoo-Real) | For real-flight sequences, follow the [AirZoo-Real guide](../scripts/README_airzoo_real.md). The [UAVD4L evaluator](#uavd4l) uses the separate Feicuiwan 1 fps simulation bundle. |
| GeoXel geographic data | [Baidu Netdisk](https://pan.baidu.com/s/1atynZkyupLl_rRAxUvVk3A?pwd=4scm) · Extraction code `4scm` | Place the orthophotos (DOM), elevation maps (DEM) and masks in the map directories shown below. |

```text
geoxel/
├── ckpt/checkpoints.pth
├── datasets/
│   ├── uavscenes/
│   ├── syncity-6/
│   └── uavd4l/
├── scripts/
└── outputs/                       # created by the evaluators
```

## Run a dataset

| Dataset | Command | Default selection |
| --- | --- | --- |
| UAVScenes | `bash scripts/eval_uavscenes.sh` | All `interval1_*` sequences, starting at row 200, stride 5 |
| SynCity-6 (AirZoo synthetic) | `bash scripts/eval_syncity6.sh` | Every exact `@0@` variant, starting at frame ID 200, stride 1 |
| UAVD4L (Feicuiwan simulation) | `bash scripts/eval_uavd4l.sh` | Sequences 1 through 7, starting at frame ID 0, stride 1 |

Each script processes all remaining selected frames by default. Use
`--start-frame 0 --stride 1` for every available RGB frame. The 0° filter
applies only to the SynCity-6 variant name. UAVD4L keeps the complete
1 fps recordings, including changes in camera angle.

```bash
# Print the selection without running the network or writing results.
bash scripts/eval_syncity6.sh --dry-run

# Run the 1,300-frame Brazil sequence with optional replay and depth exports.
bash scripts/eval_syncity6.sh --sequence Brazil_seq1@300@0@sunny \
    --num-frames 1300 --save-pgo-bundle --export-calibrated-depth

# Run a short test on one GPU.
bash scripts/eval_uavscenes.sh --device cuda:0 --sequence interval1_AMtown01 --num-frames 32

# Use the original Feicuiwan bundle and map directories directly.
bash scripts/eval_uavd4l.sh --data-root /path/to/feicuiwan_sim_seq1-7_1fps \
    --map-root /path/to/airzoo_real/dom
```

All entries accept `--data-root`, `--checkpoint`, `--device`, `--output-root`,
`--start-frame`, `--stride`, `--num-frames` and repeatable `--sequence`.
Use `--help` for the complete list. The shell scripts use the active
`python` interpreter unless you set `PYTHON_BIN`. You can also set
`CHECKPOINT`, `DEVICE`, `OUTPUT_ROOT`, `START_FRAME`, `STRIDE`,
`NUM_FRAMES` or `DRY_RUN=1`. Choose an empty output directory for each run.

## UAVScenes

Place the contents of the original `uavscene/` directory under
`datasets/uavscenes/`. Repeat this structure for each sequence.

```text
datasets/uavscenes/
├── images/
│   └── interval1_AMtown01/
│       ├── interval1_CAM/
│       │   └── <timestamp>.jpg
│       ├── interval1_DOM/
│       │   ├── dom.tif
│       │   ├── dem.tif
│       │   ├── building_mask.tif
│       │   └── road_mask.tif
│       └── sampleinfos_interpolated.json
└── poses/
    └── interval1_AMtown01.txt
```

The four sequence names are `interval1_AMtown01`, `interval1_AMvalley01`,
`interval1_HKairport01` and `interval1_HKisland_GNSS01`. The evaluator
matches the first column of the pose file to the original image filename.
It removes missing images before applying the zero-based row offset and
stride. The first selected image must have an `OriginalImageName` record
with a 3×3 `P3x3` intrinsic matrix and a camera-to-world `T4x4` matrix.

## SynCity-6

Place the contents of the synthetic `airzoo/` directory under
`datasets/syncity-6/`. Keep the original three levels of region, sequence
and variant. Variants in one sequence share a map directory.

```text
datasets/syncity-6/
└── Brazil/
    └── Brazil_seq1/
        ├── Brazil_seq1_DOM/
        │   ├── dom.tif
        │   ├── dem.tif
        │   ├── building_mask.tif
        │   └── road_mask.tif
        ├── Brazil_seq1@300@0@sunny/
        │   ├── 200_0.png
        │   └── 201_0.png
        ├── Brazil_seq1@300@0@sunny.txt
        └── Brazil_seq1@300@0@sunny.npy
```

The third field in `<sequence>@<height>@<pitch>@<weather>` must be exactly
`0`. Mixed fields such as `0_30` are excluded. Each matching variant counts
as one evaluation sequence. Keep the pose files next to the variant directory.
The text file uses numeric names such as `200.jpg`, which map to RGB files
such as `200_0.png`. The original NumPy dictionary maps frame IDs to 4×4
camera-to-ECEF matrices. Only load trusted pose dictionaries because this
legacy format uses Python pickle. The initial camera rotation comes from
the first selected frame. The evaluator uses a centered principal point
and a focal length of 2317.6 px for 1920×1080 or 1931.7 px for 1600×1200.

## UAVD4L

Use `images/`, `poses/` and `intrinsics.json` from
`feicuiwan_sim_seq1-7_1fps/`. Link or copy the separate
`airzoo_real/dom/` directory to `datasets/uavd4l/dom/`. Keep the
`allfeicuiwan` subdirectory. No real-flight RGB sequences are needed.

```text
datasets/uavd4l/
├── intrinsics.json
├── images/
│   ├── feicuiwan_sim_seq1_1fps/
│   │   ├── 0_0.png
│   │   └── 1_0.png
│   ├── ...
│   └── feicuiwan_sim_seq7_1fps/
├── poses/
│   ├── feicuiwan_sim_seq1_1fps.txt
│   ├── ...
│   └── feicuiwan_sim_seq7_1fps.txt
└── dom/
    └── allfeicuiwan/
        ├── DOM_wgs84.tif
        ├── DEM/allfeicuiwan_wgs84.tif
        └── road_mask.tif              # optional
```

The evaluator prefers the WGS84 pair above. It also accepts the original
projected pair `DOM.tif` and `DEM/allfeicuiwan.tif` in the same layout.
When necessary, it reprojects the road mask onto the DOM grid in the
result directory. The pinhole calibration file supplies `width`, `height`,
`fx`, `fy`, `cx` and `cy`. The 1 fps bundle uses 1920×1080 RGB,
`fx=fy=1333.5` and `(cx,cy)=(960,540)`. The initial rotation uses the
render angles in the text file. The pose and depth `.npy` files are unused.

## Evaluation and results

Pose text rows follow `filename lon lat alt roll pitch yaw` with WGS84
longitude and latitude in degrees and altitude in metres. SynCity-6 and
UAVD4L sort numeric IDs, apply the minimum frame ID and stride, then
skip missing RGB files. The frame limit applies after this selection.
Use georeferenced DOM and DEM rasters with a common CRS. DEM heights are
in metres. Building and road masks use the DOM grid.

Only the first selected position and rotation initialize the camera.
The network uses RGB, intrinsics and geographic maps. Later reference
positions are reserved for evaluation. All trajectory metrics use
first-position translation alignment in East-North-Up coordinates, with
no rotation or scale fitting. The public defaults use 32-frame segments,
8-frame overlap, 15 token adaptation steps on layers 17 and 23, RoMa
outdoor, calibrated map refinement and translation-only global PGO.

Each run creates `outputs/<dataset>_<timestamp>/` and updates both summary
files after each sequence.

| Output | Contents |
| --- | --- |
| `summary.csv`, `summary.json` | Per-sequence ATE, XY and Z RMSE in metres, final XY error, solver and calibration status, skips and failures |
| `config.json` | Run arguments and input paths |
| `<sequence>/metadata.json` | Selected frames, calibration diagnostics, solver settings and stage metrics |
| `<sequence>/trajectory_enu.npy`, `gps_enu.npy` | Predicted and reference positions in ENU metres |
| `<sequence>/per_frame_errors.csv` | Aligned positions, 3D and horizontal distances, signed vertical errors |
| `<sequence>/calibrated_map.npz` | Camera centers, rotations, intrinsics, observation masks and sparse ENU points when every segment is calibrated |
| `<sequence>/depth_m.npy` | Optional axial depths at network resolution when every segment is calibrated |
| `<sequence>/pgo_bundle.npz` | Optional sparse inputs for CPU replay, including any auxiliary camera track used for recovery |

For SynCity-6, `<sequence>` includes the full region/sequence/variant path.
`sequence_mean` averages the RMSE of each completed sequence equally.
`pooled` takes the square root of the sum of per-frame squared errors
divided by the total number of evaluated frames. Both exclude skipped,
failed and pending runs. A missing input appears as `skipped`. Inference
errors appear as `failed` and the script returns a nonzero code after
processing the remaining sequences.

### Interpreting calibration status

Check `calibration_reason`, `calibration_supported_segments` and
`camera_recovered_segments` alongside trajectory error. The frontend
`fallback_count` and the global solver's `pgo_success` describe separate stages.
All completed trajectories contribute to the aggregate.

| `calibration_reason` | Interpretation |
| --- | --- |
| `ok` | All segments passed the pose and depth checks. Only this case enables calibrated geometry export. |
| `partial_map_support` | SynCity-6 kept the supported segments. Other segments use camera estimates only. |
| `camera_only_recovery` | No segment passed both checks. Image and map registration recovered camera positions for at least one segment. |
| `insufficient_map_support` | The solver used the original graph for the sequence. |

For SynCity-6, short gaps use overlapping cameras and available map poses.
If at least four consecutive segments lack support, the evaluator also
tries optical flow and DOM registration on nadir keyframes. It uses the
result only in unsupported segments with sufficient coverage. Weak texture,
poor registration or missing map data can still leave drift. Use
`--no-nadir-recovery` to disable this extra pass while retaining partial
calibration. See the [AirZoo diagnostics](../scripts/README_airzoo_z.md)
for replay instructions. UAVScenes and UAVD4L retain the original graph
when any segment lacks sufficient support.

`calibration_applied` indicates whether the solver used at least one
segment with calibrated poses and depths. `calibration_fully_applied`
requires all segments to pass. Camera recovery alone leaves both false.
