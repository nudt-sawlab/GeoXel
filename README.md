# GeoXel

**Geographic Per-pixel 3D Mapping from Aerial Video in the Wild**

[Paper](https://openreview.net/forum?id=XjyM9If1Tm#discussion) · [Project Page](https://nudt-sawlab.github.io/GeoXel/) · [Code](https://github.com/nudt-sawlab/geoxel)

![GeoXel overview and AMtown trajectory comparison](assets/teaser.png)

GeoXel reconstructs geographically aligned camera trajectories and 3D geometry
from long aerial videos. It combines a StreamVGGT backbone with orthophoto and
elevation maps, test-time token adaptation, and pose-graph optimization.

This repository contains the public implementation accompanying the GeoXel
paper, *GeoXel: Geographic Per-pixel 3D Mapping from Aerial Video in the Wild*.

## Dataset evaluation

Follow the [dataset layout and evaluation guide](datasets/README.md) to
prepare the imagery, geographic maps, pose files and StreamVGGT checkpoint.
After installing the environment below, run any dataset from the repository root.

```bash
bash scripts/eval_uavscenes.sh
bash scripts/eval_syncity6.sh
bash scripts/eval_uavd4l.sh
```

The SynCity-6 entry selects only AirZoo variants with the exact `@0@` pitch
field. UAVD4L uses the seven Feicuiwan 1 fps simulation sequences. Append
`--dry-run` to list selected inputs without loading weights. Each run writes
per-sequence trajectories and errors, plus `summary.csv` and `summary.json`
under a fresh directory in `outputs/`.

## Repository Structure

```text
assets/                         Teaser and pipeline figures
docs/                           GitHub Pages project website
src/streamvggt/                StreamVGGT backbone and GeoXel pipeline
src/geoxel/                    Map I/O and public Python helpers
datasets/README.md              Input layouts, frame selection and metrics
scripts/eval_*.sh               Dataset evaluation entry points
scripts/run_uavscenes_amtown.sh  UAVScenes AMtown entry point
scripts/run_uavscenes_amtown.py  UAVScenes runner and evaluation
scripts/run_geoxel.py           Image-directory command-line entry point
scripts/preprocess_drone_scene.py  Geographic map preparation for a new flight
tests/                          Public helper tests
```

## Environment

Linux, Python 3.10 or newer, and a CUDA GPU are recommended. Install a
CUDA-compatible PyTorch and torchvision pair first. PyTorch 2.4 or newer is
recommended for current Transformers and RoMa releases.

```bash
conda create -n geoxel python=3.11 -y
conda activate geoxel
# Install PyTorch and torchvision for your CUDA version first.
python -m pip install -e '.[maps]'
```

The `maps` extra installs the DOM/DEM and RoMa dependencies used by all three
evaluators. See [`pyproject.toml`](pyproject.toml) for the full dependency list.

## Try GeoXel on your own data

Start with a short flight with overlapping, downward-looking RGB frames.
Install the [environment](#environment), place your StreamVGGT weights at
`ckpt/checkpoints.pth`, and run the commands from the repository root.

### 1. Prepare the frames

Keep only the input images in `images/`. GeoXel sorts filenames alphabetically,
so use zero-padded numbers and keep the same resolution throughout the flight.

```text
datasets/my_flight/
├── images/
│   ├── 000001.jpg
│   ├── 000002.jpg
│   └── ...
├── poses.txt       # used only to download maps
└── maps/           # created in step 2, or supplied by you
```

For video, install [FFmpeg](https://ffmpeg.org/download.html) to extract
frames. Adjust the sampling rate to keep enough overlap between views.

```bash
mkdir -p datasets/my_flight/images
ffmpeg -i flight.mp4 -vf fps=2 -q:v 2 datasets/my_flight/images/%06d.jpg
```

### 2. Prepare the geographic maps

**If you already have maps**, put an RGB orthophoto (`dom.tif`) and a
single-band elevation raster in metres (`dem.tif`) in `maps/` and go to step 3.
Use georeferenced GeoTIFFs in EPSG:4326 covering the visible ground throughout
the flight. Optional building and road masks must match the DOM pixel grid.

**To download maps**, create `poses.txt` from your flight log. Use one
whitespace-separated row per GPS sample in the order
`filename longitude latitude altitude pitch roll heading`. A sample log
with two positions looks like this.

```text
000001.jpg -122.419400 37.774900 180.0 0 0 0
000002.jpg -122.419380 37.774920 180.2 0 0 0
```

The [map preparation script](scripts/preprocess_drone_scene.py) uses only
WGS84 longitude and latitude in decimal degrees to determine coverage and
draw the track. You can use zeros for unknown angles. Include samples spanning
the full route and increase `--margin_m` if the camera sees far beyond it.

```bash
python scripts/preprocess_drone_scene.py \
  --pose_file datasets/my_flight/poses.txt \
  --output_dir datasets/my_flight/maps \
  --margin_m 300 --zoom 19 --dem_source copernicus --road_buffer_m 5
```

The script requests Google satellite imagery, Copernicus GLO-30 elevations
and OpenStreetMap features for the selected area. Review each provider's
terms before downloading. Check the DOM and DEM coverage reports and
open `maps/preview.jpg` to inspect the track and masks. Existing map files
are reused, so choose a fresh directory if you change the area or zoom.

### 3. Run a short reconstruction

Replace the example origin with the **first input camera position** in
longitude, latitude and altitude. Use metres in the same vertical datum as
the DEM (EGM2008 for Copernicus GLO-30). A drone's height above takeoff
alone is insufficient. The default local anchor is `(0, 0, 0)`.

Replace the example `--intrinsics` values with your camera's `fx fy cx cy`
in pixels at the resolution of the extracted frames. The example assumes
a fixed lens and 1920 × 1080 frames. Omit either mask argument if that mask
is unavailable. RoMa may download its weights on the first run.

```bash
python scripts/run_geoxel.py \
  --images datasets/my_flight/images \
  --dom datasets/my_flight/maps/dom.tif \
  --dem datasets/my_flight/maps/dem.tif \
  --building-mask datasets/my_flight/maps/building_mask.tif \
  --road-mask datasets/my_flight/maps/road_mask.tif \
  --checkpoint ckpt/checkpoints.pth \
  --origin-lon-lat-alt=-122.419400,37.774900,180.0 \
  --intrinsics 1300 1300 960 540 \
  --max-frames 32 --device cuda --output outputs/my_flight_32
```

Inspect `outputs/my_flight_32/trajectory_enu.npy` for one East, North, Up
position in metres per selected frame and `metadata.json` for the run settings.
Look for `[PointBootstrap] seg 0: accept` in the log to confirm initial map
registration. If it fails, check the origin, camera calibration, map coverage
and any match previews in `matches/` before relying on the trajectory scale.
The image runner needs no reference trajectory and produces no benchmark scores.
For a longer run, raise or remove `--max-frames` and change `--output`.
All selected frames are loaded into memory. Use `--stride` to subsample them.

## Single-sequence AMtown example

Place a compatible StreamVGGT checkpoint on disk and prepare the UAVScenes
dataset in the layout below. From the repository root, run the 200-frame AMtown
configuration:

```bash
UAVSCENES_ROOT=/path/to/uavscene \
CHECKPOINT=/path/to/checkpoints.pth \
bash scripts/run_uavscenes_amtown.sh
```

The default run starts at frame index 200, samples every fifth frame, and
processes 200 frames. Set `DRY_RUN=1` to validate paths and frame selection
without running inference. The script prints evaluation metrics in the terminal
and writes its results to `outputs/uavscenes_amtown/`.

## UAVScenes AMtown

The runner expects the standard UAVScenes sequence structure:

```text
uavscene/
|-- images/interval1_AMtown01/
|   |-- interval1_CAM/*.jpg
|   |-- interval1_DOM/{dom,dem,building_mask,road_mask}.tif
|   `-- sampleinfos_interpolated.json
`-- poses/interval1_AMtown01.txt
```

To process every available AMtown frame from index 200 at stride 5:

```bash
UAVSCENES_ROOT=/path/to/uavscene \
CHECKPOINT=/path/to/checkpoints.pth \
NUM_FRAMES=0 MAX_FRAMES_IN_MEMORY=0 \
OUTPUT_DIR=outputs/uavscenes_amtown_from200_stride5 \
bash scripts/run_uavscenes_amtown.sh
```

The single-sequence AMtown runner loads all selected images into memory before inference.
`MAX_FRAMES_IN_MEMORY=0` disables its frame-count guard and does not reduce
memory usage. The first selected GPS position provides the geographic origin.
Later GPS positions are used for evaluation, not as inference inputs.

## Acknowledgments

GeoXel builds on StreamVGGT and uses ideas or code from VGGT, DUSt3R, CroCo,
and RoMa. We thank the authors of those projects. See [`NOTICE.md`](NOTICE.md)
and the notices in the source tree for attribution.

## Citation

If this repository helps your research, please cite the accompanying paper,
*GeoXel: Geographic Per-pixel 3D Mapping from Aerial Video in the Wild*.
View the [paper and discussion on OpenReview](https://openreview.net/forum?id=XjyM9If1Tm#discussion).
Software citation metadata is provided in [`CITATION.cff`](CITATION.cff).

## License

This repository is released under the Creative Commons
Attribution-NonCommercial-ShareAlike 4.0 license. See [`LICENSE`](LICENSE),
[`STREAMVGGT-LICENSE.txt`](STREAMVGGT-LICENSE.txt), and [`NOTICE.md`](NOTICE.md)
for the applicable terms and upstream notices.
