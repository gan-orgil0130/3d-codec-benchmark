# Cross-Modality 3D Volumetric Compression Benchmark (G-PCC, V-PCC, and 3DGS-c3dgs)

Reproducible benchmark suite evaluating MPEG G-PCC (`tmc13`), MPEG V-PCC (`tmc2 v28`), and Vector-Quantized 3D Gaussian Splatting (`c3dgs`) across five canonical 10-bit volumetric frames (`loot_vox10_1200`, `redandblack_vox10_1550`, `soldier_vox10_0690`, `longdress_vox10_1300`, and `BlueSquat_UVG_vox10_25_0_250_0100`) under unified 3D distortion and 2D multi-view synthesis metrics (`800x800`, 80 training / 20 held-out orbital test views).

## Repository Layout

```text
.
├── Dockerfile                   # CUDA 12.4 + Open3D + compiled MPEG/CUDA benchmark image
├── docker-compose.yml           # GPU passthrough and bind-mount configuration for data/ and results/
├── data/                        # Bind-mounted dataset and intermediate artifacts (git-ignored)
│   ├── pristine/                # Full extracted raw sequences (8ivfb/ and uvg_vpc/)
│   ├── canonical_frames/        # 5 extracted 10-bit target frames (.ply)
│   ├── canonical_normals/       # Reference point cloud normals for pc_error D2 metrics (.ply)
│   ├── gt_views/                # Normalized points3d.ply, camera transforms, and 80 train / 20 test PNGs
│   └── degraded/                # Codec bitstreams, reconstructions, and trained checkpoints
│       ├── 3dgs/                # Base 3DGS models (*_base, 7k iters) and compressed tiers (*_T1..T3, 8.5k iters)
│       ├── gpcc/                # G-PCC bitstreams (.bin) and decoded point clouds (*_rec.ply)
│       └── vpcc/                # V-PCC bitstreams (.bin), logs, and decoded point clouds (*_rec.ply)
├── patches/
│   ├── VERSIONS.txt             # Pinned upstream commit SHAs and submodule revisions
│   ├── c3dgs.patch              # Local reproducibility & CUDA fixes for c3dgs
│   └── gaussian-splatting.patch # Local fixes for 3DGS training
├── scripts/
│   ├── setup_third_party.py     # Clones pinned upstream repos and applies local patches
│   ├── verify_env.py            # Preflight check for C++ binaries, CUDA extensions, and headless Open3D
│   ├── prepare_canonical.py     # Extracts the 5 canonical frames from pristine/ and computes normals
│   ├── run_mpeg_codecs.sh       # Runs G-PCC (tmc3), V-PCC (tmc2, 16-bit YUV->RGB), and pc_error
│   ├── run_c3dgs.py             # Trains 3DGS base models (7k iters) and compresses T1-T3 tiers
│   ├── eval_final_benchmark.py  # Renders MPEG point clouds (process-isolated Open3D) & scores PSNR/SSIM/LPIPS
│   └── analyze_benchmark.py     # Generates RD/latency plots, BD-rate summaries, and LaTeX tables
├── src/
│   └── prep/
│       └── render_multiview.py  # Deterministic orbital camera rig & ground-truth view renderer
└── results/
    ├── final_benchmark.csv      # Complete 45-run benchmark table
    ├── figures/                 # Publication-ready PNG and PDF plots
    └── tables/                  # BD-rate summary CSV and LaTeX tables
```

## 1. Quick Start with Docker (Recommended)

Requires Docker with NVIDIA Container Toolkit (`--gpus all`) and ~25 GB of free disk space for raw datasets, intermediate reconstructions, and trained 3DGS checkpoints.

1. Create host bind-mount directories, build the image, and run preflight verification:
   ```bash
   mkdir -p data/pristine/8ivfb data/pristine/uvg_vpc results
   docker compose build
   docker compose run --rm benchmark python scripts/verify_env.py
   ```

2. Download and extract the full source datasets (see Section 2) into `data/pristine/`:
   - `data/pristine/8ivfb/{longdress,loot,redandblack,soldier}/`
   - `data/pristine/uvg_vpc/BlueSquat_vox10/`

3. Run the complete 45-run benchmark inside the container (`./data` and `./results` are bind-mounted to the host):
   ```bash
   docker compose run --rm benchmark bash -c "
     set -e
     python scripts/prepare_canonical.py
     python src/prep/render_multiview.py --input data/canonical_frames
     bash scripts/run_mpeg_codecs.sh
     python scripts/run_c3dgs.py
     python scripts/eval_final_benchmark.py
     python scripts/analyze_benchmark.py
   "
   ```

## 2. Dataset Acquisition

The benchmark evaluates five 10-bit voxelized point cloud frames (`resolution = 1023`): four from **8i Voxelized Full Bodies (`8iVFB v2`)** and one from **UVG-VPC**.

To preserve the complete upstream datasets intact, store the full extracted sequences in `data/pristine/` and place (or let `prepare_canonical.py` copy) the five target frames into `data/canonical_frames/`.

1. **8iVFB v2** — Download the full sequences from the [JPEG Pleno Database (`8ilabs`)](https://jpeg.org/plenodb/pc/8ilabs/) and extract them into `data/pristine/8ivfb/`:
   - `data/pristine/8ivfb/loot/`
   - `data/pristine/8ivfb/redandblack/`
   - `data/pristine/8ivfb/soldier/`
   - `data/pristine/8ivfb/longdress/`

2. **UVG-VPC** — Download the sequence from the [Tampere University UVG-VPC Portal](https://ultravideo.fi/UVG-VPC/) and extract it into `data/pristine/uvg_vpc/`:
   - `data/pristine/uvg_vpc/BlueSquat_vox10/`

3. **Canonical Target Frames (`data/canonical_frames/`)** — Copy the single target frame per sequence from `data/pristine/` into `data/canonical_frames/` (or run `python scripts/prepare_canonical.py` to extract them automatically):
   - `loot_vox10_1200.ply` (805,285 points)
   - `redandblack_vox10_1550.ply` (757,691 points)
   - `soldier_vox10_0690.ply` (1,089,091 points)
   - `longdress_vox10_1300.ply` (857,966 points)
   - `BlueSquat_UVG_vox10_25_0_250_0100.ply` (719,908 points)

Verify your directory structure before running dataset preparation:

```text
data/
├── pristine/
│   ├── 8ivfb/
│   │   ├── longdress/Ply/*.ply
│   │   ├── loot/Ply/*.ply
│   │   ├── redandblack/Ply/*.ply
│   │   └── soldier/Ply/*.ply
│   └── uvg_vpc/
│       └── BlueSquat_vox10/*.ply
└── canonical_frames/
    ├── loot_vox10_1200.ply
    ├── redandblack_vox10_1550.ply
    ├── soldier_vox10_0690.ply
    ├── longdress_vox10_1300.ply
    └── BlueSquat_UVG_vox10_25_0_250_0100.ply
```

## 3. Dataset Preparation Details

Dataset preparation runs in two deterministic steps inside the container:

1. **Canonical MPEG Frames & Reference Normals (`scripts/prepare_canonical.py`):**
   - Recursively locates the 5 target point clouds under `data/pristine/` (preserving any files already placed in `data/canonical_frames/`), copies them to `data/canonical_frames/<scene>.ply`, and computes ground-truth surface normals into `data/canonical_normals/<scene>.ply` via MPEG's `PccAppNormalGenerator` (with an Open3D `knn=16` fallback if the binary is unavailable), which `pc_error` requires for D2 point-to-plane PSNR.

   ```bash
   docker compose run --rm benchmark python scripts/prepare_canonical.py
   ```

2. **Multi-View Camera Rig & Ground-Truth Rendering (`src/prep/render_multiview.py`):**
   - Normalizes each canonical point cloud to a unit bounding sphere (`norm_params.json`) and generates **100 deterministic orbital cameras** at `800x800` resolution (**80 training views** in `train/` and **20 held-out test views** in `test/`).
   - Renders ground-truth images via headless Open3D (`defaultUnlit` shader) and exports `points3d.ply` for 3DGS initialization.

   ```bash
   docker compose run --rm benchmark python src/prep/render_multiview.py --input data/canonical_frames
   ```

### Single-Scene Quick Verification (~5 Minutes on GPU)

To verify the entire pipeline on a single scene (`loot_vox10_1200`) before running all 45 experiments:

```bash
docker compose run --rm benchmark python scripts/prepare_canonical.py --scenes loot_vox10_1200
docker compose run --rm benchmark python src/prep/render_multiview.py --input data/canonical_frames/loot_vox10_1200.ply
docker compose run --rm -e SCENES="loot_vox10_1200" -e JOBS=2 -e THREADS_PER_JOB=8 benchmark bash scripts/run_mpeg_codecs.sh
docker compose run --rm benchmark python scripts/run_c3dgs.py --scenes loot_vox10_1200
docker compose run --rm benchmark python scripts/eval_final_benchmark.py
docker compose run --rm benchmark python scripts/analyze_benchmark.py
```

## 4. End-to-End Benchmark Execution (All 5 Scenes)

Run each stage individually via Docker Compose (or omit the `docker compose run --rm benchmark` prefix if running inside a Section 5 Conda environment):

1. **MPEG G-PCC & V-PCC (Linux / WSL2):**
   ```bash
   docker compose run --rm -e JOBS=2 -e THREADS_PER_JOB=8 benchmark bash scripts/run_mpeg_codecs.sh
   ```
   Runs G-PCC (`tmc3`) and V-PCC (`tmc2` with 16-bit internal `yuv420toyuv444_16bit.cfg` conversion) across tiers T1–T3, computes 3D D1/D2 and YUV PSNR via `pc_error`, and writes `results/mpeg_metrics.csv` (30 rows).

2. **3DGS Base Training & C3DGS Vector Quantization (CUDA GPU):**
   ```bash
   docker compose run --rm benchmark python scripts/run_c3dgs.py
   ```
   Trains each scene's base 3DGS model for 7,000 iterations, fine-tunes vector-quantized codebooks (T1: 4096, T2: 1024, T3: 256) for 1,500 iterations, and writes `results/c3dgs_metrics.csv` (15 rows).

3. **Cross-Modality 2D Rendering & Unified Evaluation:**
   ```bash
   docker compose run --rm benchmark python scripts/eval_final_benchmark.py
   ```
   Renders all 30 MPEG reconstructed `.ply` clouds across the 20 held-out test views using process-isolated Open3D workers (`spawn`, `maxtasksperchild=1`), computes 2D RGB PSNR, SSIM, and VGG-LPIPS, and writes `results/final_benchmark.csv` (45 rows).

4. **Publication Figures, BD-Rate Metrics & LaTeX Tables:**
   ```bash
   docker compose run --rm benchmark python scripts/analyze_benchmark.py
   ```
   Generates macro and per-scene RD plots, latency trade-off plots (`results/figures/`), and Bjøntegaard Delta tables (`results/tables/`).

## 5. Manual Native Setup (Without Docker)

1. Create the Python environment (Python 3.10, PyTorch + CUDA 12.4, Open3D 0.20):
   ```bash
   conda create -n 3dgs-bench python=3.10 -y
   conda activate 3dgs-bench
   pip install torch torchvision --index-url [https://download.pytorch.org/whl/cu124](https://download.pytorch.org/whl/cu124)
   pip install open3d==0.20.0 lpips scikit-image pandas scipy matplotlib plyfile tqdm
   pip install torch-scatter -f [https://data.pyg.org/whl/torch-$(python](https://data.pyg.org/whl/torch-$(python) -c 'import torch; print(torch.__version__.split("+")[0])')+cu124.html
   ```

2. Clone pinned third-party repositories and apply local patches:
   ```bash
   python scripts/setup_third_party.py
   ```

3. Build native MPEG binaries (Linux / WSL2) and CUDA extensions:
   ```bash
   cmake -S third_party/mpeg-pcc-tmc13 -B third_party/mpeg-pcc-tmc13/build -DCMAKE_BUILD_TYPE=Release && cmake --build third_party/mpeg-pcc-tmc13/build -j
   bash third_party/mpeg-pcc-tmc2/build.sh
   cmake -S third_party/mpeg-pcc-dmetric/source -B third_party/mpeg-pcc-dmetric/build/Release -DCMAKE_BUILD_TYPE=Release && cmake --build third_party/mpeg-pcc-dmetric/build/Release -j

   pip install --no-build-isolation third_party/c3dgs/submodules/diff-gaussian-rasterization
   pip install --no-build-isolation third_party/gaussian-splatting/submodules/simple-knn
   pip install --no-build-isolation third_party/c3dgs/submodules/weighted_distance
   ```

4. Verify the environment:
   ```bash
   python scripts/verify_env.py
   ```