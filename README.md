# Crowd Density Monitoring System Using Hybrid Parallel Computing

A university Parallel and Distributed Computing (PDC) project that detects people in video frames, computes crowd density metrics using **hybrid parallelism (OpenMP + OpenMPI)** in C++17, stores results in SQLite, and visualizes performance and crowd trends in an interactive Streamlit dashboard.

## Project Architecture & Technologies

| Layer | Technology | Purpose |
|-------|------------|---------|
| **Video & Frame Extraction** | Python + OpenCV (`opencv-python-headless`) | Reads input videos and extracts frames |
| **AI Person Detection** | Pretrained YOLOv8n (`ultralytics` + CPU-only PyTorch) | Detects people (COCO class `0`) in extracted frames on CPU |
| **Data Processing** | NumPy + Pandas | Organizes frame data, counts, and benchmark metrics |
| **Parallel Computation** | C++17 + OpenMP + OpenMPI | Shared-memory multithreading (OpenMP) and multi-process execution (OpenMPI) |
| **Storage** | SQLite *(built into Python)* | Stores frame counts, density zones, and timing benchmarks |
| **Dashboard & Graphs** | Streamlit + Plotly | Interactive web dashboard and speedup/density charts |

## Development Environment

- **Host OS:** Windows 11
- **Linux Environment:** Ubuntu 24.04.5 LTS (WSL2)
- **Project Location (WSL):** `/mnt/e/crowd-density-monitoring`
- **CPU:** Intel Core i5-8250U (4 physical cores, 8 logical threads)
- **RAM:** ~3.8 GiB available in WSL2 (keep models and batch sizes lightweight)
- **Python:** 3.12.3 (virtual environment at `.venv/`, `pip 26.3.1`)
- **C++ Compiler:** `g++ 13.3.0` (C++17 + OpenMP supported)
- **MPI:** Open MPI 4.1.6 (`mpic++`, `mpirun`)

## Project Structure

```text
crowd-density-monitoring/
    .venv/                # Isolated Python virtual environment (Ubuntu WSL)
    cpp/
        include/          # C++ header files (.hpp / .h)
        src/              # C++ source files (.cpp) for OpenMP / OpenMPI modules
        tests/
            openmp_test.cpp   # Stage 2 OpenMP multithreading test
            mpi_test.cpp      # Stage 2 OpenMPI multi-process test
    cpp/
        include/
            openmp_processor.h    # Stage 8 C++17 OpenMP processor declarations
            mpi_processor.h       # Stage 9 C++17 OpenMPI processor declarations
            hybrid_processor.h    # Stage 10 C++17 Hybrid MPI+OpenMP declarations
        src/
            openmp_processor.cpp  # Stage 8 C++17 OpenMP parallel density engine
            mpi_processor.cpp     # Stage 9 C++17 OpenMPI distributed density engine
            hybrid_processor.cpp  # Stage 10 C++17 Hybrid MPI+OpenMP density engine
        build/
            openmp_processor      # Compiled OpenMP CLI executable
            mpi_processor         # Compiled OpenMPI CLI executable
            hybrid_processor      # Compiled Hybrid MPI+OpenMP CLI executable
        tests/
            mpi_test.cpp              # Stage 2 OpenMPI sanity test
            openmp_test.cpp           # Stage 2 OpenMP sanity test
            openmp_processor_test.cpp # Stage 8 C++ OpenMP unit tests
            mpi_processor_test.cpp    # Stage 9 C++ OpenMPI unit tests
            hybrid_processor_test.cpp # Stage 10 C++ Hybrid MPI+OpenMP unit tests
    python/
        benchmark/
            sequential_benchmark.py # Stage 7 sequential baseline benchmark
            openmp_benchmark.py     # Stage 8 OpenMP vs sequential benchmark
            mpi_benchmark.py        # Stage 9 MPI vs OpenMP vs sequential benchmark
            hybrid_benchmark.py     # Stage 10 Hybrid vs Stages 7-9 benchmark
        detection/
            person_detector.py    # Stage 4 YOLOv8n CPU person detector
        processing/
            video_processor.py    # Stage 3 OpenCV video input & frame extractor
            density_estimator.py  # Stage 5 grid-based sequential density estimator
            crowd_visualizer.py   # Stage 6 density grid overlay & heatmap generator
            openmp_pipeline.py    # Stage 8 Python-to-C++ OpenMP pipeline bridge
            mpi_pipeline.py       # Stage 9 Python-to-C++ OpenMPI pipeline bridge
            hybrid_pipeline.py    # Stage 10 Python-to-C++ Hybrid pipeline bridge
        dashboard/
            app.py                # Stage 11 Streamlit dashboard frontend
            data_loader.py        # Stage 11 safe data loaders & backend runner
            theme.py              # Stage 11 dark navy CCTV analytics theme
        tests/
            test_environment.py          # Stage 2 Python library verification script
            test_video_processor.py      # Stage 3 video processor verification script
            test_person_detector.py      # Stage 4 YOLO person detector test script
            test_density_estimator.py    # Stage 5 density estimator unit test suite
            test_crowd_visualizer.py     # Stage 6 visualizer & heatmap test suite
            test_sequential_benchmark.py # Stage 7 benchmark unit test suite
            test_openmp_pipeline.py      # Stage 8 OpenMP pipeline & benchmark tests
            test_mpi_pipeline.py         # Stage 9 MPI pipeline & benchmark tests
            test_hybrid_pipeline.py      # Stage 10 Hybrid pipeline & benchmark tests
            test_dashboard.py            # Stage 11 Streamlit dashboard tests
    models/
        yolov8n.pt         # Pretrained YOLOv8 nano weights (6.25 MB, CPU-friendly)
    videos/
        synthetic_test.mp4 # Small synthetic test video created by Stage 3 test
    results/
        benchmarks/
            sequential_benchmark.json # Unmodified Stage 7 baseline report
            sequential_benchmark.csv  # Unmodified Stage 7 baseline CSV
            openmp_benchmark.json     # Unmodified Stage 8 OpenMP report
            openmp_benchmark.csv      # Unmodified Stage 8 OpenMP CSV
            mpi_benchmark.json        # Unmodified Stage 9 MPI report
            mpi_benchmark.csv         # Unmodified Stage 9 MPI CSV
            hybrid_benchmark.json     # Stage 10 Hybrid comparison report
            hybrid_benchmark.csv      # Stage 10 Hybrid comparison CSV
        graphs/
            component_execution_time.png
            avg_time_per_frame.png
            component_fps_comparison.png
            sequential_vs_openmp.png
            openmp_thread_comparison.png
            openmp_speedup.png
            openmp_efficiency.png
            sequential_openmp_mpi_comparison.png
            mpi_process_comparison.png
            mpi_speedup.png
            mpi_efficiency.png
            sequential_openmp_mpi_hybrid.png
            hybrid_configuration_comparison.png
            hybrid_speedup.png
            hybrid_efficiency.png
        reports/          # Benchmark summaries and CSV/markdown reports
    data/
        extracted_frames/      # Extracted JPG video frames (Stage 3 output)
        detection_results/     # Annotated JPGs & cached detection JSONs (Stage 4/5)
        density_results/       # Grid-based density JSON reports (Stage 5 output)
        visualization_results/ # Density grid images & summary JSON (Stage 6 output)
        heatmaps/              # Crowd heatmap overlay images (Stage 6 output)
    scripts/              # Helper build and run scripts for Ubuntu WSL
    README.md             # This guide
```

> **Important:** Run **all** setup, compilation, and test commands inside **Ubuntu WSL**, not Windows PowerShell.

## Setup & Installation (Ubuntu WSL)

```bash
# 1. Navigate to the project folder inside Ubuntu WSL
cd /mnt/e/crowd-density-monitoring

# 2. Create the Python virtual environment (only needed once)
python3 -m venv .venv

# 3. Activate the virtual environment (run this in every new WSL terminal)
source .venv/bin/activate

# 4. Upgrade pip inside .venv
pip install --upgrade pip

# 5. Install the Stage 2 Python libraries
pip install opencv-python-headless numpy pandas streamlit plotly
```

*(Note: YOLO and PyTorch are intentionally not installed yet — they will be added in a later stage.)*

## Running the Stage 2 Verification Tests (Ubuntu WSL)

### 1. Python Environment Test

Make sure `.venv` is activated first (`source .venv/bin/activate`), then run:

```bash
cd /mnt/e/crowd-density-monitoring
source .venv/bin/activate
python python/tests/test_environment.py
```

This checks and prints the versions of `cv2`, `numpy`, `pandas`, `streamlit`, and `plotly`.

Installed versions verified in Stage 2:
- `cv2` (`opencv-python-headless`): `5.1.0`
- `numpy`: `2.5.5`
- `pandas`: `3.1.2`
- `streamlit`: `1.68.0`
- `plotly`: `7.2.0`

### 2. OpenMP Test (Multithreading)

Compile and run from `/mnt/e/crowd-density-monitoring`:

```bash
g++ -std=c++17 -fopenmp cpp/tests/openmp_test.cpp -o /tmp/openmp_test
/tmp/openmp_test
```

- `-std=c++17` enables the C++17 standard.
- `-fopenmp` enables OpenMP multithreading support.
- Output binaries are placed in `/tmp/` to keep the project folder clean.

### 3. OpenMPI Test (Multi-Process Execution)

Compile and run with 4 processes from `/mnt/e/crowd-density-monitoring`:

```bash
mpic++ -std=c++17 cpp/tests/mpi_test.cpp -o /tmp/mpi_test
mpirun -np 4 /tmp/mpi_test
```

- `mpic++` is the MPI C++ compiler wrapper that automatically links OpenMPI libraries.
- `mpirun -np 4` launches 4 separate processes (ranks `0` through `3`).

## Stage 3: Video Input and Frame Extraction

### Objective
Provide a clean, low-memory Python/OpenCV module (`VideoProcessor`) that loads a video file, inspects metadata safely, extracts frames one at a time at a configurable interval, previews frames in a WSL-friendly way, and releases resources cleanly.

### Video Processing Workflow
1. **Load video (`load_video`)** — Opens the video with `cv2.VideoCapture` and returns `(success, message)` with clear errors if the file is missing, unreadable, or unsupported.
2. **Read metadata (`get_metadata`)** — Reads frame width, frame height, FPS, total frame count, and duration (safely returns `0.0` for duration when FPS is zero or invalid).
3. **Extract frames (`extract_frames`)** — Loops through frames sequentially (one frame in RAM at a time) and saves selected frames as JPG files (`frame_000001.jpg`, `frame_000002.jpg`, ...) in `data/extracted_frames/`.
4. **Preview frame (`preview_frame`)** — Loads a saved frame with OpenCV and uses Matplotlib (`Agg` headless backend) if installed; otherwise falls back cleanly to an OpenCV summary (no extra packages required in WSL).
5. **Release resources (`release`)** — Releases the OpenCV `VideoCapture` object cleanly (also supported via Python's `with VideoProcessor(...) as vp:` context manager).

### Metadata Fields Explained
| Field | Description |
|-------|-------------|
| `filename` | Base name of the video file (e.g., `synthetic_test.mp4`) |
| `filepath` | Path used to open the video |
| `width` / `height` | Frame resolution in pixels |
| `fps` | Frames per second (how many frames play each second) |
| `total_frames` | Total number of frames reported by the video container |
| `duration_seconds` | `total_frames / fps` (safely `0.0` if FPS is `0` or invalid) |

### Frame Extraction Interval Explained
The `interval` setting controls how often a frame is saved (useful to avoid processing nearly identical consecutive frames):
- `interval=1` saves **every** frame.
- `interval=15` saves frame index `0, 15, 30, ...` (e.g., 6 frames from a 90-frame video).
- `interval=30` saves frame index `0, 30, 60, ...` (about 1 frame per second on a 30 FPS video).

Saved filenames use sequential 1-based numbering: `frame_000001.jpg`, `frame_000002.jpg`, etc.

### Execution Commands (Ubuntu WSL)

```bash
# 1. Navigate to the project folder
cd /mnt/e/crowd-density-monitoring

# 2. Activate the Python virtual environment
source .venv/bin/activate

# 3. Run the Stage 3 test suite (creates a tiny synthetic video if needed)
python python/tests/test_video_processor.py

# 4. Run the video processor directly on any video file
python python/processing/video_processor.py videos/synthetic_test.mp4 --interval 30 --preview
```

### Example Output

```text
Video loaded successfully: videos/synthetic_test.mp4
=== Video Metadata ===
Filename         : synthetic_test.mp4
Filepath         : videos/synthetic_test.mp4
Resolution       : 320 x 240
FPS              : 30.0
Total frames     : 90
Duration (sec)   : 3.0

Extracted 3 frame(s) into 'data/extracted_frames' (interval=30).

=== Frame Preview ===
File            : data/extracted_frames/frame_000001.jpg
Resolution      : 320x240 (3 channels)
Mean brightness : 31.35
Preview backend : opencv-summary
```

## Stage 4: Person Detection Using YOLO

### Objective
Detect people in extracted video frames using a lightweight pretrained YOLO nano model running on **CPU** (no GPU required), draw bounding boxes and confidence labels, count people per frame, save annotated images, and return structured detection data.

### Model Information
- **Model:** `yolov8n.pt` (YOLOv8 nano, pretrained on COCO)
- **File size:** `6.25 MB` (stored in `models/yolov8n.pt`)
- **Purpose:** Fast, low-memory object detection suitable for CPU-only laptops (~3.8 GiB RAM in WSL2)
- **Person class ID:** `0` (`person` in the 80-class COCO dataset) — all other object classes are ignored.

### Confidence Threshold Explained
- Default threshold: **`0.40`** (40% confidence).
- **Higher threshold** (e.g., `0.60`): fewer false positives, but may miss partially hidden or distant people.
- **Lower threshold** (e.g., `0.25`): detects more uncertain candidates, but may introduce false alarms.

### CPU Inference Explained
We installed the **CPU-only** build of PyTorch (`torch 2.16.0+cpu`, `torchvision 0.29.2+cpu`) instead of the much larger CUDA GPU build to save disk space and RAM. `PersonDetector` explicitly sets `device="cpu"` when loading the model and running `predict()`.

### Detection Workflow
1. **Load model (`load_model`)** — Loads `models/yolov8n.pt` and moves it to `cpu`.
2. **Detect single image (`detect_people`)** — Reads one image with OpenCV, runs YOLO filtered to `classes=[0]` and `conf=0.40`, draws green bounding boxes + confidence labels + total person count, saves `*_detected.jpg` in `data/detection_results/`, and returns a dictionary containing `filename`, `person_count`, `detections` (`bbox` + `confidence`), `annotated_image_path`, and `inference_time_ms`.
3. **Process directory (`process_directory`)** — Processes every JPG in `data/extracted_frames/` **one image at a time** (low RAM usage) and reports total and average inference times.

### Installation & Execution Commands (Ubuntu WSL)

```bash
cd /mnt/e/crowd-density-monitoring
source .venv/bin/activate

# Install CPU-only PyTorch and Ultralytics (already installed in Stage 4)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install ultralytics

# Run the Stage 4 verification test suite
python python/tests/test_person_detector.py

# Run detection on all extracted frames from Stage 3
python python/detection/person_detector.py data/extracted_frames --conf 0.40

# Run detection on a single image
python python/detection/person_detector.py data/extracted_frames/frame_000001.jpg --conf 0.40
```

### Actual Stage 4 Test Results
- `torch 2.16.0+cpu` (`cuda available: False`), `ultralytics 8.4.251`, `cv2 5.1.0`
- Model downloaded to `models/yolov8n.pt` (`6.25 MB`) and loaded on `cpu`
- Single-image first inference (cold start): `536.81 ms`
- Sequential batch on 6 Stage 3 synthetic frames: **6 processed, 6 annotated saved, avg `63.36 ms/frame`, total `0.496 sec`**
- People detected: **`0` on each frame** *(expected because `videos/synthetic_test.mp4` contains moving geometric shapes, not real people; real-world accuracy should be validated once real person images/videos are added).*

## Stage 5: Crowd Density Estimation (Sequential)

### Objective
Estimate grid-based crowd density sequentially from Stage 4 person detections by dividing each frame into regions (default `2×2`), counting people per region using bounding-box centers, calculating raw and normalized density, classifying density levels, and saving JSON reports to `data/density_results/`.

### Formulas & Grid Logic
For a default `2×2` grid (`Top Left`, `Top Right`, `Bottom Left`, `Bottom Right`):
- Bounding-box center: `cx = (x1 + x2) / 2`, `cy = (y1 + y2) / 2`
- Region area: `Region Area = Region Width × Region Height` (e.g., `160 × 120 = 19,200 px` on a `320×240` frame)
- Raw density: `People Count / Region Area`
- Normalized density (per 100,000 px): `(People Count / Region Area) × 100000`
- Overall frame density: `(Total People / Total Frame Area) × 100000`
- Only COCO `person` detections (`class_id == 0`) are counted.

### Experimental Classification Thresholds (Configurable)
| Normalized Density | Classification |
|--------------------|----------------|
| `0` | `Low` |
| `> 0` and `< 5` | `Low` |
| `5` to `< 15` | `Medium` |
| `15` to `< 30` | `High` |
| `>= 30` | `Critical` |

*(These are experimental project thresholds, not official safety standards.)*

### Stage 4 Integration (Caching Without Re-running YOLO)
`python/detection/person_detector.py` was left unmodified. When `process_detection_directory()` runs:
1. If `*.json` detection files already exist in `data/detection_results/`, it reuses them directly (`cached-json` mode) without running YOLO again.
2. Otherwise, it calls Stage 4's `PersonDetector` sequentially on `data/extracted_frames/`, caches `*_detections.json` into `data/detection_results/`, and saves `*_density.json` into `data/density_results/`.

### Execution Commands (Ubuntu WSL)

```bash
cd /mnt/e/crowd-density-monitoring
source .venv/bin/activate

# 1. Run the Stage 5 unit test suite (12 tests, no YOLO download needed)
python python/tests/test_density_estimator.py

# 2. Estimate density for Stage 4 results and save JSON reports
python python/processing/density_estimator.py \
    --detections-dir data/detection_results \
    --frames-dir data/extracted_frames \
    --output-dir data/density_results
```

## Stage 6: Crowd Density Visualization and Heatmap Generation (Sequential)

### Objective
Consume the saved outputs from Stages 3, 4, and 5 (without re-running YOLO or recalculating density) to draw color-coded `2×2` density grids onto frames, generate smooth Gaussian-blurred crowd heatmaps, and write a summary JSON report.

### Color Mapping (OpenCV BGR)
| Density Level | Color | BGR Value |
|---------------|-------|-----------|
| `Low` | Green | `(0, 200, 0)` |
| `Medium` | Yellow | `(0, 230, 255)` |
| `High` | Orange | `(0, 140, 255)` |
| `Critical` | Red | `(0, 0, 255)` |

### Outputs
- **Density grid images:** `data/visualization_results/frame_000001_visualized.jpg`
- **Heatmap overlays:** `data/heatmaps/frame_000001_heatmap.jpg` (zero-person frames produce valid empty heatmaps with no misleading hotspots)
- **Batch summary:** `data/visualization_results/visualization_summary.json`

### Execution Commands (Ubuntu WSL)

```bash
cd /mnt/e/crowd-density-monitoring
source .venv/bin/activate

# 1. Run the Stage 6 unit test suite (13 tests, synthetic data)
python python/tests/test_crowd_visualizer.py

# 2. Generate density grid visualizations, heatmaps, and summary JSON
python python/processing/crowd_visualizer.py
```

## Stage 7: Sequential Performance Benchmarking (Audited)

### Objective
Establish a mathematically consistent **sequential CPU baseline** for the complete pipeline using `time.perf_counter()`, with:
- **Single-run end-to-end stage accounting:** `sum(stages 1–8) + unattributed_overhead == full_pipeline_wall_time`.
- **Exact per-frame stats:** `min`, `avg`, and `max` computed from the same per-frame timing list (`min <= avg <= max`).
- **Separate cold-start timings:** YOLO model loading and warm-up inference are timed outside the steady-state run.
- **Honest heatmap labeling:** Empty 0-person heatmaps skip Gaussian blur and are excluded from FPS charts; populated heatmap cost is profiled separately using 8 synthetic person boxes (`scope: separate-synthetic-profile`).

### Saved Outputs
- **JSON report:** `results/benchmarks/sequential_benchmark.json`
- **CSV summary:** `results/benchmarks/sequential_benchmark.csv` *(includes `scope`, `sum_of_frame_times_ms`, and `overhead_ms`)*
- **Graphs (Matplotlib `Agg`):**
  - `results/graphs/component_execution_time.png`
  - `results/graphs/avg_time_per_frame.png`
  - `results/graphs/component_fps_comparison.png`

### Execution Commands (Ubuntu WSL)

```bash
cd /mnt/e/crowd-density-monitoring
source .venv/bin/activate

# 1. Run the Stage 7 unit test suite (16 tests, incl. audit invariants)
python python/tests/test_sequential_benchmark.py

# 2. Run the audited sequential baseline benchmark
python python/benchmark/sequential_benchmark.py
```

*(Note: No OpenMP, MPI, multiprocessing, or parallel speedup calculations are included yet.)*

## Stage 8: OpenMP Parallel Processing Implementation

### Objective & Architecture
Parallelize frame-level crowd density calculation using **C++17 and OpenMP** (shared-memory multithreading) without modifying Stages 1–7, keeping YOLO inference on CPU and avoiding MPI or Python multiprocessing/threading:
1. Python extracts frames (`VideoProcessor`) and runs CPU YOLO detection (`PersonDetector`).
2. `OpenMPPipeline` (`python/processing/openmp_pipeline.py`) passes frame detections via a lightweight text file to the compiled C++17 binary `cpp/build/openmp_processor`.
3. C++ processes frames concurrently with `#pragma omp parallel for schedule(static)`, writing each frame to its own pre-allocated index `results[i]` (zero race conditions, exact frame order preserved).
4. Python parses the returned JSON and renders outputs via `CrowdVisualizer`.

### How `parallel for` & `schedule(static)` Work
- **`#pragma omp parallel for`** splits loop iterations across multiple CPU threads running inside the same process and sharing memory.
- **`schedule(static)`** divides frames into equal contiguous chunks upfront with minimal scheduling overhead — ideal here because every frame performs very similar grid-counting work.
- **Thread configuration:** Passing `num_threads` (`1`, `2`, `4`, or `0` for `omp_get_max_threads()`) sets the requested team size; `omp_get_num_threads()` records the *actual* threads used.

### Compilation, Testing & Execution Commands (Ubuntu WSL)

```bash
cd /mnt/e/crowd-density-monitoring
source .venv/bin/activate

# 1. Compile the C++17 OpenMP processor and test binary
g++ -std=c++17 -O2 -fopenmp -I cpp/include cpp/src/openmp_processor.cpp -o cpp/build/openmp_processor
g++ -std=c++17 -O2 -fopenmp -DOPENMP_PROCESSOR_NO_MAIN -I cpp/include cpp/src/openmp_processor.cpp cpp/tests/openmp_processor_test.cpp -o /tmp/openmp_processor_test

# 2. Run C++ unit tests
/tmp/openmp_processor_test

# 3. Run the OpenMP pipeline with a chosen thread count (e.g., 4)
python python/processing/openmp_pipeline.py --video videos/synthetic_test.mp4 --threads 4 --interval 15

# 4. Run the Stage 8 OpenMP benchmark vs Stage 7 baseline
python python/benchmark/openmp_benchmark.py --reps 3 --kernel-frames 5000 --kernel-people 25

# 5. Run the Stage 8 Python test suite
python python/tests/test_openmp_pipeline.py
```

### Formulas & Actual Benchmark Results
- **Speedup:** `Speedup = Sequential Time / OpenMP Time`
- **Parallel Efficiency:** `Efficiency (%) = (Speedup / Number of Threads) × 100`

*(Stage 7 Sequential Baseline — unmodified: `762.833 ms`, `7.87 FPS`, `6` frames; max OpenMP threads: `8` on 4 physical cores / 8 logical threads.)*

**End-to-End Pipeline (6 frames, avg of 3 reps, YOLO-bound):**
| Mode | Actual Threads | Avg Time (ms) | FPS | Speedup | Efficiency |
|------|----------------|---------------|-----|---------|------------|
| Sequential (Stage 7) | 1 | `762.833` | `7.87` | `1.000×` | `100.00%` |
| OpenMP 1T | 1 | `1070.887` | `5.60` | `0.712×` | `71.23%` *(slower)* |
| OpenMP 2T | 2 | `820.477` | `7.31` | `0.930×` | `46.49%` *(slower)* |
| OpenMP 4T | 4 | `738.499` | `8.12` | `1.033×` | `25.82%` |
| OpenMP 8T | 8 | `714.579` | `8.40` | `1.068×` | `13.34%` |

**Separate C++ Kernel Profile (5,000 frames × 25 people = 125,000 detections):**
| Mode | Actual Threads | Avg Compute (ms) | Speedup vs 1T | Efficiency |
|------|----------------|------------------|---------------|------------|
| C++ Kernel 1T | 1 | `18.440` | `1.000×` | `100.00%` |
| C++ Kernel 2T | 2 | `13.271` | `1.389×` | `69.47%` |
| C++ Kernel 4T | 4 | `8.345` | **`2.210×`** | `55.24%` |
| C++ Kernel 8T | 8 | `16.129` | `1.143×` | `14.29%` |

### Key Observations & Limitations
- **Amdahl's Law:** On the tiny 6-frame end-to-end pipeline, CPU YOLO inference and C++ subprocess/file I/O dominate wall time, so parallelizing density calculation alone yields negligible end-to-end speedup (and can be slower at 1–2 threads).
- **Physical cores vs. Hyper-Threading:** In the compute-bound C++ kernel profile, speedup peaks at **4 threads (`2.210×`)** matching the 4 physical CPU cores, then drops at **8 threads (`1.143×`)** due to Hyper-Threading contention and barrier overhead.

## Stage 9: MPI Distributed Processing Implementation

### Objective & Architecture
Distribute frame-level crowd density calculation across **multiple independent MPI processes (ranks)** using **C++17 and OpenMPI** (no OpenMP, no Hybrid MPI+OpenMP, no Python multiprocessing/threading).

### Key MPI Concepts (Viva Summary)
- **MPI Rank & World Size:** Each launched process runs the same program with its own private memory. `MPI_Comm_rank` gives each process a unique ID (`0` to `P-1`), and `MPI_Comm_size` returns total processes `P`.
- **`MPI_Init` / `MPI_Finalize`:** Start and cleanly shut down the MPI runtime.
- **`MPI_Bcast`:** Rank 0 sends shared configuration (grid rows/columns, thresholds, frame count, and abort status flag) to all ranks.
- **`MPI_Scatterv`:** Rank 0 splits variable-sized arrays (frame headers and person bounding-box detections) across ranks using balanced counts (`base = F / P`, first `F % P` ranks get `+1`). Handles unequal workloads and `ranks > frames` safely (e.g., `6` frames on `8` ranks → `[1, 1, 1, 1, 1, 1, 0, 0]`).
- **`MPI_Gatherv`:** Collects variable-sized packed density results from every rank back to rank 0, which verifies zero missing/duplicated frames and restores exact original frame order.

### Compilation, Testing & Execution Commands (Ubuntu WSL)

```bash
cd /mnt/e/crowd-density-monitoring
source .venv/bin/activate

# 1. Compile the C++17 OpenMPI processor and test binary
mpic++ -std=c++17 -O2 -I cpp/include cpp/src/mpi_processor.cpp -o cpp/build/mpi_processor
mpic++ -std=c++17 -O2 -DMPI_PROCESSOR_NO_MAIN -I cpp/include cpp/src/mpi_processor.cpp cpp/tests/mpi_processor_test.cpp -o /tmp/mpi_processor_test

# 2. Run C++ MPI tests (1, 2, 4, and 8 processes)
mpirun -np 1 /tmp/mpi_processor_test
mpirun -np 2 /tmp/mpi_processor_test
mpirun -np 4 /tmp/mpi_processor_test
mpirun --oversubscribe -np 8 /tmp/mpi_processor_test

# 3. Run the MPI pipeline (e.g., 4 processes)
python python/processing/mpi_pipeline.py --video videos/synthetic_test.mp4 --np 4 --interval 15

# 4. Run the Stage 9 benchmark vs Stages 7 & 8
python python/benchmark/mpi_benchmark.py --reps 3 --kernel-frames 5000 --kernel-people 25

# 5. Run the Stage 9 Python test suite
python python/tests/test_mpi_pipeline.py
```

### Actual Benchmark Comparison (Unmodified Stage 7 & 8 Baselines)
- **Speedup:** `Sequential Time / MPI Time`
- **Efficiency:** `(Speedup / Number of MPI Processes) × 100`

**End-to-End Pipeline (6 frames, avg of 3 reps, YOLO-bound):**
| Mode | Processes / Threads | Avg Time (ms) | FPS | Speedup vs Seq | Efficiency |
|------|---------------------|---------------|-----|----------------|------------|
| Sequential (Stage 7) | 1 | `762.833` | `7.87` | `1.000×` | `100.00%` |
| OpenMP 8T (Stage 8 best) | 8 threads | `714.579` | `8.40` | `1.068×` | `13.34%` |
| MPI 1P | 1 proc | `831.960` | `7.21` | `0.917×` | `91.69%` *(slower)* |
| MPI 2P | 2 procs | `842.881` | `7.12` | `0.905×` | `45.25%` *(slower)* |
| MPI 4P | 4 procs | `823.124` | `7.29` | `0.927×` | `23.17%` *(slower)* |
| MPI 8P *(`--oversubscribe`)* | 8 procs | `910.450` | `6.59` | `0.838×` | `10.47%` *(slower)* |

**Separate MPI Kernel Profile (5,000 frames × 25 people = 125,000 detections):**
| Mode | Total (ms) | Compute (ms) | Comm (ms) | Comm Share | Speedup (Total vs 1P) | Speedup (Compute vs 1P) |
|------|------------|--------------|-----------|------------|-----------------------|-------------------------|
| MPI 1P | `17.956` | `1.689` | `4.156` | `23.15%` | `1.000×` | `1.000×` |
| MPI 2P | `17.538` | `0.769` | `3.268` | `18.63%` | `1.024×` | `2.196×` |
| MPI 4P | `17.679` | `0.745` | `2.552` | `14.44%` | `1.016×` | `2.265×` |
| MPI 8P *(`--oversubscribe`)* | `41.186` | `0.570` | `4.456` | `10.82%` | `0.436×` | `2.962×` |

### Observations & Limitations
- On a single laptop (4 physical cores), MPI pays **process startup (`mpirun`), serialization, buffer packing, and collective communication overhead** (`MPI_Bcast`, `MPI_Scatterv`, `MPI_Gatherv`), so MPI is slightly slower than Sequential and OpenMP end-to-end on 6 small frames.
- On 8 oversubscribed processes (8 processes competing for 4 physical cores), total kernel time jumps from `17.679 ms` (`4P`) to `41.186 ms` (`8P`) even though pure compute drops to `0.570 ms` — illustrating why distributed MPI shines across multiple networked nodes or much heavier per-rank workloads.

## Stage 10: Hybrid MPI + OpenMP Implementation

### Objective & Two-Level Architecture
Combine **distributed-memory parallelism (OpenMPI)** across processes with **shared-memory multithreading (OpenMP)** inside each process.

```mermaid
flowchart LR
    R0["Rank 0 (Coordinator)\nMPI_Bcast / MPI_Scatterv\n+ OpenMP Threads (T0..Tk)"]
    R1["Rank 1\nLocal Frames\nOpenMP Threads (T0..Tk)"]
    R2["Rank 2\nLocal Frames\nOpenMP Threads (T0..Tk)"]
    R3["Rank 3\nLocal Frames\nOpenMP Threads (T0..Tk)"]
    R0 --> R1 --> R2 --> R3
    R1 -. MPI_Gatherv .-> R0
    R2 -. MPI_Gatherv .-> R0
    R3 -. MPI_Gatherv .-> R0
```

- **Level 1 — MPI (Processes / Ranks):** Rank 0 reads detections, broadcasts config (`MPI_Bcast`), splits balanced frame workloads (`MPI_Scatterv`), and gathers final ordered results (`MPI_Gatherv`).
- **Level 2 — OpenMP (Threads per Rank):** Each rank processes its assigned frames concurrently with `#pragma omp parallel for schedule(static)`, writing directly to unique pre-allocated slots (zero race conditions, exact frame order preserved).
- **`MPI_Init_thread` (`MPI_THREAD_FUNNELED`):** Guarantees all MPI calls run **exclusively on the main thread**; OpenMP worker threads never call MPI routines.

### MPI vs. OpenMP vs. Hybrid Comparison
| Model | Memory Model | Best For | Key Overhead |
|-------|--------------|----------|--------------|
| **OpenMP (Stage 8)** | Shared memory (threads inside 1 process) | Multi-core single machine | Thread barrier & Hyper-Threading contention |
| **MPI (Stage 9)** | Distributed memory (separate processes) | Multi-node clusters | Process launch, packing, `Scatterv`/`Gatherv` |
| **Hybrid (Stage 10)** | Distributed across ranks + shared inside each rank | Large multi-node multi-core clusters | Both MPI comm + OpenMP sync (especially if oversubscribed) |

### Compilation, Testing & Execution Commands (Ubuntu WSL)

```bash
cd /mnt/e/crowd-density-monitoring
source .venv/bin/activate

# 1. Compile C++17 Hybrid MPI + OpenMP processor and test binary
mpic++ -std=c++17 -O2 -fopenmp -I cpp/include cpp/src/hybrid_processor.cpp -o cpp/build/hybrid_processor
mpic++ -std=c++17 -O2 -fopenmp -DHYBRID_PROCESSOR_NO_MAIN -I cpp/include cpp/src/hybrid_processor.cpp cpp/tests/hybrid_processor_test.cpp -o /tmp/hybrid_processor_test

# 2. Run C++ Hybrid unit tests
OMP_NUM_THREADS=2 mpirun -x OMP_NUM_THREADS -np 2 /tmp/hybrid_processor_test 2
OMP_NUM_THREADS=4 mpirun -x OMP_NUM_THREADS -np 2 /tmp/hybrid_processor_test 4

# 3. Run the Hybrid pipeline (e.g., 2 MPI processes x 2 OpenMP threads)
python python/processing/hybrid_pipeline.py --video videos/synthetic_test.mp4 --np 2 --threads 2 --interval 15

# 4. Run the Stage 10 benchmark vs Stages 7, 8 & 9
python python/benchmark/hybrid_benchmark.py --reps 3 --kernel-frames 5000 --kernel-people 25

# 5. Run the Stage 10 Python test suite
python python/tests/test_hybrid_pipeline.py
```

### Formulas & Actual Benchmark Results
- **Total Workers:** `Total Workers = MPI Processes × OpenMP Threads per Process`
- **Speedup:** `Speedup = Sequential Time / Hybrid Time`
- **Hybrid Efficiency:** `Efficiency (%) = (Speedup / Total Workers) × 100`

**End-to-End Pipeline Comparison (6 frames, avg of 3 reps, YOLO-bound):**
| Mode | Workers | Avg Time (ms) | FPS | Speedup vs Seq | Efficiency |
|------|---------|---------------|-----|----------------|------------|
| Sequential (Stage 7) | 1 | `762.833` | `7.87` | `1.000×` | `100.00%` |
| OpenMP 8T (Stage 8 best) | 8 | `714.579` | `8.40` | `1.068×` | `13.34%` |
| MPI 4P (Stage 9 best) | 4 | `823.124` | `7.29` | `0.927×` | `23.17%` |
| Hybrid `1P×4T` *(best Hybrid E2E)* | 4 | `768.022` | `7.81` | `0.993×` | `24.83%` |
| Hybrid `2P×2T` | 4 | `775.488` | `7.74` | `0.984×` | `24.59%` |
| Hybrid `4P×2T` | 8 | `800.987` | `7.49` | `0.952×` | `11.90%` |
| Hybrid `4P×4T` *(oversubscribed)* | 16 | `811.831` | `7.39` | `0.940×` | `5.87%` |

**Separate Hybrid Kernel Profile (5,000 frames × 25 people = 125,000 detections):**
| Config | Workers | Total (ms) | Compute (ms) | Comm (ms) | Speedup (Total vs `1P×1T`) | Efficiency |
|--------|---------|------------|--------------|-----------|----------------------------|------------|
| `1P×1T` | 1 | `17.273` | `1.328` | `3.958` | `1.000×` | `100.00%` |
| **`2P×2T`** | **4** | **`15.862`** | **`0.856`** | **`2.980`** | **`1.089×`** | **`27.22%`** |
| `2P×4T` | 8 | `17.123` | `1.260` | `3.381` | `1.009×` | `12.61%` |
| `4P×2T` | 8 | `17.633` | `1.723` | `3.822` | `0.980×` | `12.24%` |
| `4P×4T` *(oversubscribed)* | 16 | `29.480` | `14.094` | `3.631` | `0.586×` | `3.66%` |

### Key Observations & Limitations
- **Sweet spot matches hardware:** On the 5,000-frame kernel profile, **`2P×2T = 4` total workers** (matching the **4 physical CPU cores**) achieved the best Hybrid time (`15.862 ms`, `1.089×`), beating pure MPI (`17.538 ms` / `17.679 ms`).
- **Oversubscription penalty:** `4P×4T = 16` workers on 4 physical cores (8 logical threads) caused compute time to spike from `0.739 ms` (`4P×1T`) to **`14.094 ms`** (`0.586×` total speedup).
- **Single-node reality:** On a single laptop, pure OpenMP (`8.345 ms` at `4T`) avoids MPI buffer packing/scattering altogether; Hybrid MPI+OpenMP pays off most across **multiple networked nodes**, each with multiple CPU cores.

## Stage 11: Streamlit Dashboard Frontend

### Features
Dark navy CCTV analytics dashboard (`python/dashboard/app.py`) reusing all Stage 3–10 modules and reading actual Stage 7–10 benchmark files (never inventing fake detections or timings):
1. **Dashboard Overview** — KPI cards (frames, people, avg density, status, time, FPS) + Plotly charts.
2. **Video Analysis** — Upload `MP4`/`AVI`/`MOV` (saved safely to `videos/uploads/`), preview, OpenCV metadata, live progress bar, run any backend mode, view analyzed frames.
3. **Crowd Heatmap** — Original vs. Heatmap vs. `2×2` Density Grid + region breakdown badges (`Low`, `Medium`, `High`, `Critical`).
4. **Performance Comparison** — Interactive Plotly charts strictly separating **End-to-End Pipeline (6 frames)** from **Separate Compute-Kernel Profile (5,000 × 25)**.
5. **Processing Configuration** — Wired controls for mode (`Sequential`, `OpenMP`, `MPI`, `Hybrid MPI + OpenMP`), interval, confidence threshold, OpenMP threads, and MPI processes.
6. **Reports** — Download processing summary JSON and read-only Stage 7–10 benchmark JSON/CSV files.

### Launch Command (Ubuntu WSL)

```bash
cd /mnt/e/crowd-density-monitoring
source .venv/bin/activate

streamlit run python/dashboard/app.py
```

*(Run `python python/tests/test_dashboard.py` to execute the Stage 11 verification tests.)*

## Stage Progress

- [x] **Stage 1:** Environment check and project structure setup
- [x] **Stage 2:** Python virtual environment, core libraries, OpenMP & OpenMPI tests
- [x] **Stage 3:** Video input and frame extraction module (`VideoProcessor`)
- [x] **Stage 4:** Person detection using pretrained YOLOv8n on CPU (`PersonDetector`)
- [x] **Stage 5:** Sequential grid-based crowd density estimation (`DensityEstimator`)
- [x] **Stage 6:** Crowd density visualization and heatmap generation (`CrowdVisualizer`)
- [x] **Stage 7:** Sequential performance benchmarking (`SequentialBenchmark`, audited)
- [x] **Stage 8:** OpenMP parallel processing implementation (`OpenMPProcessor` + `OpenMPPipeline`)
- [x] **Stage 9:** MPI distributed processing implementation (`MPIProcessor` + `MPIPipeline`)
- [x] **Stage 10:** Hybrid MPI + OpenMP implementation (`HybridProcessor` + `HybridPipeline`)
- [x] **Stage 11:** Streamlit dashboard frontend (`python/dashboard/app.py`)
#   C R O W D V I S I O N   -   C r o w d   D e n s i t y   M o n i t o r i n g   S y s t e m  
 