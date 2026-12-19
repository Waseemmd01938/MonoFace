---
title: MonoFace Studio Pro
emoji: 🎭
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.26.0
app_file: app.py
pinned: false
---

# MonoFace Studio Pro

**MonoFace Studio Pro** is a Gradio-based AI face-swapping application for images and videos, built on **ONNX Runtime**, **OpenCV**, and **FFmpeg**. It features automatic ONNX model downloading with mirror fallback and hash verification, hardware-aware execution provider selection (CPU, CUDA, DirectML, OpenVINO, and Hugging Face ZeroGPU), and persistent output browsing.

---

## Key Features & Functionality

### 1. User Interface (`🎬 STUDIO` & `📁 FILES` Tabs)

#### `🎬 STUDIO` Tab (3-Column Workspace)
- **Left Column — Models, Hardware & Output Settings:**
  - **Hardware Banner & Dynamic Theme:** Displays the active execution provider and updates UI accent colors by backend (`Green` for CUDA/TensorRT/ZeroGPU, `Orange` for DirectML, `Blue` for OpenVINO, `Gray` for CPU).
  - **Face Swapper Model:** Choose from `alphaface_256`, `hyperswap_1a_256`, `hyperswap_1b_256`, `hyperswap_1c_256`, `inswapper_128`, `inswapper_128_fp16` (automatically hidden when OpenVINO is selected), `simswap_256`, and `simswap_512_unofficial`.
  - **Face Swapper Pixel Boost & Weight:** Defaults to `none` and filters boost resolutions strictly larger than the selected model's native size (`128x128` through `1024x1024`), alongside blend weight (`0.0`–`1.0`).
  - **Execution Providers & Precision Mode:** Dynamically detects supported ONNX Runtime backends (`zerogpu`, `cuda`, `tensorrt`, `directml`, `openvino-gpu` only when an OpenVINO GPU device is available, `openvino-cpu`, `cpu`) and thread count. `PRECISION MODE` (`ACCURACY`, `FP16`, `FP32` for GPU; `ACCURACY`, `FP32` for CPU) appears only when an OpenVINO provider is selected.
  - **Output Video Configuration:** Configure encoder (`libx264`, `libx265`, `h264_nvenc`, `hevc_nvenc`), preset, quality, FPS, and `OUTPUT PATH` (defaults to `Outputs/`).

- **Center Column — Inputs, Output & Execution:**
  - **Source & Target Inputs:** Upload one or more source face images (`IMAGE`) and a target image or video (`IMAGE` / `VIDEO`) with inline preview.
  - **Output Viewer & Session Persistence:** Displays the generated image or video, saves the latest run metadata in `Outputs/.last_run.json`, and restores it on page reload or via `🔄 REFRESH OUTPUT`.
  - **Terminal & Runner Controls:** Live execution status log (`TERMINAL`), `START` batch processing, and `CLEAR` (cancels active runs and resets outputs).

- **Right Column — Live Preview & Face Pipeline Controls:**
  - **Manual Preview (`🔄 REFRESH PREVIEW`):** Generates single-frame previews on demand in `default` or `side-by-side` mode without triggering auto-refresh loops (helpful on Colab/remote sessions). Includes frame scrubbing and `TRIM FRAME START` / `END` sliders for videos.
  - **Face Selector:** Supports `reference` (pick target faces from an extracted reference gallery with `REFERENCE FACE DISTANCE`), `many`, and `one` modes, plus ordering (`large-small`, `small-large`, `left-right`, `right-left`, `top-bottom`, `bottom-top`, `best-worst`, `worst-best`).
  - **Face Masker:** Combine `box` (with top/right/bottom/left padding), `occlusion` (`xseg_1`, `xseg_2`, `xseg_3`), `area` (`upper-face`, `lower-face`, `mouth`, `eyes`, `nose`), and `region` semantic masks with adjustable mask blur.
  - **Face Detector & Landmarker:** Choose detector (`yolo_face`, `scrfd`, `retinaface`, `yunet`), input size, padding margins, rotation angles (`[0, 90, 180, 270]`), confidence threshold, and landmarker (`2dfan4`, `peppa_wutz`, `hrffa`).

#### `📁 FILES` Tab (Previous Outputs Browser)
- Lists previously generated images and videos from the active output folder (`Outputs/` by default), ordered newest-first.
- Displays **3 items per page** in a single-column layout with uniform card sizes and uncropped full-image/video previews (`object-fit: contain`), filename, media type, file size, timestamp, and a `⬇ Download` button per file.
- Includes `◀ PREVIOUS` / `NEXT ▶` pagination controls and `🔄 REFRESH FILES`, plus automatic updates on app load, tab selection, and batch completion.

---

### 2. Cloud & Environment Support
- **Hugging Face Spaces (`SPACE_ID` / `HF_SPACE_ID`):** Serves directly on the Space port (`PORT`, defaulting to `7860`) and works with `packages.txt` (`ffmpeg`) + CPU `requirements.txt`.
- **Hugging Face ZeroGPU (`SPACES_ZERO_GPU`):** Automatically exposes and defaults to `zerogpu`, defers CUDA initialization until `@spaces.GPU` execution slices run (`60s` for preview/reference detection, `300s` for batch swap), and preloads initial face analyser models on CPU.
- **Google Colab:** Automatically enables public Gradio sharing (`share=True`) and a background keep-alive heartbeat to reduce idle disconnects.

---

## Installation

### 1. Create & Activate a Virtual Environment (Recommended)
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate
```

### 2. Install Dependencies & Execution Backend via `install.py`
`install.py` installs shared packages from `requirements.txt` (excluding conflicting `onnxruntime` packages) and configures the requested ONNX Runtime backend:

| Command | Target Hardware / Environment |
| :--- | :--- |
| `python install.py --cpu` | Standard CPU execution (`onnxruntime`) |
| `python install.py --openvino` | Intel CPU & GPU via `onnxruntime-openvino` + matching `openvino` |
| `python install.py --directx` | Windows DirectX 12 GPU via `onnxruntime-directml` |
| `python install.py --cuda` | NVIDIA GPU via `onnxruntime-gpu` |
| `python install.py --collab` | Google Colab (auto-selects CUDA if `nvidia-smi` is present, else CPU) |

Optional installer flags:
- `--skip-requirements`: Only install/reconfigure the ONNX Runtime backend.
- `--no-cache`: Disable `pip` cache when installing packages.

> **Requirement:** `ffmpeg` must be installed and available on `PATH` for video frame extraction, encoding, and audio merging.

---

## Running the Application

```bash
python app.py
```

Optional CLI flags:
- `--inbrowser`: Open the UI automatically in your default browser.
- `--share`: Create a public Gradio share link (enabled automatically in Google Colab).

Models are downloaded automatically on demand into `Models/` with SHA hash validation via `downloads.py` and `urls.py`. Generated outputs are saved to `Outputs/`.

---

## Project Structure

```text
MonoFace/
├── app.py                # Gradio UI (Studio & Files tabs), pipeline orchestration, HF/Colab launch
├── install.py            # Backend-aware installer (--openvino, --directx, --cuda, --collab, --cpu)
├── face_analyser.py      # Coordinated face detection, landmarking, angle estimation & recognition
├── downloads.py          # Multi-mirror model downloader with SHA verification & progress callbacks
├── urls.py               # Model registry and download/hash URL definitions
├── overrides.css         # Custom FaceFusion-inspired layout, dynamic accents & Files card styling
├── requirements.txt      # Base Python package dependencies
├── packages.txt          # System dependencies for Hugging Face Spaces (ffmpeg)
├── Face/
│   ├── typing.py         # Shared dataclasses & type aliases (Face, VisionFrame, Mask, Embedding)
│   └── modules/
│       ├── face_detector.py    # YOLO-Face, SCRFD, RetinaFace, YuNet detectors
│       ├── face_landmark.py    # 2DFAN4, Peppa-Wutz, HRFFA & 68-to-5 landmark converters
│       ├── face_recognizer.py  # ArcFace embedding extractor
│       ├── face_masker.py      # Box, XSeg occlusion & semantic face region masking
│       ├── face_swapper.py     # Swapper configs, pixel boost & face paste-back pipeline
│       ├── face_helper.py      # Face alignment, affine warping, NMS & pixel-boost tiling
│       └── model_store.py      # ONNX Runtime session cache, provider/GPU & HF ZeroGPU detection
├── Models/               # Auto-downloaded ONNX models & .hash files
└── Outputs/              # Generated images/videos and .last_run.json persistence metadata
```
