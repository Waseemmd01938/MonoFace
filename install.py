"""
MonoFace Installer
Installs project dependencies and configures the requested ONNX Runtime execution backend.

Usage:
    python install.py --openvino
    python install.py --directx
    python install.py --cuda
    python install.py --collab
    python install.py --cpu
"""

import argparse
import os
import shutil
import subprocess
import sys
from typing import List


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REQUIREMENTS_PATH = os.path.join(BASE_DIR, "requirements.txt")

CONFLICTING_ORT_PACKAGES = [
    "onnxruntime",
    "onnxruntime-gpu",
    "onnxruntime-directml",
    "onnxruntime-openvino",
    "onnxruntime-ep-openvino",
    "onnxruntime-silicon",
]


def run_pip(args: List[str], check: bool = True) -> int:
    """Runs pip using the active Python interpreter."""
    cmd = [sys.executable, "-m", "pip"] + args
    print(f"[INSTALL] Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=False)
    if check and result.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {result.returncode}: {' '.join(cmd)}")
    return result.returncode


def load_base_requirements(exclude_onnxruntime: bool = True) -> List[str]:
    """Reads requirements.txt and optionally filters out plain onnxruntime."""
    if not os.path.isfile(REQUIREMENTS_PATH):
        return []
    reqs: List[str] = []
    with open(REQUIREMENTS_PATH, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            pkg_name = line.split(">=")[0].split("==")[0].split("<=")[0].split("[")[0].strip().lower()
            if exclude_onnxruntime and pkg_name == "onnxruntime":
                continue
            reqs.append(line)
    return reqs


def install_base_requirements(exclude_onnxruntime: bool = True, no_cache: bool = False) -> None:
    """Installs shared dependencies from requirements.txt."""
    reqs = load_base_requirements(exclude_onnxruntime=exclude_onnxruntime)
    if not reqs:
        print("[INSTALL] No base requirements found to install.")
        return
    pip_args = ["install", "--upgrade"]
    if no_cache:
        pip_args.append("--no-cache-dir")
    pip_args.extend(reqs)
    run_pip(pip_args, check=True)


def uninstall_conflicting_ort() -> None:
    """Removes existing onnxruntime packages to avoid namespace collisions."""
    print("[INSTALL] Removing existing onnxruntime packages to prevent conflicts...")
    run_pip(["uninstall", "-y"] + CONFLICTING_ORT_PACKAGES, check=False)


# Compatibility mapping from onnxruntime-openvino major.minor -> openvino package specifier
# Per ONNX Runtime OpenVINO EP docs: ORT 1.24.x requires OpenVINO 2025.4.x
ORT_TO_OPENVINO_SPEC = {
    "1.24": "openvino>=2025.4.0,<2025.5.0",
    "1.23": "openvino>=2025.3.0,<2025.4.0",
    "1.22": "openvino>=2025.1.0,<2025.2.0",
    "1.21": "openvino>=2025.0.0,<2025.1.0",
    "1.20": "openvino>=2024.5.0,<2024.7.0",
}


def get_installed_ort_version() -> str:
    """Returns installed onnxruntime version string in a fresh subprocess."""
    res = subprocess.run(
        [sys.executable, "-c", "import onnxruntime as ort; print(ort.__version__)"],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout.strip() if res.returncode == 0 else ""


def install_openvino_backend(no_cache: bool = False) -> None:
    """Installs Intel OpenVINO ONNX Runtime execution provider and matching OpenVINO runtime."""
    uninstall_conflicting_ort()
    run_pip(["uninstall", "-y", "openvino", "openvino-telemetry"], check=False)
    cache_flag = ["--no-cache-dir"] if no_cache else []

    rc = run_pip(["install", "--upgrade"] + cache_flag + ["onnxruntime-openvino"], check=False)
    if rc == 0:
        ort_ver = get_installed_ort_version()
        major_minor = ".".join(ort_ver.split(".")[:2]) if ort_ver else ""
        ov_spec = ORT_TO_OPENVINO_SPEC.get(major_minor, "openvino")
        print(f"[INSTALL] Detected onnxruntime-openvino {ort_ver or 'unknown'}; installing matching {ov_spec}...")
        run_pip(["install", "--upgrade", "--force-reinstall"] + cache_flag + [ov_spec], check=True)
        return

    print("[INSTALL] 'onnxruntime-openvino' failed for this Python/OS; falling back to 'onnxruntime' + 'onnxruntime-ep-openvino'...")
    run_pip(["install", "--upgrade"] + cache_flag + ["onnxruntime", "onnxruntime-ep-openvino", "openvino"], check=True)


def install_directx_backend(no_cache: bool = False) -> None:
    """Installs Windows DirectML (DirectX 12) ONNX Runtime backend."""
    if sys.platform != "win32":
        print("[WARNING] DirectML (--directx) is intended for Windows x64 environments.")
    uninstall_conflicting_ort()
    cache_flag = ["--no-cache-dir"] if no_cache else []
    run_pip(["install", "--upgrade"] + cache_flag + ["onnxruntime-directml"], check=True)


def install_cuda_backend(no_cache: bool = False) -> None:
    """Installs NVIDIA CUDA ONNX Runtime GPU backend."""
    uninstall_conflicting_ort()
    cache_flag = ["--no-cache-dir"] if no_cache else []
    run_pip(["install", "--upgrade"] + cache_flag + ["onnxruntime-gpu"], check=True)


def install_collab_backend(no_cache: bool = False) -> None:
    """Installs Google Colab dependencies (CUDA GPU if nvidia-smi is available, otherwise CPU)."""
    uninstall_conflicting_ort()
    cache_flag = ["--no-cache-dir"] if no_cache else []
    has_nvidia_gpu = shutil.which("nvidia-smi") is not None
    if has_nvidia_gpu:
        print("[INSTALL] NVIDIA GPU detected in Colab environment. Installing onnxruntime-gpu...")
        run_pip(["install", "--upgrade"] + cache_flag + ["onnxruntime-gpu"], check=True)
    else:
        print("[INSTALL] No NVIDIA GPU detected in Colab environment. Installing CPU onnxruntime...")
        run_pip(["install", "--upgrade"] + cache_flag + ["onnxruntime>=1.16.0"], check=True)

    if shutil.which("ffmpeg") is None:
        print("[WARNING] ffmpeg not found in PATH. In Colab, run: apt-get update && apt-get install -y ffmpeg")


def install_cpu_backend(no_cache: bool = False) -> None:
    """Installs standard CPU ONNX Runtime backend."""
    uninstall_conflicting_ort()
    cache_flag = ["--no-cache-dir"] if no_cache else []
    run_pip(["install", "--upgrade"] + cache_flag + ["onnxruntime>=1.16.0"], check=True)


def verify_onnxruntime_installation() -> None:
    """Verifies ONNX Runtime import and prints available execution providers in a fresh process."""
    code = (
        "try:\n"
        "    import openvino\n"
        "    import openvino.utils as ov_utils\n"
        "    if hasattr(ov_utils, 'add_openvino_libs_to_path'):\n"
        "        ov_utils.add_openvino_libs_to_path()\n"
        "except Exception:\n"
        "    pass\n"
        "import onnxruntime as ort\n"
        "providers = ort.get_available_providers()\n"
        "print('[VERIFY] ONNX Runtime version:', ort.__version__)\n"
        "print('[VERIFY] Available providers:', providers)\n"
        "if 'OpenVINOExecutionProvider' in providers:\n"
        "    try:\n"
        "        import onnx\n"
        "        from onnx import helper, TensorProto\n"
        "        X = helper.make_tensor_value_info('X', TensorProto.FLOAT, [1, 3])\n"
        "        Y = helper.make_tensor_value_info('Y', TensorProto.FLOAT, [1, 3])\n"
        "        m = helper.make_model(helper.make_graph([helper.make_node('Identity', ['X'], ['Y'])], 'id', [X], [Y]), opset_imports=[helper.make_opsetid('', 13)])\n"
        "        m.ir_version = 9\n"
        "        s = ort.InferenceSession(m.SerializeToString(), providers=[('OpenVINOExecutionProvider', {'device_type': 'CPU', 'precision': 'FP32'}), 'CPUExecutionProvider'])\n"
        "        print('[VERIFY] OpenVINO runtime check:', s.get_providers())\n"
        "    except Exception as e:\n"
        "        print('[VERIFY WARNING] OpenVINO provider load check failed:', e)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="MonoFace dependency & execution provider installer")
    backend_group = parser.add_mutually_exclusive_group()
    backend_group.add_argument("--openvino", action="store_true", help="Install ONNX Runtime with Intel OpenVINO support (CPU & GPU)")
    backend_group.add_argument("--directx", action="store_true", help="Install ONNX Runtime DirectML (DirectX 12 GPU on Windows)")
    backend_group.add_argument("--cuda", action="store_true", help="Install ONNX Runtime GPU (NVIDIA CUDA)")
    backend_group.add_argument("--collab", "--colab", dest="collab", action="store_true", help="Install dependencies optimized for Google Colab")
    backend_group.add_argument("--cpu", action="store_true", help="Install standard CPU ONNX Runtime")
    parser.add_argument("--no-cache", action="store_true", help="Disable pip cache when installing packages")
    parser.add_argument("--skip-requirements", action="store_true", help="Only install the selected ONNX Runtime backend")

    args = parser.parse_args()

    if not args.skip_requirements:
        print("[INSTALL] Installing base MonoFace requirements...")
        install_base_requirements(exclude_onnxruntime=True, no_cache=args.no_cache)

    if args.openvino:
        print("[INSTALL] Configuring Intel OpenVINO backend...")
        install_openvino_backend(no_cache=args.no_cache)
    elif args.directx:
        print("[INSTALL] Configuring DirectX / DirectML backend...")
        install_directx_backend(no_cache=args.no_cache)
    elif args.cuda:
        print("[INSTALL] Configuring NVIDIA CUDA backend...")
        install_cuda_backend(no_cache=args.no_cache)
    elif args.collab:
        print("[INSTALL] Configuring Google Colab backend...")
        install_collab_backend(no_cache=args.no_cache)
    else:
        print("[INSTALL] Configuring CPU ONNX Runtime backend...")
        install_cpu_backend(no_cache=args.no_cache)

    verify_onnxruntime_installation()
    print("[INSTALL] Setup complete.")


if __name__ == "__main__":
    main()
