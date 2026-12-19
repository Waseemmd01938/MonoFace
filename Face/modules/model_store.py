"""
Model Store & Memory Management Module for MonoFace
Provides centralized ONNX Runtime session pooling, optimal memory configurations,
and cache deallocation helpers.
"""

from typing import Any, Dict, List, Optional, Tuple
import gc
import os
import sys

if sys.platform == "win32":
    try:
        import openvino  # Registers OpenVINO runtime DLL directories on Windows
        import openvino.utils as _ov_utils
        if hasattr(_ov_utils, 'add_openvino_libs_to_path'):
            _ov_utils.add_openvino_libs_to_path()
    except Exception:
        pass

import onnxruntime

# Global session cache: (model_path, providers_cache_key) -> InferenceSession
_SESSION_CACHE: Dict[Tuple[str, Tuple[Any, ...]], onnxruntime.InferenceSession] = {}


_VERIFIED_PROVIDERS: Optional[List[Any]] = None
_EXECUTION_THREAD_COUNT: Optional[int] = None
_OV_GPU_SUPPORTED: Optional[bool] = None


def is_huggingface_space() -> bool:
    """Returns True when running inside a Hugging Face Spaces container."""
    return bool(os.environ.get('SPACE_ID') or os.environ.get('HF_SPACE_ID'))


def is_huggingface_zerogpu() -> bool:
    """Returns True when running inside a Hugging Face ZeroGPU Space."""
    if not is_huggingface_space():
        return False
    flag = os.environ.get('SPACES_ZERO_GPU', '').strip().lower()
    return flag in ('1', 'true', 'yes')


def is_openvino_gpu_supported() -> bool:
    """Checks whether Intel OpenVINO detects a usable GPU device on this machine."""
    global _OV_GPU_SUPPORTED
    if _OV_GPU_SUPPORTED is not None:
        return _OV_GPU_SUPPORTED

    if 'OpenVINOExecutionProvider' not in onnxruntime.get_available_providers():
        _OV_GPU_SUPPORTED = False
        return False

    try:
        import openvino as _ov
        devices = _ov.Core().available_devices
        _OV_GPU_SUPPORTED = any(str(d).upper().startswith('GPU') for d in devices)
    except Exception:
        _OV_GPU_SUPPORTED = False

    return _OV_GPU_SUPPORTED


def set_execution_thread_count(thread_count: Optional[int]) -> None:
    """Sets the global intra-op thread count applied to newly created ONNX sessions."""
    global _EXECUTION_THREAD_COUNT
    if thread_count is None:
        _EXECUTION_THREAD_COUNT = None
    else:
        _EXECUTION_THREAD_COUNT = max(1, int(thread_count))


def get_execution_thread_count() -> Optional[int]:
    """Returns the currently configured intra-op thread count."""
    return _EXECUTION_THREAD_COUNT


def _build_openvino_options(device_spec: str, precision_mode: Optional[str] = None) -> Dict[str, str]:
    """Builds non-deprecated OpenVINO EP options from device_type and precision_mode."""
    spec = (device_spec or 'CPU').upper()
    prec = (precision_mode or '').upper()

    if spec in ('GPU', 'GPU_FP16', 'GPU_FP32'):
        if prec not in {'FP16', 'FP32', 'ACCURACY'}:
            prec = 'FP32' if spec == 'GPU_FP32' else 'FP16'
        return {'device_type': 'GPU', 'precision': prec}

    # OpenVINO CPU only supports FP32 and ACCURACY
    if prec not in {'FP32', 'ACCURACY'}:
        prec = 'FP32'
    return {'device_type': 'CPU', 'precision': prec}


def get_precision_mode_choices(selected_providers: Optional[List[str]] = None) -> List[str]:
    """Returns valid precision mode choices for the selected execution providers (ACCURACY first as safest default)."""
    selected = {str(p).strip().lower() for p in (selected_providers or []) if p}
    if 'openvino-cpu' in selected and 'openvino-gpu' not in selected:
        return ['ACCURACY', 'FP32']
    return ['ACCURACY', 'FP16', 'FP32']


def get_available_execution_provider_choices() -> List[str]:
    """Returns FaceFusion-style lowercase execution provider choices detected in ONNX Runtime."""
    available = onnxruntime.get_available_providers()
    choices: List[str] = []
    if is_huggingface_zerogpu():
        choices.append('zerogpu')
    elif 'CUDAExecutionProvider' in available:
        choices.append('cuda')
    if 'TensorrtExecutionProvider' in available and not is_huggingface_zerogpu():
        choices.append('tensorrt')
    if 'DmlExecutionProvider' in available:
        choices.append('directml')
    if 'OpenVINOExecutionProvider' in available:
        if is_openvino_gpu_supported():
            choices.append('openvino-gpu')
        choices.append('openvino-cpu')
    if 'CPUExecutionProvider' in available or not choices:
        choices.append('cpu')
    return choices


def get_default_execution_provider_choices() -> List[str]:
    """Returns default selected execution provider choice(s) based on available hardware."""
    choices = get_available_execution_provider_choices()
    for preferred in ('zerogpu', 'cuda', 'directml', 'openvino-gpu', 'openvino-cpu', 'cpu'):
        if preferred in choices:
            return [preferred]
    return ['cpu']


def get_default_providers() -> List[Any]:
    """Returns verified and working execution providers in priority order."""
    global _VERIFIED_PROVIDERS
    if _VERIFIED_PROVIDERS is not None:
        return _VERIFIED_PROVIDERS

    available = onnxruntime.get_available_providers()
    providers: List[Any] = []

    if 'CUDAExecutionProvider' in available:
        providers.append('CUDAExecutionProvider')
    elif 'DmlExecutionProvider' in available:
        providers.append('DmlExecutionProvider')
    elif 'OpenVINOExecutionProvider' in available:
        ov_dev = 'GPU' if is_openvino_gpu_supported() else 'CPU'
        providers.append(('OpenVINOExecutionProvider', _build_openvino_options(ov_dev, 'ACCURACY')))

    if 'CPUExecutionProvider' in available or not providers:
        providers.append('CPUExecutionProvider')

    _VERIFIED_PROVIDERS = providers
    return _VERIFIED_PROVIDERS


def resolve_execution_providers(
    selected_providers: Optional[List[str]] = None,
    precision_mode: str = 'ACCURACY'
) -> List[Any]:
    """
    Resolves ONNX Runtime execution providers from UI Execution Providers checkboxes
    ('zerogpu', 'cuda', 'tensorrt', 'directml', 'openvino-gpu', 'openvino-cpu', 'cpu') and precision_mode.
    """
    available = onnxruntime.get_available_providers()
    selected = [str(p).strip().lower() for p in (selected_providers or []) if p]
    if not selected:
        selected = ['cpu']

    providers: List[Any] = []
    has_ov_already = False

    for choice in selected:
        if choice == 'zerogpu':
            if 'CUDAExecutionProvider' in available:
                providers.append('CUDAExecutionProvider')
        elif choice == 'cuda' and 'CUDAExecutionProvider' in available:
            providers.append('CUDAExecutionProvider')
        elif choice == 'tensorrt' and 'TensorrtExecutionProvider' in available:
            providers.append('TensorrtExecutionProvider')
        elif choice == 'directml' and 'DmlExecutionProvider' in available:
            providers.append('DmlExecutionProvider')
        elif choice in ('openvino-gpu', 'openvino') and 'OpenVINOExecutionProvider' in available and not has_ov_already:
            ov_dev = 'GPU' if is_openvino_gpu_supported() else 'CPU'
            providers.append(('OpenVINOExecutionProvider', _build_openvino_options(ov_dev, precision_mode)))
            has_ov_already = True
        elif choice == 'openvino-cpu' and 'OpenVINOExecutionProvider' in available and not has_ov_already:
            providers.append(('OpenVINOExecutionProvider', _build_openvino_options('CPU', precision_mode)))
            has_ov_already = True
        elif choice == 'gpu':
            if 'CUDAExecutionProvider' in available:
                providers.append('CUDAExecutionProvider')
            if 'DmlExecutionProvider' in available:
                providers.append('DmlExecutionProvider')
            if 'OpenVINOExecutionProvider' in available and not has_ov_already and is_openvino_gpu_supported():
                providers.append(('OpenVINOExecutionProvider', _build_openvino_options('GPU', precision_mode)))
                has_ov_already = True
        elif choice == 'cpu' and 'CPUExecutionProvider' in available:
            if 'CPUExecutionProvider' not in providers:
                providers.append('CPUExecutionProvider')

    if not providers:
        providers.append('CPUExecutionProvider')
    elif 'CPUExecutionProvider' in available and 'CPUExecutionProvider' not in providers:
        # Ensure ORT always has CPU fallback for unsupported ops
        providers.append('CPUExecutionProvider')

    return providers


def make_provider_cache_key(prov_list: List[Any]) -> Tuple[Any, ...]:
    """Converts a provider list (including dict options) into a hashable cache key."""
    key_parts: List[Any] = []
    for p in prov_list:
        if isinstance(p, tuple) and len(p) == 2 and isinstance(p[1], dict):
            opts_tuple = tuple(sorted((str(k), str(v)) for k, v in p[1].items()))
            key_parts.append((str(p[0]), opts_tuple))
        else:
            key_parts.append(str(p))
    return tuple(key_parts)


CUDA_PROVIDER_OPTIONS = {
    'device_id': 0,
    'arena_extend_strategy': 'kNextPowerOfTwo',
    'cudnn_conv_algo_search': 'DEFAULT',
    'do_copy_in_default_stream': '1'
}



def create_optimized_session_options(
    use_dml: bool = False,
    thread_count: Optional[int] = None
) -> onnxruntime.SessionOptions:
    """Creates ONNX Runtime SessionOptions configured for optimal memory and speed."""
    opts = onnxruntime.SessionOptions()
    opts.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_mem_pattern = not use_dml
    opts.enable_cpu_mem_arena = True
    effective_threads = thread_count if thread_count is not None else _EXECUTION_THREAD_COUNT
    if effective_threads is not None and effective_threads > 0:
        opts.intra_op_num_threads = int(effective_threads)
    opts.log_severity_level = 3  # Suppress internal memcpy/graph warnings
    return opts


def _format_providers(prov_list: List[Any]) -> List[Any]:
    """Formats provider list with provider-specific options."""
    formatted = []
    for p in prov_list:
        if p == 'CUDAExecutionProvider':
            formatted.append(('CUDAExecutionProvider', CUDA_PROVIDER_OPTIONS))
        else:
            formatted.append(p)
    return formatted


def get_inference_session(
    model_path: str,
    providers: Optional[List[Any]] = None,
    session_options: Optional[onnxruntime.SessionOptions] = None
) -> onnxruntime.InferenceSession:
    """
    Retrieves a cached InferenceSession or creates and registers a new one.
    Prevents redundant model re-instantiation and memory bloat.
    Gracefully falls back to CPU if GPU providers lack runtime libraries or drivers.
    """
    global _VERIFIED_PROVIDERS
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model file not found at: {model_path}")

    prov_list = providers if providers is not None else get_default_providers()
    prov_key = make_provider_cache_key(prov_list)
    thread_key = _EXECUTION_THREAD_COUNT if session_options is None else None
    cache_key = (os.path.abspath(model_path), prov_key, thread_key)

    if cache_key in _SESSION_CACHE:
        return _SESSION_CACHE[cache_key]

    has_dml = any(p == 'DmlExecutionProvider' or (isinstance(p, tuple) and p[0] == 'DmlExecutionProvider') for p in prov_list)
    opts = session_options or create_optimized_session_options(use_dml=has_dml)
    formatted_providers = _format_providers(prov_list)

    try:
        session = onnxruntime.InferenceSession(model_path, sess_options=opts, providers=formatted_providers)
    except Exception as e:
        # Fallback to CPU if hardware provider initialization fails (CUDA/DML/OpenVINO GPU)
        has_accel = any(
            (p in {'CUDAExecutionProvider', 'DmlExecutionProvider', 'OpenVINOExecutionProvider'})
            or (isinstance(p, tuple) and p[0] in {'CUDAExecutionProvider', 'DmlExecutionProvider', 'OpenVINOExecutionProvider'})
            for p in prov_list
        )
        if has_accel:
            if providers is None:
                _VERIFIED_PROVIDERS = ['CPUExecutionProvider']
            session = onnxruntime.InferenceSession(model_path, sess_options=opts, providers=['CPUExecutionProvider'])
        else:
            raise e

    _SESSION_CACHE[cache_key] = session
    return session




def release_session(model_path: Optional[str]) -> None:
    """Releases cached ONNX sessions for a specific model path to free RAM/VRAM."""
    if not model_path:
        return
    target_path = os.path.abspath(model_path)
    keys_to_remove = [k for k in _SESSION_CACHE if k[0] == target_path]
    if keys_to_remove:
        for k in keys_to_remove:
            _SESSION_CACHE.pop(k, None)
        gc.collect()


def clear_session_cache() -> None:
    """Clears all cached ONNX sessions and frees allocated memory."""
    global _SESSION_CACHE
    _SESSION_CACHE.clear()
    gc.collect()


def free_memory() -> None:
    """Triggers Python garbage collection and clears caches."""
    gc.collect()
