import glob
import json
from pathlib import Path
from typing import Optional, Union

import mlx.core as mx
import mlx.nn as nn
from huggingface_hub import snapshot_download

DEFAULT_ALLOW_PATTERNS = [
    "*.json",
    "*.safetensors",
    "*.model",
    "*.tiktoken",
    "*.txt",
    "*.yaml",
    "*.npz",
    "audiovae.safetensors",
    "audiovae.pth",
]


def _is_local_path(path: str) -> bool:
    return (
        path.startswith(".")
        or path.startswith("/")
        or path.startswith("~")
        or (len(path) > 1 and path[1] == ":")
    )


def get_model_path(
    path_or_hf_repo: Union[str, Path],
    revision: Optional[str] = None,
    force_download: bool = False,
    allow_patterns: Optional[list[str]] = None,
) -> Path:
    path_or_hf_repo = str(path_or_hf_repo)
    model_path = Path(path_or_hf_repo).expanduser()

    if model_path.exists():
        return model_path
    if _is_local_path(path_or_hf_repo):
        raise FileNotFoundError(f"Local path not found: {path_or_hf_repo}")

    return Path(
        snapshot_download(
            path_or_hf_repo,
            revision=revision,
            allow_patterns=allow_patterns or DEFAULT_ALLOW_PATTERNS,
            force_download=force_download,
        )
    )


def load_config(model_path: Union[str, Path], **kwargs) -> dict:
    if isinstance(model_path, str):
        model_path = get_model_path(model_path, **kwargs)
    model_path = Path(model_path)

    config_file = model_path / "config.json"
    if not config_file.exists():
        raise FileNotFoundError(f"Config not found at {model_path}")

    with open(config_file, encoding="utf-8") as f:
        return json.load(f)


def load_weights(model_path: Union[str, Path]) -> dict:
    model_path = Path(model_path)
    weight_files = sorted(glob.glob(str(model_path / "*.safetensors")))
    if not weight_files:
        weight_files = sorted(glob.glob(str(model_path / "*.npz")))
    if not weight_files:
        raise FileNotFoundError(f"No safetensors or npz weights found in {model_path}")

    weights = {}
    for weight_file in weight_files:
        if Path(weight_file).name == "audiovae.safetensors":
            continue
        weights.update(mx.load(weight_file))
    return weights


def apply_quantization(
    model: nn.Module,
    config: dict,
    weights: dict,
    model_quant_predicate=None,
) -> None:
    quantization = config.get("quantization")
    if quantization is None:
        return

    group_size = quantization.get("group_size", 64)

    def class_predicate(path, module):
        if not hasattr(module, "to_quantized"):
            return False
        if hasattr(module, "weight") and module.weight.shape[-1] % group_size != 0:
            return False
        if model_quant_predicate is not None:
            predicate_result = model_quant_predicate(path, module)
            if isinstance(predicate_result, dict):
                return predicate_result
            if not predicate_result:
                return False
        if path in quantization:
            return quantization[path]
        return f"{path}.scales" in weights

    nn.quantize(
        model,
        group_size=group_size,
        bits=quantization["bits"],
        mode=quantization.get("mode", "affine"),
        class_predicate=class_predicate,
    )
