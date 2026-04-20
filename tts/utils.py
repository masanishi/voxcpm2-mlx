from pathlib import Path
from typing import Any, Union

import mlx.core as mx
import mlx.nn as nn

from utils import (
    apply_quantization,
    get_model_path,
    load_config,
    load_weights,
)

from .models.voxcpm2 import Model, ModelArgs


DOWNLOAD_KWARGS = ("revision", "force_download", "allow_patterns")


def _extract_download_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    return {key: kwargs[key] for key in DOWNLOAD_KWARGS if key in kwargs}


def load_model(
    model_path: Union[str, Path],
    lazy: bool = False,
    strict: bool = True,
    **kwargs: Any,
) -> nn.Module:
    model_path = get_model_path(model_path, **_extract_download_kwargs(kwargs))
    config = load_config(model_path)
    config["model_path"] = str(model_path)

    args = ModelArgs.from_dict(config)
    model = Model(args)

    weights = load_weights(model_path)
    if hasattr(model, "sanitize"):
        weights = model.sanitize(weights)

    apply_quantization(
        model,
        config,
        weights,
        getattr(model, "model_quant_predicate", None),
    )
    model.load_weights(list(weights.items()), strict=strict)

    if not lazy:
        mx.eval(model.parameters())
    model.eval()

    post_load_hook = getattr(Model, "post_load_hook", None)
    if post_load_hook is not None:
        model = post_load_hook(model, model_path)

    return model


def load(
    model_path: Union[str, Path],
    lazy: bool = False,
    strict: bool = True,
    **kwargs: Any,
) -> nn.Module:
    return load_model(model_path, lazy=lazy, strict=strict, **kwargs)
