import argparse
import os
import sys
from pathlib import Path
from typing import Optional, Union

import mlx.nn as nn
import numpy as np

from audio_io import write as audio_write

from .utils import load_model


DEFAULT_MODEL = "mlx-community/VoxCPM2-8bit"


def _validate_audio_path(path: Optional[str], label: str) -> None:
    if path is not None and not os.path.exists(path):
        raise FileNotFoundError(f"{label} audio file not found: {path}")


def generate_audio(
    text: str,
    model: Optional[Union[str, nn.Module]] = None,
    max_tokens: int = 2000,
    instruct: Optional[str] = None,
    ref_audio: Optional[str] = None,
    prompt_text: Optional[str] = None,
    prompt_audio: Optional[str] = None,
    cfg_scale: Optional[float] = None,
    ddpm_steps: Optional[int] = None,
    warmup_patches: int = 0,
    streaming_prefix_len: int = 4,
    seed: Optional[int] = None,
    output_path: Optional[str] = None,
    file_prefix: str = "audio",
    audio_format: str = "wav",
    verbose: bool = True,
    **kwargs,
) -> list[str]:
    if model is None:
        raise ValueError("Model path or model instance must be provided.")
    if (prompt_audio is None) != (prompt_text is None):
        raise ValueError(
            "prompt_audio and prompt_text must both be provided or both be None"
        )

    _validate_audio_path(ref_audio, "Reference")
    _validate_audio_path(prompt_audio, "Prompt")

    if isinstance(model, (str, Path)):
        model = load_model(model_path=model)

    if output_path:
        os.makedirs(output_path, exist_ok=True)
        file_prefix = os.path.join(output_path, file_prefix)

    if verbose:
        if instruct is not None:
            print(f"Instruct: {instruct}")
        print(f"Text: {text}")
        if ref_audio is not None:
            print(f"Reference audio: {ref_audio}")
        if prompt_audio is not None:
            print(f"Prompt audio: {prompt_audio}")

    results = model.generate(
        text=text,
        max_tokens=max_tokens,
        ref_audio=ref_audio,
        prompt_text=prompt_text,
        prompt_audio=prompt_audio,
        cfg_scale=cfg_scale,
        ddpm_steps=ddpm_steps,
        instruct=instruct,
        rng_seed=seed,
        warmup_patches=warmup_patches,
        streaming_prefix_len=streaming_prefix_len,
        **kwargs,
    )

    output_files = []
    for index, result in enumerate(results):
        file_name = f"{file_prefix}_{index:03d}.{audio_format}"
        audio_write(
            file_name,
            np.array(result.audio),
            result.sample_rate,
            format=audio_format,
        )
        output_files.append(file_name)

        if verbose:
            print(f"Saved: {file_name}")
            print(f"Duration: {result.audio_duration}")
            print(f"Prompt tokens: {result.token_count}")
            print(f"Real-time factor: {result.real_time_factor:.2f}x")

    return output_files


def parse_args():
    parser = argparse.ArgumentParser(description="Generate audio with VoxCPM2.")
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Model path or repo ID (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Text to generate. If omitted, stdin is used.",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=2000,
        help="Maximum number of audio tokens to generate.",
    )
    parser.add_argument(
        "--instruct",
        type=str,
        default=None,
        help="Voice design instruction, e.g. emotion, accent, age, or style.",
    )
    parser.add_argument(
        "--ref_audio",
        type=str,
        default=None,
        help="Reference audio for VoxCPM2 voice cloning.",
    )
    parser.add_argument(
        "--prompt_text",
        type=str,
        default=None,
        help="Transcript of prompt audio for continuation.",
    )
    parser.add_argument(
        "--prompt_audio",
        type=str,
        default=None,
        help="Prompt audio for continuation.",
    )
    parser.add_argument(
        "--cfg_scale",
        type=float,
        default=None,
        help="Classifier-free guidance scale.",
    )
    parser.add_argument(
        "--ddpm_steps",
        type=int,
        default=None,
        help="Diffusion sampling steps.",
    )
    parser.add_argument(
        "--warmup_patches",
        type=int,
        default=0,
        help="Warmup patches used by VoxCPM2 voice design.",
    )
    parser.add_argument(
        "--streaming_prefix_len",
        type=int,
        default=4,
        help="Continuation prefix length in latent patches.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Directory path for output files.",
    )
    parser.add_argument(
        "--file_prefix",
        type=str,
        default="audio",
        help="Output file name prefix.",
    )
    parser.add_argument(
        "--audio_format",
        type=str,
        default="wav",
        help="Output audio format.",
    )
    verbose_group = parser.add_mutually_exclusive_group()
    verbose_group.add_argument(
        "--verbose",
        dest="verbose",
        action="store_true",
        help="Print generation stats (default).",
    )
    verbose_group.add_argument(
        "--quiet",
        dest="verbose",
        action="store_false",
        help="Suppress generation stats.",
    )
    parser.set_defaults(verbose=True)

    args = parser.parse_args()

    if (args.prompt_audio is None) != (args.prompt_text is None):
        parser.error("--prompt_audio and --prompt_text must be provided together")

    if args.text is None:
        if not sys.stdin.isatty():
            args.text = sys.stdin.read().strip()
        else:
            print("Please enter the text to generate:")
            args.text = input("> ").strip()

    return args


def main():
    args = parse_args()
    return generate_audio(**vars(args))


if __name__ == "__main__":
    main()
