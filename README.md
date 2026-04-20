# voxcpm2-mlx

VoxCPM2-only MLX inference project.

This branch removes the previous multi-model TTS/STT/STS/UI surface and keeps only
the code required to load and run VoxCPM2 models.

## Install

```bash
uv sync
```

Default model: `mlx-community/VoxCPM2-8bit`

## Generate Speech

```bash
uv run python main.py \
  --text "Hello from VoxCPM2." \
  --output_path outputs
```

Equivalent console script:

```bash
uv run voxcpm2-mlx \
  --text "Hello from VoxCPM2." \
  --output_path outputs
```

## Voice Cloning

VoxCPM2 uses a reference-only prefix, so no reference transcript or STT fallback is
required.

```bash
uv run python main.py \
  --text "Generate this sentence with the reference speaker." \
  --ref_audio speaker.wav \
  --output_path outputs
```

## Continuation

Provide prompt audio and its transcript together.

```bash
uv run python main.py \
  --prompt_audio previous.wav \
  --prompt_text "This is the previous sentence." \
  --text " This continues naturally from the prompt." \
  --output_path outputs
```

Reference cloning and continuation can be combined:

```bash
uv run python main.py \
  --ref_audio speaker.wav \
  --prompt_audio previous.wav \
  --prompt_text "This is the previous sentence." \
  --text " This continues with the cloned speaker." \
  --output_path outputs
```

## Voice Design

```bash
uv run python main.py \
  --instruct "calm female voice, soft tone" \
  --text "A short generated sentence." \
  --output_path outputs
```

## Python API

```python
from tts.utils import load_model

model = load_model("mlx-community/VoxCPM2-8bit")

for result in model.generate(
    text="Hello from VoxCPM2.",
    ref_audio="speaker.wav",
    cfg_scale=2.0,
    ddpm_steps=10,
):
    print(result.sample_rate, result.audio.shape)
```

## Scope

Kept code:

- VoxCPM2 model implementation
- VoxCPM2 config, MiniCPM backbone, DiT, encoder, and AudioVAE
- Minimal Hugging Face/MLX loader
- Minimal audio read/write utilities
- Minimal CLI and tests

Removed code:

- Other TTS model families
- STT, STS, VAD, LID, server, conversion, docs, and UI
- Generic multi-model discovery and fallback code

## Development

```bash
uv run pytest
```
