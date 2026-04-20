import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from tts.generate import DEFAULT_MODEL, generate_audio, parse_args


class TestGenerateArgs(unittest.TestCase):
    def test_model_defaults_to_mlx_community_voxcpm2_8bit(self):
        test_args = ["--text", "hello"]

        with patch.object(sys, "argv", ["generate.py"] + test_args):
            args = parse_args()

        self.assertEqual(args.model, DEFAULT_MODEL)

    def test_verbose_is_enabled_by_default(self):
        test_args = ["--text", "hello"]

        with patch.object(sys, "argv", ["generate.py"] + test_args):
            args = parse_args()

        self.assertTrue(args.verbose)

    def test_quiet_disables_generation_stats(self):
        test_args = ["--text", "hello", "--quiet"]

        with patch.object(sys, "argv", ["generate.py"] + test_args):
            args = parse_args()

        self.assertFalse(args.verbose)

    def test_prompt_audio_arguments_are_parsed(self):
        test_args = [
            "--text",
            "continued text",
            "--prompt_text",
            "previous text",
            "--prompt_audio",
            "previous.wav",
            "--cfg_scale",
            "2.0",
            "--ddpm_steps",
            "10",
        ]

        with patch.object(sys, "argv", ["generate.py"] + test_args):
            args = parse_args()

        self.assertEqual(args.prompt_text, "previous text")
        self.assertEqual(args.prompt_audio, "previous.wav")
        self.assertEqual(args.cfg_scale, 2.0)
        self.assertEqual(args.ddpm_steps, 10)

    def test_prompt_audio_requires_prompt_text(self):
        test_args = [
            "--text",
            "continued text",
            "--prompt_audio",
            "previous.wav",
        ]

        with patch.object(sys, "argv", ["generate.py"] + test_args):
            with self.assertRaises(SystemExit) as exc:
                parse_args()

        self.assertEqual(exc.exception.code, 2)


class TestGenerateAudio(unittest.TestCase):
    @staticmethod
    def _result(audio, sample_rate=48000):
        return SimpleNamespace(
            audio=mx.array(audio),
            sample_rate=sample_rate,
            audio_duration="00:00:00.100",
            token_count=3,
            real_time_factor=1.0,
        )

    @patch("builtins.print")
    @patch("tts.generate.os.path.exists", return_value=True)
    @patch("tts.generate.audio_write")
    def test_generate_audio_passes_voxcpm2_conditioning_paths(
        self, mock_audio_write, _mock_exists, _mock_print
    ):
        class DummyModel:
            def __init__(self):
                self.called = None

            def generate(self, **kwargs):
                self.called = kwargs
                return [TestGenerateAudio._result([0.1, 0.2])]

        model = DummyModel()

        outputs = generate_audio(
            text="new text",
            model=model,
            ref_audio="speaker.wav",
            prompt_text="previous text",
            prompt_audio="previous.wav",
            cfg_scale=2.0,
            ddpm_steps=10,
            seed=123,
            verbose=False,
        )

        self.assertEqual(outputs, ["audio_000.wav"])
        self.assertEqual(model.called["text"], "new text")
        self.assertEqual(model.called["ref_audio"], "speaker.wav")
        self.assertEqual(model.called["prompt_text"], "previous text")
        self.assertEqual(model.called["prompt_audio"], "previous.wav")
        self.assertEqual(model.called["cfg_scale"], 2.0)
        self.assertEqual(model.called["ddpm_steps"], 10)
        self.assertEqual(model.called["rng_seed"], 123)

        mock_audio_write.assert_called_once()
        args, kwargs = mock_audio_write.call_args
        self.assertEqual(args[0], "audio_000.wav")
        np.testing.assert_allclose(np.array(args[1]), np.array([0.1, 0.2]))
        self.assertEqual(args[2], 48000)
        self.assertEqual(kwargs["format"], "wav")

    @patch("tts.generate.audio_write")
    def test_generate_audio_rejects_unpaired_prompt_audio(self, mock_audio_write):
        class DummyModel:
            def generate(self, **kwargs):
                return [TestGenerateAudio._result([0.1, 0.2])]

        with self.assertRaisesRegex(ValueError, "prompt_audio and prompt_text"):
            generate_audio(
                text="continuation",
                model=DummyModel(),
                prompt_audio="previous.wav",
                verbose=False,
            )

        mock_audio_write.assert_not_called()

    @patch("tts.generate.os.makedirs")
    @patch("tts.generate.audio_write")
    def test_generate_audio_uses_output_path_and_prefix(
        self, mock_audio_write, mock_makedirs
    ):
        class DummyModel:
            def generate(self, **kwargs):
                return [TestGenerateAudio._result([0.1, 0.2])]

        outputs = generate_audio(
            text="hello",
            model=DummyModel(),
            output_path="./out",
            file_prefix="voice",
            audio_format="flac",
            verbose=False,
        )

        self.assertEqual(outputs, ["./out/voice_000.flac"])
        mock_makedirs.assert_called_once_with("./out", exist_ok=True)
        mock_audio_write.assert_called_once()
        self.assertEqual(mock_audio_write.call_args.args[0], "./out/voice_000.flac")


if __name__ == "__main__":
    unittest.main()
