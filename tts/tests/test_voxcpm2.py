import unittest
from unittest.mock import patch

import mlx.core as mx


def _tiny_voxcpm2_args():
    from tts.models.voxcpm2.config import (
        AudioVAEConfig,
        CFMConfig,
        DiTConfig,
        EncoderConfig,
        LMConfig,
        ModelArgs,
    )

    lm = LMConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        vocab_size=128,
        use_mup=False,
        scale_emb=12,
        scale_depth=1.4,
        dim_model_base=256,
        rope_long_factor=[1.0] * 8,
        rope_short_factor=[1.0] * 8,
    )
    return ModelArgs(
        lm_config=lm,
        encoder_config=EncoderConfig(
            hidden_dim=64,
            ffn_dim=128,
            num_heads=4,
            num_layers=2,
        ),
        dit_config=DiTConfig(
            hidden_dim=64,
            ffn_dim=128,
            num_heads=4,
            num_layers=2,
            cfm_config=CFMConfig(),
        ),
        audio_vae_config=AudioVAEConfig(
            encoder_dim=16,
            encoder_rates=[2],
            latent_dim=16,
            decoder_dim=32,
            decoder_rates=[2],
            depthwise=True,
            sample_rate=16000,
            out_sample_rate=48000,
            sr_bin_boundaries=[20000, 30000, 40000],
        ),
        patch_size=2,
        feat_dim=16,
        scalar_quantization_latent_dim=16,
        scalar_quantization_scale=9,
        residual_lm_num_layers=1,
        residual_lm_no_rope=True,
    )


class _ChineseTokenizer:
    vocab = {"你好": 100, "世界": 101, "你": 1, "好": 2, "世": 3, "界": 4}

    def tokenize(self, text, **kwargs):
        return ["你好", "世界"]

    def convert_tokens_to_ids(self, tokens):
        return [self.vocab[token] for token in tokens]


class TestVoxCPM2Config(unittest.TestCase):
    def test_default_quality_flags_match_hf_config(self):
        from tts.models.voxcpm2.config import LMConfig, ModelArgs

        self.assertFalse(LMConfig().use_mup)
        self.assertTrue(ModelArgs().residual_lm_no_rope)
        self.assertEqual(ModelArgs().audio_vae_config.sample_rate, 16000)
        self.assertEqual(ModelArgs().audio_vae_config.out_sample_rate, 48000)

    def test_from_dict_parses_real_config_shape(self):
        from tts.models.voxcpm2.config import ModelArgs

        config = ModelArgs.from_dict(
            {
                "lm_config": {
                    "hidden_size": 2048,
                    "num_hidden_layers": 28,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 2,
                    "intermediate_size": 6144,
                    "vocab_size": 73448,
                    "rms_norm_eps": 1e-5,
                    "rope_theta": 10000,
                    "kv_channels": 128,
                    "rope_scaling": {
                        "type": "longrope",
                        "long_factor": [1.0] * 64,
                        "short_factor": [1.0] * 64,
                        "original_max_position_embeddings": 32768,
                    },
                },
                "encoder_config": {
                    "hidden_dim": 1024,
                    "ffn_dim": 4096,
                    "num_heads": 16,
                    "num_layers": 8,
                    "kv_channels": 64,
                },
                "dit_config": {
                    "hidden_dim": 1024,
                    "ffn_dim": 4096,
                    "num_heads": 16,
                    "num_layers": 8,
                    "kv_channels": 64,
                    "mean_mode": True,
                    "cfm_config": {"solver": "euler"},
                },
                "audio_vae_config": {
                    "sample_rate": 16000,
                    "out_sample_rate": 48000,
                    "encoder_rates": [2],
                    "decoder_rates": [2],
                },
                "residual_lm_no_rope": True,
                "model_path": "/tmp/voxcpm2",
            }
        )

        self.assertEqual(config.lm_config.kv_channels, 128)
        self.assertEqual(config.encoder_config.kv_channels, 64)
        self.assertEqual(config.dit_config.kv_channels, 64)
        self.assertTrue(config.dit_config.dit_mean_mode)
        self.assertTrue(config.residual_lm_no_rope)
        self.assertEqual(config.audio_vae_config.out_sample_rate, 48000)
        self.assertEqual(config.model_path, "/tmp/voxcpm2")


class TestVoxCPM2Loader(unittest.TestCase):
    @patch("tts.utils.load_model")
    def test_load_is_alias_of_load_model(self, mock_load_model):
        sentinel = object()
        mock_load_model.return_value = sentinel

        from tts.utils import load

        result = load("mlx-community/VoxCPM2-8bit", lazy=True, strict=False)

        self.assertIs(result, sentinel)
        mock_load_model.assert_called_once_with(
            "mlx-community/VoxCPM2-8bit", lazy=True, strict=False
        )


class TestVoxCPM2Tokenizer(unittest.TestCase):
    def test_mask_multichar_chinese_tokens_splits_cjk_vocab_tokens(self):
        from tts.models.voxcpm2.voxcpm2 import mask_multichar_chinese_tokens

        wrapped = mask_multichar_chinese_tokens(_ChineseTokenizer())

        self.assertEqual(wrapped.tokenize("你好世界"), ["你", "好", "世", "界"])
        self.assertEqual(wrapped.encode("你好世界"), [1, 2, 3, 4])


class TestVoxCPM2AudioVAE(unittest.TestCase):
    def test_encode_decode_shape(self):
        from tts.models.voxcpm2.audio_vae import AudioVAE
        from tts.models.voxcpm2.config import AudioVAEConfig

        cfg = AudioVAEConfig(
            encoder_dim=16,
            encoder_rates=[2],
            latent_dim=16,
            decoder_dim=32,
            decoder_rates=[2],
            sample_rate=16000,
            out_sample_rate=48000,
            sr_bin_boundaries=[20000, 30000, 40000],
        )
        vae = AudioVAE(cfg)
        mx.eval(vae.parameters())

        audio = mx.random.normal((1, 32, 1))
        z = vae.encode(audio, sample_rate=16000)
        out = vae.decode(z, sr_cond=mx.array([48000], dtype=mx.int32))

        self.assertEqual(z.ndim, 3)
        self.assertEqual(out.ndim, 2)
        self.assertEqual(out.shape[0], 1)
        self.assertGreater(out.shape[1], 0)

    def test_sample_rate_condition_scale_bias_starts_as_identity(self):
        from tts.models.voxcpm2.audio_vae import SampleRateConditionLayer

        layer = SampleRateConditionLayer(
            input_dim=4,
            sr_bin_buckets=4,
            cond_type="scale_bias",
        )

        mx.eval(layer.parameters())
        self.assertTrue(bool(mx.all(layer.scale_embed.weight == 1).item()))
        self.assertTrue(bool(mx.all(layer.bias_embed.weight == 0).item()))


class TestVoxCPM2Model(unittest.TestCase):
    def test_init_and_sample_rate(self):
        from tts.models.voxcpm2.voxcpm2 import Model

        model = Model(_tiny_voxcpm2_args())
        mx.eval(model.parameters())

        self.assertEqual(model.sample_rate, 48000)
        self.assertEqual(model.model_type, "voxcpm2")
        self.assertFalse(model.requires_ref_text)
        self.assertTrue(model.accepts_audio_paths)
        self.assertIsNotNone(model.fusion_concat_proj)

    def test_ref_prefix_matches_voxcpm2_reference_only_layout(self):
        from tts.models.voxcpm2.voxcpm2 import Model

        model = Model(_tiny_voxcpm2_args())
        ref_feat = mx.ones((3, model.patch_size, model.audio_vae.latent_dim))

        tokens, feats, text_mask, audio_mask = model._make_ref_prefix(ref_feat)

        self.assertEqual(tokens.tolist(), [103, 0, 0, 0, 104])
        self.assertEqual(feats.shape, (5, model.patch_size, model.audio_vae.latent_dim))
        self.assertEqual(text_mask.tolist(), [1.0, 0.0, 0.0, 0.0, 1.0])
        self.assertEqual(audio_mask.tolist(), [0.0, 1.0, 1.0, 1.0, 0.0])

    def test_generate_rejects_unpaired_prompt_audio(self):
        from tts.models.voxcpm2.voxcpm2 import Model

        model = Model(_tiny_voxcpm2_args())

        with self.assertRaisesRegex(ValueError, "prompt_audio and prompt_text"):
            next(model.generate(text="hello", prompt_audio="previous.wav"))

    def test_sanitize_populates_rope_and_strips_sr_boundaries(self):
        from tts.models.voxcpm2.voxcpm2 import Model

        model = Model(_tiny_voxcpm2_args())
        weights = {
            "audio_vae.decoder._sr_boundaries": mx.array(
                [20000, 30000, 40000], dtype=mx.int32
            )
        }

        sanitized = model.sanitize(weights)
        rope_keys = [k for k in sanitized if "rope" in k]

        self.assertNotIn("audio_vae.decoder._sr_boundaries", sanitized)
        self.assertGreater(len(rope_keys), 0)


if __name__ == "__main__":
    unittest.main()
