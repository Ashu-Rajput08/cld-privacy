"""Offline compatibility checks using real Hub, tokenizer and model APIs."""

import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cld import Finding, load_filter
from cld import release


class CompatibilityTests(unittest.TestCase):

    def test_package_version(self):
        import tomllib
        import cld

        with (Path(__file__).resolve().parents[1] / "pyproject.toml").open("rb") as stream:
            self.assertEqual(
                cld.__version__,
                tomllib.load(stream)["project"]["version"]
            )

    def test_shared_token_offset(self):
        from cld.minilm import decode

        predictions = [
            (0, 1, "B-PERSON"),
            (0, 4, "B-EMAIL")
        ]

        self.assertEqual(
            decode("test", predictions),
            (Finding(0, 4, "EMAIL"),)
        )

    def test_cached_inference(self):
        from transformers import (
            BertConfig,
            BertForTokenClassification,
            XLMRobertaTokenizer
        )

        revision = "a" * 40

        with TemporaryDirectory() as cache, patch(
            "huggingface_hub.constants.HF_HUB_CACHE", cache
        ):

            def load():
                return load_filter(
                    repo_id="test/cld",
                    revision=revision,
                    local_files_only=True
                )

            with self.assertRaises(FileNotFoundError):
                load()

            directory = (
                Path(cache)
                / "models--test--cld"
                / "snapshots"
                / revision
                / "phase71"
            )

            directory.mkdir(parents=True)

            tokenizer = XLMRobertaTokenizer()
            tokenizer.save_pretrained(directory)

            config = BertConfig(
                vocab_size=len(tokenizer),
                hidden_size=8,
                num_hidden_layers=1,
                num_attention_heads=1,
                intermediate_size=16,
                num_labels=81
            )

            config.id2label.update({
                0: "O",
                1: "I-EMAIL"
            })

            config.label2id = {
                name: i for i, name in config.id2label.items()
            }

            model = BertForTokenClassification(config)

            # Force a single predictable span across non-special tokens.
            model.classifier.weight.detach().zero_()
            model.classifier.bias.detach().zero_()[1] = 1

            model.save_pretrained(directory)

            manifest = {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in directory.iterdir()
            }

            with patch.object(release, "FILES", manifest):
                detector = load()

                texts = [
                    "हिंदी test",
                    "word " * 160 + "end"
                ]

                expected = [
                    (Finding(0, len(text), "EMAIL"),)
                    for text in texts
                ]

                self.assertEqual(
                    detector.model.predict(texts, batch_size=2),
                    expected
                )

                # Corrupted model files must fail verification.
                (directory / "config.json").write_text("{}")

                with self.assertRaisesRegex(ValueError, "config.json"):
                    load()

    @unittest.skipUnless(
        os.getenv("CLD_TEST_CHECKPOINT"),
        "set CLD_TEST_CHECKPOINT to Phase 7.1"
    )
    def test_release_inference(self):
        directory = Path(os.environ["CLD_TEST_CHECKPOINT"])

        release.verify_checkpoint(directory)

        detector = load_filter(directory)

        text = "मेरा email mira@example.org है। OTP: 412653"

        self.assertEqual(
            detector.protect(text).text,
            "मेरा email [EMAIL_1] है। OTP: [OTP_1]"
        )

        self.assertFalse(
            detector.detect(
                "Recipe ke liye 250 grams flour chahiye."
            )
        )

        prefix = "hello " * 180

        self.assertEqual(
            detector.protect(
                prefix + "Email me at mira@example.org"
            ).text,
            prefix + "Email me at [EMAIL_1]"
        )
