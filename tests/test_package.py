import os
from pathlib import Path
import sys
import types
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from cld import Finding, HybridFilter, ModelFilter, RulesFilter, load_filter


class PackageTests(unittest.TestCase):
    def test_rules_are_standalone(self):
        with patch.dict(sys.modules, {"torch": None, "transformers": None}):
            detector = load_filter(mode="rules")
            self.assertIsInstance(detector, RulesFilter)
            self.assertEqual(detector.protect("OTP 4123").text, "OTP [OTP_1]")
            with self.assertRaises(TypeError):
                detector.detect(None)

    def test_default_does_not_add_rules(self):
        with patch("cld.minilm.MiniLM") as cls:
            cls.return_value.predict.return_value = [(Finding(0,4,"PERSON"),)]
            model = load_filter(".")
            self.assertIsInstance(model, ModelFilter)
            text = "Mira OTP 4123"
            self.assertEqual(model.protect(text).text, "[PERSON_1] OTP 4123")
            hybrid = load_filter(".",mode="hybrid")
            self.assertIsInstance(hybrid, HybridFilter)
            self.assertEqual(hybrid.protect(text).text,"[PERSON_1] OTP [OTP_1]")

    def test_no_silent_fallback(self):
        with self.assertRaises(ValueError):
            load_filter(mode="unknown")
        with self.assertRaises(ValueError):
            load_filter(".",repo_id="example/repo")
        with self.assertRaises(FileNotFoundError):
            load_filter("missing-weights.zip")

    def setUp(self):
        from cld.release import FILES
        self.snapshot = Path(self.enterContext(TemporaryDirectory()))
        for name in FILES:
            (self.snapshot/name).touch()
        self.download = Mock(return_value=self.snapshot)
        self.enterContext(patch.dict(sys.modules, {
            "huggingface_hub":types.SimpleNamespace(snapshot_download=self.download),
            "huggingface_hub.errors":types.SimpleNamespace(LocalEntryNotFoundError=FileNotFoundError),
        }))
        self.enterContext(patch.dict(os.environ,CLD_MODEL_REPO=""))

    def test_explicit_cached_repo(self):
        with patch("cld.minilm.MiniLM"), patch("cld.release.verify_checkpoint") as verify:
            load_filter(repo_id="example/repo", revision="release",local_files_only=True)
            verify.assert_called_once_with(self.snapshot)
            self.assertTrue(self.download.call_args.kwargs["local_files_only"])
            self.assertEqual(self.download.call_args.kwargs["revision"], "release")

    def test_first_use_then_offline(self):
        self.download.side_effect = [FileNotFoundError(), self.snapshot, self.snapshot]
        with patch("cld.minilm.MiniLM"), \
             patch("cld.release.verify_checkpoint") as verify:
            self.assertIsInstance(load_filter(),ModelFilter)
            self.assertIsInstance(load_filter(mode="hybrid"),HybridFilter)
            self.assertEqual(verify.call_count,2)
        self.assertEqual([c.kwargs["local_files_only"] for c in self.download.call_args_list],
                         [True,False,True])
        self.assertEqual(self.download.call_args.kwargs["repo_id"],"ashuraj08/cld-privacy")

    def test_nested_snapshot(self):
        from cld.release import FILES
        nested = self.snapshot/"phase71"
        nested.mkdir()
        for name in FILES:
            (self.snapshot/name).rename(nested/name)
        with patch("cld.minilm.MiniLM") as model, patch("cld.release.verify_checkpoint") as verify:
            load_filter()
            verify.assert_called_once_with(nested)
            model.assert_called_once_with(nested,"cpu")
            self.assertIn("phase71/model.safetensors",self.download.call_args.kwargs["allow_patterns"])

    def test_incomplete_snapshot(self):
        (self.snapshot/"config.json").unlink()
        with self.assertRaises(FileNotFoundError):
            load_filter(local_files_only=True)
        self.download.assert_called_once()

    def test_cache_only_and_tampering(self):
        self.download.side_effect = FileNotFoundError()
        with self.assertRaises(FileNotFoundError):
            load_filter(repo_id="example/repo",local_files_only=True)
        self.download.assert_called_once()
        self.download.side_effect = None
        with patch("cld.release.verify_checkpoint",side_effect=ValueError("bad hash")), \
             self.assertRaises(ValueError):
            load_filter(repo_id="example/repo")
        self.assertEqual(self.download.call_count,2)

    def test_no_download_for_local_or_rules(self):
        with patch("cld.minilm.MiniLM"):
            load_filter(".")
            load_filter(mode="rules")
        self.download.assert_not_called()
