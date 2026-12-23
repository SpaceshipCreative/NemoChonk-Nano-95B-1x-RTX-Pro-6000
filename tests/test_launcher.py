"""Offline tests: never invoke a real Docker daemon or inference service."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Launcher(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.calls = self.root / "calls"
        self.env = {
            "PATH": str(self.root) + os.pathsep + os.environ["PATH"],
            "MODEL_DIR": str(self.root),
            "CACHE_DIR": str(self.root / "cache"),
            "CALLS": str(self.calls),
        }
        for name in ("params.json", "tekken.json", "one.safetensors"):
            (self.root / name).write_text("{}")
        (self.root / "consolidated.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"w": "one.safetensors"}})
        )
        for name, code in {
            "curl": "exit 0",
            "docker": """
printf '%s\\n' "$*" >> "$CALLS"
case "$1 $2" in
  'container inspect') test "$EXISTS" = yes ;;
  'image inspect') test "$MISSING" != yes ;;
  'run -d') exit 0 ;;
  'logs '*) printf 'MarlinExperts\\n' ;;
  'build '*) exit 0 ;;
  *) exit 77 ;;
esac
""",
        }.items():
            tool = self.root / name
            tool.write_text("#!/bin/sh\n" + code + "\n")
            tool.chmod(0o755)

    def launch(self, script="serve.sh", **env):
        result = subprocess.run(
            ["bash", str(ROOT / "scripts" / script)],
            env={**self.env, **env},
            check=False,
            capture_output=True,
            text=True,
            timeout=6,
        )
        return result, self.calls.read_text() if self.calls.exists() else ""

    def test_never_removes_existing(self):
        result, calls = self.launch(EXISTS="yes")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("rm -f", calls)
        self.assertNotIn("run -d", calls)

    def test_missing_image(self):
        result, calls = self.launch(MISSING="yes")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("run -d", calls)

    def test_missing_shard(self):
        (self.root / "one.safetensors").unlink()
        result, calls = self.launch()
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("run -d", calls)

    def test_safe_defaults(self):
        result, calls = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        for flag in (
            "-p 127.0.0.1:30000:30000",
            "--prefix-match-unit 64",
            "--enable-mamba-shared-prefix-checkpoint",
            "VLLM_MOET_ZPLANE_LMHEAD=0",
            "VLLM_MOET_ZPLANE_BF16=0",
        ):
            self.assertIn(flag, calls)

    def test_head_switch(self):
        result, calls = self.launch(VLLM_MOET_ZPLANE_LMHEAD="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("VLLM_MOET_ZPLANE_LMHEAD=1", calls)

    def test_old_head_switch_forwarded(self):
        result, calls = self.launch(VLLM_MOET_ZPLANE_BF16_HEAD="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("VLLM_MOET_ZPLANE_LMHEAD=1", calls)

    def test_build_targets(self):
        result, calls = self.launch("build.sh", TARGET="stock")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--target stock", calls)
        self.assertIn("sm120-stock", calls)
        result, calls = self.launch("build.sh")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--target final", calls)
        self.assertIn("sm120-unified3", calls)
