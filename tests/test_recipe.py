"""Unit checks for HTTP validation, comparison integrity and archived claims."""

import contextlib
import copy
import io
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import compare
import nemo_exact
import nemo_http
import verify


class Parser(unittest.TestCase):
    token = b'data: {"choices":[{"delta":{"reasoning":"token"}}]}'
    usage = b'data: {"usage":{"prompt_tokens":80,"completion_tokens":1}}'
    done = b"data: [DONE]"

    def test_valid(self):
        _, u, n = nemo_http.parse_stream([self.token, self.usage, self.done])
        self.assertEqual(n, 1)
        self.assertIsNone(nemo_http.cached(u))

    def test_reject_partial_role_or_error(self):
        for frames in (
            [self.token, self.usage],
            [self.token, self.done],
            [
                b'data: {"choices":[{"delta":{"role":"assistant"}}]}',
                self.usage,
                self.done,
            ],
            [
                self.token,
                b'data: {"error":{"message":"aborted"}}',
                self.usage,
                self.done,
            ],
        ):
            with self.subTest(frames=frames), self.assertRaises(ValueError):
                nemo_http.parse_stream(frames)

    def test_hidden_prefill_token_only(self):
        _, _, chunks = nemo_http.parse_stream([self.usage, self.done], prefill=True)
        self.assertEqual(chunks, 0)
        with self.assertRaises(ValueError):
            nemo_http.parse_stream([self.usage, self.done])

    def test_answer(self):
        for content in ("not JSON", '{"sum":5}'):
            with self.assertRaises(ValueError):
                verify.check_json(
                    {"finish_reason": "stop", "message": {"content": content}},
                    {"sum": 4},
                )

    def test_generated_only(self):
        rows = [
            {"request_sha256": str(i), "prompt_tokens": 12, "token_ids": [1, 2]}
            for i in range(len(nemo_exact.PROMPTS))
        ]
        other = copy.deepcopy(rows)
        other[-1]["token_ids"][0] = 3
        self.assertEqual(nemo_exact.compare(rows, other)["different"], [len(rows) - 1])
        other[0]["request_sha256"] = "changed"
        with self.assertRaises(ValueError):
            nemo_exact.compare(rows, other)


class Results(unittest.TestCase):
    def setUp(self):
        self.runs = json.loads((ROOT / "bench/results/native_study.json").read_text())[
            "runs"
        ]

    def test_archived(self):
        with contextlib.redirect_stdout(io.StringIO()):
            compare.study()
        self.assertEqual(
            [
                round(v, 1)
                for v in compare.rates(self.runs["unified3"]["phases"], archived=True)
            ],
            [159.5, 427.2, 1101.5, 1684.0, 11891.7],
        )

    def test_compare_guards(self):
        # Exercise the input schema only. These unit fixtures are not new measurements.
        rows = self.runs["native"]["phases"]
        for r in rows:
            r["requests"] = [
                {
                    "prompt": r["prompt"] // r["n"],
                    "out": r["out"] // r["n"],
                    "cached": 0,
                    "request_sha256": str(i),
                    "timing": "first_delta",
                }
                for i in range(r["n"])
            ]
        with contextlib.redirect_stdout(io.StringIO()):
            compare.compare(rows, rows)
        with self.assertRaises(ValueError):
            compare.compare(rows, rows[:-1])
        for field, value in [
            ("request_sha256", "changed"),
            ("timing", "done_upper_bound"),
            ("cached", None),
            ("cached", 64),
            ("out", 0),
        ]:
            other = copy.deepcopy(rows)
            other[-1]["requests"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                compare.compare(rows, other)
        other = copy.deepcopy(rows)
        other[0]["wall"] *= 2
        with self.assertRaises(ValueError):
            compare.compare(rows, other)

    def test_kernel_abi(self):
        import ast
        import re

        cuda = (ROOT / "kernels/opt3/sm120_opt3_kernels.cu").read_text()
        hooks = (ROOT / "patches/06_unified3/nemo_opt3.py").read_text()
        for name in (
            "sm120_mxfp4_moe_forward_c",
            "sm120_bf16_gemv_k3072_c",
            "sm120_bf16_gemv_k3072_f32_c",
        ):
            arguments = re.search(r'extern "C" void ' + name + r"\(([^)]*)\)", cuda)[
                1
            ].split(",")
            self.assertIn("lib." + name + "(", hooks)
            calls = [
                n
                for n in ast.walk(ast.parse(hooks))
                if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == name
            ]
            self.assertEqual([len(n.args) for n in calls], [len(arguments)])
        for file in (ROOT / "bench").glob("bench_opt3*.py"):
            self.assertNotIn("/lab/", file.read_text())
            self.assertIn("nemo_opt3.try_", file.read_text())
