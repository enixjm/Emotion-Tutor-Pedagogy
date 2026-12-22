"""CPU regression checks for intervention handoffs and decoder batch padding."""

import argparse
import ast
from collections import defaultdict
from contextlib import nullcontext, redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = (
    "script/05_local_components_identification/4_run_leakage_control.py",
    "script/05_local_components_identification/5_save_model_using_leakage_control.py",
    "mathtutorbench/eval.py",
)


def load_entrypoint(path):
    """Use actual functions without model, dataset, API, or GPU imports."""
    path = ROOT / path
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names = {
        "normalize_scores", "load_selected_components", "main",
        "generate_responses_batch", "MODEL_MAP", "CONTROL_MODES", "TASK_MODES",
    }
    body = [node for node in tree.body if (
        isinstance(node, ast.FunctionDef) and node.name in names
    ) or (
        isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id in names for target in node.targets)
    )]
    namespace = {
        "argparse": argparse, "Path": Path, "os": os,
        "defaultdict": defaultdict, "np": np, "pd": pd, "random": random,
        "seed_all": lambda seed: None,
        "load_prompt_resources": lambda: None,
        "torch": SimpleNamespace(no_grad=nullcontext),
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


class _ReachedModelLoading(Exception):
    pass


class InterventionInputTests(unittest.TestCase):
    def run_until_model_loading(self, script, selected_root, *arguments):
        namespace = load_entrypoint(script)
        loader = Mock(side_effect=_ReachedModelLoading)
        namespace["AutoTokenizer"] = SimpleNamespace(from_pretrained=loader)
        argv = [script, "--selected_csv_dir", str(selected_root), *arguments]
        if script == "mathtutorbench/eval.py":
            argv += ["--tasks", "problem_solving.yaml"]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
            namespace["main"]()
        return loader

    def write_selection(self, root, component="mlp", rows=""):
        folder, prefix, index = (
            ("mlp_neurons", "selected_neurons", "neuron") if component == "mlp"
            else ("attention_heads", "selected_head", "head")
        )
        path = Path(root) / "Qwen2.5-7B/4/Qwen2.5-7B" / folder / f"{prefix}_leaked_only_EMO4_stat.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"layer,{index},signed_mean,shared_score\n" + rows, encoding="utf-8")
        return path

    def test_missing_selection_fails_before_loading_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            for script in SCRIPTS:
                with self.subTest(script=script), self.assertRaisesRegex(FileNotFoundError, "EMO4_stat.csv"):
                    self.run_until_model_loading(script, tmp, "--control_mode", "mlp")

    def test_both_requires_attention_selection_too(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.write_selection(tmp, rows="0,0,1,1\n")
            for script in SCRIPTS:
                with self.subTest(script=script), self.assertRaisesRegex(FileNotFoundError, "selected_head"):
                    self.run_until_model_loading(script, tmp, "--control_mode", "both")

    def test_no_intervention_does_not_require_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            for script in SCRIPTS:
                with self.subTest(script=script), self.assertRaises(_ReachedModelLoading):
                    self.run_until_model_loading(script, tmp, "--control_mode", "none")

    def test_header_only_selection_is_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.write_selection(tmp)
            self.write_selection(tmp, "attn")
            for script in SCRIPTS:
                with self.subTest(script=script), self.assertRaises(_ReachedModelLoading):
                    self.run_until_model_loading(script, tmp, "--control_mode", "both")

    def test_unsupported_attention_combinations_fail_before_loading_model(self):
        cases = (
            (SCRIPTS[1], ["--model_name", "TutorRL"]),
            (SCRIPTS[1], ["--target_model_name", "SocraticLM"]),
            (SCRIPTS[2], ["--target_model_name", "SocraticLM"]),
        )
        with tempfile.TemporaryDirectory() as tmp:
            for script, arguments in cases:
                with self.subTest(script=script, arguments=arguments):
                    stderr = io.StringIO()
                    with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                        self.run_until_model_loading(script, tmp, "--control_mode", "both", *arguments)
                    self.assertEqual(error.exception.code, 2)
                    self.assertIn("--control_mode mlp", stderr.getvalue())

    def test_launcher_benchmark_uses_four_emotions_and_preserves_override(self):
        for extra, expected in (([], "4"), (["--cnt_add_emo", "2"], "2")):
            with self.subTest(extra=extra):
                result = subprocess.run(
                    [sys.executable, str(ROOT / "run.py"), "--dry-run", "benchmark", *extra],
                    capture_output=True, text=True, check=True,
                )
                self.assertIn(f"--cnt_add_emo {expected}", result.stdout)
                self.assertEqual(result.stdout.count("--cnt_add_emo"), 1)


class _Encoding(dict):
    def to(self, device):
        return self


class _Tokenizer:
    padding_side = "right"
    pad_token_id = 0
    eos_token_id = 99

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"]

    def __call__(self, prompts, **kwargs):
        rows = [[int(token) for token in prompt.split()] for prompt in prompts]
        width = max(map(len, rows))
        padded, masks = [], []
        for row in rows:
            pad = [0] * (width - len(row))
            padded.append(pad + row if self.padding_side == "left" else row + pad)
            masks.append([int(token != 0) for token in padded[-1]])
        return _Encoding(input_ids=np.array(padded), attention_mask=np.array(masks))

    def batch_decode(self, rows, **kwargs):
        return [" ".join(map(str, row)) for row in rows]


class _LastTokenDecoder:
    """Predict from the final input position, as decoder-only generation does."""
    def generate(self, input_ids, attention_mask, **kwargs):
        return np.concatenate([input_ids, input_ids[:, -1:]], axis=1)


class BatchPaddingTests(unittest.TestCase):
    def test_mixed_length_batch_matches_individual_generation(self):
        generate = load_entrypoint(SCRIPTS[0])["generate_responses_batch"]
        messages = [[{"role": "user", "content": value}] for value in ("5", "6 7 8")]
        arguments = dict(model=_LastTokenDecoder(), device="cpu", do_sample=False)
        batch = generate(tok=_Tokenizer(), messages_list=messages, **arguments)
        individual = [
            generate(tok=_Tokenizer(), messages_list=[row], **arguments)[0]
            for row in messages
        ]
        self.assertEqual(batch, individual)
        self.assertEqual(batch, ["5", "8"])


if __name__ == "__main__":
    unittest.main()
