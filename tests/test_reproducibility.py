"""Reproducibility verification tests for CL-Bridge core modules, parsing, statistics, and artifacts."""

import importlib.util
import json
import py_compile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from src.parsing import BINS, extract_bin, size_label, token_f1
from src.stats_audit import compute_polyp_metrics, holm_bonferroni, mcnemar_exact
from prompts.dual_judge_prompts import build_judge_prompt, parse_judge_json

REPO_ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestParsingAndStats(unittest.TestCase):
    def test_size_label_max_policy(self):
        self.assertEqual(size_label("5-10mm"), "5-10")
        self.assertEqual(size_label("<5mm; 11-20mm"), "11-20")
        self.assertEqual(size_label("5-10 mm; >20 mm"), ">20")
        self.assertIsNone(size_label("none"))

    def test_extract_bin_canonical_cases(self):
        self.assertEqual(extract_bin("polyp measuring <5 mm"), "<5")
        self.assertEqual(extract_bin("less than 5 millimeters"), "<5")
        self.assertEqual(extract_bin("5 to 10 mm"), "5-10")
        self.assertEqual(extract_bin("eleven to twenty mm"), "11-20")
        self.assertEqual(extract_bin("larger than 20 mm"), ">20")
        self.assertEqual(extract_bin("No polyps identified."), "none")
        self.assertEqual(extract_bin("The mucosa appears normal."), "unparsed")
        self.assertEqual(extract_bin(""), "unparsed")

    def test_token_f1(self):
        self.assertAlmostEqual(token_f1("5 to 10 mm", "5 to 10 mm"), 1.0)
        self.assertEqual(token_f1("", "none"), 0.0)

    def test_holm_and_mcnemar(self):
        adj = holm_bonferroni([0.001, 0.02, 0.04])
        self.assertEqual(len(adj), 3)
        self.assertAlmostEqual(adj[0], 0.003)
        res = mcnemar_exact([True, True, False, False], [True, False, True, True])
        self.assertEqual(res["a_only"], 1)
        self.assertEqual(res["b_only"], 2)
        self.assertGreater(res["p_exact"], 0.5)

    def test_compute_polyp_metrics_smoke(self):
        df = pd.DataFrame(
            {
                "uid": ["u1", "u2", "u3", "u4"],
                "img": ["img1", "img1", "img2", "img3"],
                "bin": ["<5", "11-20", ">20", None],
                "present": [True, True, True, False],
                "answer": ["<5 mm", "11-20 mm", ">20 mm", "none"],
            }
        )
        preds = {
            "u1": "less than 5 mm",
            "u2": "11 to 20 mm",
            "u3": "No polyp seen",  # missed present
            "u4": "none",
        }
        out = compute_polyp_metrics(df, preds, n_boot=50)
        self.assertEqual(out["n_total"], 4)
        self.assertEqual(out["n_present"], 3)
        self.assertEqual(out["n_none"], 1)
        self.assertAlmostEqual(out["present_exact_acc"], 2 / 3)
        self.assertAlmostEqual(out["specificity"], 1.0)
        self.assertAlmostEqual(out["sensitivity"], 2 / 3)
        self.assertAlmostEqual(out["present_mae_penalized"], 1.0)

        # Missed y=2 ('11-20') receives max(2, 3-2)=2.0 worst-case ordinal penalty (not 3.0)
        df_mid = pd.DataFrame(
            {
                "uid": ["m1"],
                "img": ["img_m1"],
                "bin": ["11-20"],
                "present": [True],
                "answer": ["11-20 mm"],
            }
        )
        out_mid = compute_polyp_metrics(df_mid, {"m1": "none"}, n_boot=20)
        self.assertAlmostEqual(out_mid["present_mae_penalized"], 2.0)


class TestPromptsAndRepoIntegrity(unittest.TestCase):
    def test_judge_prompt_and_parser(self):
        prompt = build_judge_prompt(
            "What is the polyp size?",
            "Polyp measuring 5 to 10 mm.",
            [("polyp_size", "5-10mm")],
        )
        self.assertIn("Question: What is the polyp size?", prompt)
        parsed = parse_judge_json('Model JSON output: {"polyp_size": 1}', ["polyp_size"])
        self.assertEqual(parsed, {"polyp_size": 1})
        bad = parse_judge_json("malformed output", ["polyp_size"])
        self.assertEqual(bad, {"polyp_size": 0})

    def test_all_python_files_compile(self):
        py_files = [
            p for p in REPO_ROOT.rglob("*.py") if ".venv" not in p.parts and "__pycache__" not in p.parts
        ]
        self.assertGreaterEqual(len(py_files), 10)
        for p in py_files:
            py_compile.compile(str(p), doraise=True)

    def test_track_b_report_and_notebooks_present(self):
        rep_path = REPO_ROOT / "analysis" / "track_b_master_report.json"
        self.assertTrue(rep_path.exists())
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        for key in (
            "track_b1_internal_val",
            "track_b2_causal_ablation",
            "track_b3_head_calibration",
            "track_b4_l4_efficiency",
            "track_b5_stage4_probe",
        ):
            self.assertIn(key, rep)
        nb_dir = REPO_ROOT / "notebooks"
        self.assertEqual(len(list(nb_dir.glob("*.ipynb"))), 4)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in local environment")
class TestPyTorchModules(unittest.TestCase):
    def test_sacorn_and_clbridge_contracts(self):
        import torch
        from src.heads import CLBridgeHead, SACornHead, sacorn_cumprobs
        from src.losses import sacorn_loss

        hd_d = SACornHead(768, 3)
        hd_e = CLBridgeHead(768, 3, use_bridge=True)
        self.assertEqual(sum(p.numel() for p in hd_d.parameters()), 6161)
        self.assertEqual(sum(p.numel() for p in hd_e.parameters()), 16916)

        feats = torch.randn(4, 577, 768)
        bridged_init, logits = hd_e.forward_bridge(feats)
        self.assertTrue(torch.allclose(bridged_init, feats, atol=1e-6))

        cum = sacorn_cumprobs(logits)
        self.assertTrue(torch.all(cum[:, :-1] >= cum[:, 1:] - 1e-6))

        # Gate-zeroing must return exact unmodified feats
        with torch.no_grad():
            hd_e.gate_global.fill_(0.5)
            hd_e.gate_spatial.fill_(-0.4)
        bridged_on, _ = hd_e.forward_bridge(feats, bridge_mode="normal")
        bridged_off, _ = hd_e.forward_bridge(feats, bridge_mode="zero_gates")
        self.assertFalse(torch.allclose(bridged_on, feats, atol=1e-6))
        self.assertTrue(torch.allclose(bridged_off, feats, atol=1e-6))

        loss = sacorn_loss(logits, torch.tensor([0, 1, 2, 3]), torch.tensor([1, 1, 1, 0]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
