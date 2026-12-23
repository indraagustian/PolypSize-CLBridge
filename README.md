# Closed-Loop Ordinal Visual Token Modulation (`E_CLBRIDGE`)

Official code, evaluation harnesses, prompt specifications, and statistical audit scripts accompanying:

> **Closed-Loop Ordinal Visual Token Modulation for Endoscopic Polyp Sizing in Compact Vision-Language Models**  
> Ruvita Faurina, Teguh Bharata Adji, Sunu Wibirama*, Indra Agustian (*Intelligent Computing*, Science Partner Journal)

---

## Overview

Generative vision-language models (VLMs) trained purely on VQA tokens lose linear visual size separability (`-0.0355` paired AUC drop in Stage 1 linear probing) and discard auxiliary ordinal heads prior to autoregressive decoding. **`E_CLBRIDGE`** keeps a spatial-attentive conditional ordinal regression head (`SACornHead`, `6,161` params) and closed-loop metric bridge (`CLBridgeHead`, `+10,755` bridge / `16,916` joint params; unfrozen `core.image_projection` + `core.image_proj_norm`, `787,968` params) active at inference inside `Florence-2-base-ft` (`LoRA r=32`, `alpha=64`; `235.83M` total / `5,208,692` trainable params).

### Verified Headline Results
- **Protocol A Ordinal Sizing (`Kvasir-VQA-x1`, `N = 742` present / `1,925` total `polyp_size` queries):**
  - Present exact accuracy: `67.12%` (`95% CI [63.29, 70.98]%`), Balanced Acc `63.78%`, penalized MAE `0.3531`, penalized QWK `0.7556`.
  - Outperforms `VQA-Only` (`A0_VQAonly_r32`, `36.79%`) and open-loop `SA-CORN` (`D_SACORN_r2`, `61.05%`, `p_Holm = 6.66e-3`).
  - Achieves `±6.0 pp` TOST equivalence (`p = 0.0242`) and fewer penalized `>=2`-bin extreme errors (`15` vs. `36`, McNemar `p = 7.53e-4`, `p_clust = 8.45e-4`) relative to `8.3B` `SimulaMet/Qwen2.5-VL-KvasirVQA-x1-ft` (`65.36%`).
- **Image-Disjoint Generalization & Causal Verification (Post-Hoc Checkpoint & Hardware Audits, `NVIDIA L4 22.03 GB`):**
  - Strictly unseen `Internal Val` (`622` images, `N = 772` present): `57.90%` vs. `52.72%` (`SA-CORN`, McNemar `p = 2.67e-3`, `p_clust = 0.0860`).
  - Causal test-time `Gate-Zeroing` (`g_g = g_s = 0`): drops accuracy `-13.88 pp` (`67.12% -> 53.23%`, `p = 1.81e-13`).
  - Readout consistency: lifts head-vs-BART agreement from `73.65%` (`kappa = 0.6242`) in open-loop `SA-CORN` to `82.47%` (`kappa = 0.7509`) on Test and `86.41%` (`kappa = 0.7978`) on `Internal Val`.
  - Hardware efficiency (`L4`): `353.3 ± 80.2 ms/query` (`beam=3`, `2.08 GB` peak GPU memory) vs. `2,410.1 ± 1,007.9 ms/query` (`18.14 GB`) for `8.3B` `Qwen2.5-VL` (`6.82x` faster, `8.72x` less peak GPU memory).

---

## Repository Structure

```text
PolypSize-CLBridge/
├── src/
│   ├── heads.py             # CEHead, CoralHead, SACornHead, CLBridgeHead (+ bridge_mode hooks)
│   ├── losses.py            # 3-term masked CORN + Squared-EMD loss (Eqs. 5-6)
│   ├── fl2_wrapper.py       # Florence-2 LoRA r=32 builder & _encode_image bridge wrapper
│   ├── parsing.py           # Canonical label normalization (max policy) & extract_bin regex
│   └── stats_audit.py       # Cluster bootstrap CIs, exact McNemar, Holm-Bonferroni, Protocol A metrics
├── prompts/
│   ├── dual_judge_prompts.py # Few-shot rubric & JSON parser for Qwen2.5-7B & Llama-3.1-8B judges
│   └── vqa_templates.md      # Exact Florence-2 vs. Qwen2.5-VL prompt & decoding settings
├── notebooks/
│   ├── 02b_stage4_run1_SA_CORN_r32_clean.ipynb
│   ├── 02c_stage4_run2_CL_Bridge_r32_clean.ipynb
│   ├── 07_dual_llm_judge_evaluation.ipynb
│   └── 08_track_b_inference_audit.ipynb
├── analysis/
│   ├── track_b_master_report.json
│   └── scripts/              # Manuscript table & figure generation scripts (Tables 1–11, Figs. 1–10)
├── tests/
│   └── test_reproducibility.py
├── requirements.txt
└── LICENSE
```

---

## Quick Verification & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Offline Reproducibility Verification Tests
```bash
python -m unittest discover -s tests -v
```
This validates syntax across every source and figure/table script, `extract_bin` / `size_label` regex edge cases (`99.06%` policy logic), cluster-bootstrap & Holm-Bonferroni statistics, Dual-LLM Judge prompt parsing, `track_b_master_report.json` schema integrity, and (when `torch` is installed) exact parameter counts (`SACornHead = 6,161`, `CLBridgeHead = 16,916`), monotonicity ($P_1 \ge P_2 \ge P_3$), and zero-init gate identity.

### 3. Dataset & Training Reproduction
1. Download the official **`SimulaMet/Kvasir-VQA-x1`** dataset from Hugging Face Hub.
2. Open `notebooks/02b_stage4_run1_SA_CORN_r32_clean.ipynb` (Variant D) or `notebooks/02c_stage4_run2_CL_Bridge_r32_clean.ipynb` (Variant E, `seed = 42`, `alpha = 0.05`, `epochs = 5`, `micro_batch = 16`, `GRAD_ACCUM = 2`, `A100-40GB`) and point `BASE` / `OUTDIR` to your environment paths.
3. Run `notebooks/07_dual_llm_judge_evaluation.ipynb` for Protocol B Dual-LLM Judge scoring (`Qwen/Qwen2.5-7B-Instruct` & `Llama-3.1-8B-Instruct`).
4. Run `notebooks/08_track_b_inference_audit.ipynb` (`NVIDIA L4 24GB` recommended) to reproduce all five post-hoc checkpoint and hardware audits (`track_b_master_report.json`).

---

## Citation

If you use this code or reproducibility package in your research, please cite this GitHub repository (and the accompanying manuscript) together with the underlying `Kvasir-VQA-x1` benchmark (`SimulaMet/Kvasir-VQA-x1`):

```bibtex
@misc{faurina2026clbridge,
  title={Closed-Loop Ordinal Visual Token Modulation for Endoscopic Polyp Sizing in Compact Vision-Language Models},
  author={Faurina, Ruvita and Adji, Teguh Bharata and Wibirama, Sunu and Agustian, Indra},
  year={2026},
  howpublished={\url{https://github.com/indraagustian/PolypSize-CLBridge}},
  note={Reproducibility code and evaluation suite for Intelligent Computing (Science Partner Journal)}
}

@inproceedings{gautam2025kvasir,
  title={Kvasir-{VQA-x1}: A multimodal dataset for medical reasoning and robust {MedVQA} in gastrointestinal endoscopy},
  author={Gautam, Sushant and Riegler, Michael A and Halvorsen, P{\aa}l},
  booktitle={MICCAI Workshop on Data Engineering in Medical Imaging},
  series={Lecture Notes in Computer Science},
  volume={16191},
  pages={53--63},
  year={2025},
  organization={Springer},
  doi={10.1007/978-3-032-08009-7_6}
}
```
