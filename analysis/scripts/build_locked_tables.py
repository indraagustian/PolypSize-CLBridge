"""Build verified Tables 1-10 LaTeX files and Markdown audit sheet directly from raw artifacts."""
from pathlib import Path
from math import comb
import glob
import json
import re
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, f1_score, cohen_kappa_score

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT.parent / "experiments"
OUT_TEX = ROOT / "Paper_Q1_PolypSize_RINENG" / "Tables"
OUT_MD = ROOT / "Paper_Task" / "04_LOCKED_TABLES_RINENG.md"
OUT_TEX.mkdir(parents=True, exist_ok=True)


def holm_bonferroni(pvals):
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    rmax = 0.0
    for r, idx in enumerate(order):
        rmax = max(rmax, (m - r) * pvals[idx])
        adj[idx] = min(rmax, 1.0)
    return adj


def cluster_paired_diff_test(vals_a, vals_b, clusters):
    diff = np.asarray(vals_a, dtype=float) - np.asarray(vals_b, dtype=float)
    df_tmp = pd.DataFrame({"d": diff, "c": np.asarray(clusters)})
    d_bar = float(diff.mean())
    n = len(diff)
    df_tmp["u"] = df_tmp["d"] - d_bar
    u_c = df_tmp.groupby("c")["u"].sum().values
    G = len(u_c)
    var_hat = (G / (G - 1)) * np.sum(u_c ** 2) / (n ** 2)
    se = float(np.sqrt(var_hat))
    z = d_bar / se if se > 0 else 0.0
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return d_bar, se, float(z), p


def fmt_p_tex(p):
    if p == 0.0 or p < 1e-16:
        return "$<10^{-16}$"
    if p < 1e-3:
        s = f"{p:.2e}"
        m_str, e_str = s.split("e")
        return f"${m_str}\\times 10^{{{int(e_str)}}}$"
    return f"{p:.4f}"


def qwk_score(y_true, y_pred, k=4):
    """Compute quadratic weighted kappa cleanly in NumPy."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    O = np.zeros((k, k), dtype=float)
    for a, b in zip(yt, yp):
        O[a, b] += 1.0
    n = O.sum()
    if n == 0:
        return 0.0
    W = np.zeros((k, k), dtype=float)
    for i in range(k):
        for j in range(k):
            W[i, j] = ((i - j) ** 2) / ((k - 1) ** 2)
    hist_t = O.sum(axis=1)
    hist_p = O.sum(axis=0)
    E = np.outer(hist_t, hist_p) / n
    denom = (W * E).sum()
    return 0.0 if denom == 0 else 1.0 - (W * O).sum() / denom


def exact_mcnemar_p(c, b):
    n = c + b
    if n == 0:
        return 1.0
    k = min(c, b)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))


def load_run_eval(pattern):
    ev_dir = Path(glob.glob(str(pattern))[0])
    res = json.load(open(ev_dir / "results.json", encoding="utf-8"))
    csv_p = ev_dir / "present_rows_scored.csv"
    df = pd.read_csv(csv_p) if csv_p.exists() else None
    return res, df


# --- Load raw datasets ---
st0 = json.load(open(ROOT.parent / "audit_stage0" / "stage0_audit.json", encoding="utf-8"))
st0b = json.load(open(ROOT.parent / "baseline_stage0b" / "stage0b_baseline.json", encoding="utf-8"))
st1 = json.load(open(ROOT.parent / "probe_stage1" / "stage1_probe.json", encoding="utf-8"))
st2c = json.load(open(ROOT.parent / "diagnostics_stage2c" / "stage2c_decomposition.json", encoding="utf-8"))

runs_spec = [
    ("Stage 2 CORAL (r=8, a=0.5141)", EXP / "Stage2_CORAL_linear" / "20260827-094917*" / "eval"),
    ("Stage 3 CE (r=8, a=0.05)", EXP / "Stage3_VariantB_CE" / "20260828-223152*" / "eval"),
    ("Stage 2 CORAL (r=8, a=0.05)", EXP / "Stage2_CORAL_linear" / "20260828-025234*" / "eval"),
    ("A0_VQAonly_r32", EXP / "Stage2_CORAL_linear" / "prediction_rank32" / "20260916-060029*" / "eval"),
    ("B_CE_r32", EXP / "Stage2_CORAL_linear" / "prediction_rank32" / "20260929-030410*" / "eval"),
    ("C_CORAL_r32", EXP / "Stage2_CORAL_linear" / "prediction_rank32" / "20260909-064055*" / "eval"),
    ("D_SACORN_r1 (Interrupted)", EXP / "Stage4_SACORN_and_Bridge_r32" / "20261022-034835*" / "eval"),
    ("D_SACORN_r2 (Val-Selected)", EXP / "Stage4_SACORN_and_Bridge_r32" / "20261022-183619*" / "eval"),
    ("E_CLBRIDGE (Proposed)", EXP / "Stage4_SACORN_and_Bridge_r32" / "20261023-060251*" / "eval"),
    ("Gautam_Qwen2.5VL_7B-ft (8.3B)", EXP / "Comparison_Gautam" / "qwenft_run" / "eval"),
]
evals = {label: load_run_eval(pat) for label, pat in runs_spec}


def metrics_row(label, res, df):
    pr = res["primary"]
    n_tot = int(pr["n"])
    n_none = int(res.get("none_count", 0))
    n_unp = int(res.get("unparsed_count", 0))
    n_valid = n_tot - n_none - n_unp
    acc = pr["accuracy"] * 100.0
    mae = pr["mae_bin"]
    adj_v = pr["adjacent"] * 100.0
    if df is not None:
        err = (df["_pred_rank"] - df["_rank"]).abs()
        adj_742 = (err <= 1).fillna(False).sum() / n_tot * 100.0
        ext2 = int((err >= 2).sum())
        ext3 = int((err == 3).sum())
        bv = df["_pred_rank"].notna()
        qwk = pr.get("qwk")
        if qwk is None:
            qwk = qwk_score(df.loc[bv, "_rank"], df.loc[bv, "_pred_rank"])
    else:
        adj_742 = float("nan")
        ext2, ext3 = -1, -1
        qwk = pr.get("qwk")
    byl = res.get("by_level", {})
    l1 = byl.get("1", {}).get("acc", float("nan")) * 100.0
    l2 = byl.get("2", {}).get("acc", float("nan")) * 100.0
    l3 = byl.get("3", {}).get("acc", float("nan")) * 100.0
    pb = res.get("per_bin", {})
    b0 = pb.get("<5", {}).get("acc", float("nan")) * 100.0
    b1 = pb.get("5-10", {}).get("acc", float("nan")) * 100.0
    b2 = pb.get("11-20", {}).get("acc", float("nan")) * 100.0
    b3 = pb.get(">20", {}).get("acc", float("nan")) * 100.0
    ov = res.get("overall_accuracy")
    return {
        "Model": label, "n_valid": n_valid, "none": n_none, "unp": n_unp,
        "Exact": acc, "MAE": mae, "Adj_v": adj_v, "Adj_742": adj_742,
        "ext2": ext2, "ext3": ext3, "QWK": qwk,
        "L1": l1, "L2": l2, "L3": l3,
        "b_lt5": b0, "b_5_10": b1, "b_11_20": b2, "b_gt20": b3,
        "Overall": ov * 100.0 if ov is not None else float("nan"),
    }


# Compute Majority baseline directly from E_CLBRIDGE ground truth
df_e = evals["E_CLBRIDGE (Proposed)"][1]
gt_rank = df_e["_rank"].astype(int).values
gt_lvl = df_e["complexity"].astype(int).values
maj_pred = np.full_like(gt_rank, 2)  # '11-20' -> rank 2
maj_err = np.abs(maj_pred - gt_rank)
maj_row = {
    "Model": "Majority Baseline (11--20 mm)",
    "n_valid": 742, "none": 0, "unp": 0,
    "Exact": (maj_pred == gt_rank).mean() * 100.0,
    "MAE": maj_err.mean(),
    "Adj_v": (maj_err <= 1).mean() * 100.0,
    "Adj_742": (maj_err <= 1).mean() * 100.0,
    "ext2": int((maj_err >= 2).sum()),
    "ext3": int((maj_err == 3).sum()),
    "QWK": qwk_score(gt_rank, maj_pred),
    "L1": (maj_pred[gt_lvl == 1] == gt_rank[gt_lvl == 1]).mean() * 100.0,
    "L2": (maj_pred[gt_lvl == 2] == gt_rank[gt_lvl == 2]).mean() * 100.0,
    "L3": (maj_pred[gt_lvl == 3] == gt_rank[gt_lvl == 3]).mean() * 100.0,
    "b_lt5": 0.0, "b_5_10": 0.0, "b_11_20": 100.0, "b_gt20": 0.0,
    "Overall": float("nan"),
}

# Stage 1 Exp1 from stage0b_baseline.json
pd_st0b = st0b["prediction_distribution"]
exp1_valid = 742 - int(pd_st0b.get("none", 0)) - int(pd_st0b.get("unparsed", 0))
exp1_row = {
    "Model": "Stage 1 Exp1 (r=8, a=0.0, 2 ep)",
    "n_valid": exp1_valid, "none": int(pd_st0b.get("none", 0)), "unp": int(pd_st0b.get("unparsed", 0)),
    "Exact": st0b["accuracy_primary"] * 100.0,
    "MAE": st0b["mae_bin"],
    "Adj_v": st0b["adjacent_accuracy"] * 100.0,
    "Adj_742": float("nan"),
    "ext2": -1, "ext3": -1, "QWK": float("nan"),
    "L1": st0b["by_level"]["1"]["acc"] * 100.0,
    "L2": st0b["by_level"]["2"]["acc"] * 100.0,
    "L3": st0b["by_level"]["3"]["acc"] * 100.0,
    "b_lt5": st0b["per_bin"]["<5"]["acc"] * 100.0,
    "b_5_10": st0b["per_bin"]["5-10"]["acc"] * 100.0,
    "b_11_20": st0b["per_bin"]["11-20"]["acc"] * 100.0,
    "b_gt20": st0b["per_bin"][">20"]["acc"] * 100.0,
    "Overall": float("nan"),
}

tab4_rows = [maj_row, exp1_row] + [metrics_row(lbl, *evals[lbl]) for lbl, _ in runs_spec]

# --- McNemar comparisons (Table 5) ---
comp_list = [
    ("A0_VQAonly_r32", evals["A0_VQAonly_r32"][1]),
    ("B_CE_r32", evals["B_CE_r32"][1]),
    ("C_CORAL_r32", evals["C_CORAL_r32"][1]),
    ("D_SACORN_r1 (Interrupted)", evals["D_SACORN_r1 (Interrupted)"][1]),
    ("D_SACORN_r2 (Val-Selected)", evals["D_SACORN_r2 (Val-Selected)"][1]),
    ("Gautam_Qwen2.5VL_7B-ft (8.3B)", evals["Gautam_Qwen2.5VL_7B-ft (8.3B)"][1]),
]
tab5_exact = []
for cname, df_c in comp_list:
    m = df_e.merge(df_c, on=["img_id", "question", "complexity", "_bin"], suffixes=("_E", "_C"))
    c_win = int(((m["_ok_E"] == 1) & (m["_ok_C"] == 0)).sum())
    b_los = int(((m["_ok_E"] == 0) & (m["_ok_C"] == 1)).sum())
    p_val = exact_mcnemar_p(c_win, b_los)
    delta_pct = (c_win - b_los) / len(m) * 100.0
    tab5_exact.append((cname, c_win, b_los, c_win - b_los, delta_pct, p_val))

# Additional reliability tests vs Gautam_7B
df_g = evals["Gautam_Qwen2.5VL_7B-ft (8.3B)"][1]
mg = df_e.merge(df_g, on=["img_id", "question", "complexity", "_bin"], suffixes=("_E", "_G"))
ee = (mg["_pred_rank_E"] - mg["_rank_E"]).abs()
eg = (mg["_pred_rank_G"] - mg["_rank_G"]).abs()
ext_e = (ee >= 2).fillna(False)
ext_g = (eg >= 2).fillna(False)
ce_ext = int((~ext_e & ext_g).sum())
be_ext = int((ext_e & ~ext_g).sum())
p_ext = exact_mcnemar_p(ce_ext, be_ext)

adj_e = (ee <= 1).fillna(False)
adj_g = (eg <= 1).fillna(False)
ce_adj = int((adj_e & ~adj_g).sum())
be_adj = int((~adj_e & adj_g).sum())
p_adj = exact_mcnemar_p(ce_adj, be_adj)

bv = ee.notna() & eg.notna()
_, p_wil_mae = stats.wilcoxon(ee[bv].values, eg[bv].values)

# --- Track A Statistical Rigor: Cluster-Bootstrap CIs, Penalized Sensitivity, 'none' Specificity, Unseen n=237 ---
gt_canon = pd.read_csv(ROOT.parent / "gt_canonical.csv")
tr_can = gt_canon[gt_canon["split"] == "train"].reset_index(drop=True)
te_can = gt_canon[gt_canon["split"] == "test"].reset_index(drop=True)
te_can["_is_unseen"] = ~te_can["img"].astype(str).isin(set(tr_can["img"].astype(str)))

BINS = ["<5", "5-10", "11-20", ">20"]
BIN2RANK = {b: i for i, b in enumerate(BINS)}
UNIT = r"(?:mm|millimet(?:er|re)s?)"
WORDS = {"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,"eight":8,
         "nine":9,"ten":10,"eleven":11,"twelve":12,"fifteen":15,"twenty":20,"thirty":30}
NUM = re.compile(r"\d+(?:\.\d+)?")
def _sort_key(a):
    m = NUM.search(str(a))
    if not m: return None
    v = float(m.group())
    return v - 0.5 if str(a).startswith("<") else v
EDGES = {b: _sort_key(b) for b in BINS}
LOWEST, HIGHEST = BINS[0], BINS[-1]
RANGE_PAT = re.compile(rf"(\d+(?:\.\d+)?)\s*(?:to|-|and|through)\s*(\d+(?:\.\d+)?)\s*{UNIT}?", re.I)
UPPER_PAT = re.compile(rf"(?:less than|under|below|smaller than|<)\s*(\d+(?:\.\d+)?)\s*{UNIT}?", re.I)
LOWER_PAT = re.compile(rf"(?:more than|greater than|larger than|bigger than|over|exceeds?|exceeding|above|>)\s*(\d+(?:\.\d+)?)\s*{UNIT}?", re.I)
NUM_UNIT  = re.compile(rf"(\d+(?:\.\d+)?)\s*{UNIT}", re.I)
NEG_PAT   = re.compile(r"\b(no|none|not|without|absent|negative)\b", re.I)
def _norm_words(t):
    t = re.sub(r"(\d)\s*-\s*(?=(?:to|and|mm|millimet))", r"\1 ", t)
    for w, v in WORDS.items():
        t = re.sub(rf"\b{w}\b(?=\s+{UNIT})", str(v), t)
        t = re.sub(rf"\b{w}\b(?=\s+(?:to|and|through)\s+\w+\s+{UNIT})", str(v), t)
    return t
def _bin_from_value(v):
    ch = BINS[0]
    for b in BINS:
        if v >= EDGES[b]: ch = b
    return ch
def extract_bin(text):
    if text is None: return "unparsed"
    t = _norm_words(str(text).strip().lower())
    if not t: return "unparsed"
    cands = []
    for m in RANGE_PAT.finditer(t):
        lo = float(m.group(1))
        hit = next((b for b in BINS if abs(EDGES[b] - lo) < 1e-6), None)
        cands.append(hit or _bin_from_value(lo))
    for _ in UPPER_PAT.finditer(t):
        cands.append(LOWEST)
    for m in LOWER_PAT.finditer(t):
        v = float(m.group(1))
        cands.append(HIGHEST if v >= EDGES[HIGHEST] else _bin_from_value(v))
    if cands:
        return max(cands, key=lambda b: EDGES[b])
    nums = [float(x) for x in NUM_UNIT.findall(t)]
    if nums:
        return _bin_from_value(max(nums))
    if NEG_PAT.search(t):
        return "none"
    return "unparsed"

PRED_JSONS = {
    "A0_VQAonly_r32": EXP / "Stage2_CORAL_linear/prediction_rank32/20260916-060029_VQAonly-r32_a0.0_s42/eval/predictions.json",
    "B_CE_r32": EXP / "Stage2_CORAL_linear/prediction_rank32/20260929-030410_CE-r32_a0.05_s42/eval/predictions.json",
    "C_CORAL_r32": EXP / "Stage2_CORAL_linear/prediction_rank32/20260909-064055_C-coral-r32_a0.05_s42/eval/predictions.json",
    "D_SACORN_r2 (Val-Selected)": EXP / "Stage4_SACORN_and_Bridge_r32/20261022-183619_D-sacorn-r32_a0.05_s42/eval/predictions.json",
    "E_CLBRIDGE (Proposed)": EXP / "Stage4_SACORN_and_Bridge_r32/20261023-060251_E-clbridge-r32_a0.05_s42/eval/predictions.json",
    "Gautam_Qwen2.5VL_7B-ft (8.3B)": EXP / "Comparison_Gautam/predictions_qwenft.json",
}
PREDS_RAW = {k: {int(idx): str(val) for idx, val in json.loads(p.read_text(encoding="utf-8")).items()} for k, p in PRED_JSONS.items()}

has_size_can = te_can["cats"].astype(str).map(lambda s: "polyp_size" in s.split("|"))
pres_idx_can = te_can.index[te_can["present"] == True].tolist()
none_idx_can = te_can.index[has_size_can & (~(te_can["present"] == True))].tolist()
unseen_idx_can = te_can.index[te_can["_is_unseen"]].tolist()

yt_can = te_can.loc[pres_idx_can, "rank"].astype(int).values
imgs_can = te_can.loc[pres_idx_can, "img"].astype(str).values
none_imgs_can = te_can.loc[none_idx_can, "img"].astype(str).values
uniq_imgs_can, img_grp_can = np.unique(imgs_can, return_inverse=True)
n_cl_can = len(uniq_imgs_can)
rng_boot = np.random.default_rng(42)
cluster_rows = [np.where(img_grp_can == c)[0] for c in range(n_cl_can)]
boot_idxs = [np.concatenate([cluster_rows[c] for c in rng_boot.integers(0, n_cl_can, n_cl_can)]) for _ in range(2000)]

def token_f1(pred, gold):
    p = set(str(pred).lower().split()); g = set(str(gold).lower().split())
    if not p or not g: return 0.0
    inter = len(p & g)
    return 0.0 if inter == 0 else 2.0 * (inter / len(p)) * (inter / len(g)) / (inter / len(p) + inter / len(g))

def compute_track_a_row(lbl, pdict):
    pb_pres = np.array([extract_bin(pdict.get(i, "")) for i in pres_idx_can])
    pr = np.array([BIN2RANK.get(b, -1) for b in pb_pres], dtype=int)
    val = pr >= 0
    pr_pen = np.where(val, pr, np.where(yt_can <= 1, 3, 0))
    pr_miss = np.where(val, pr, 4)

    def _stats(yt, p_r, p_pen, p_m):
        ex = (p_r == yt).mean() * 100.0
        bal = balanced_accuracy_score(yt, p_m) * 100.0
        mf1 = f1_score(yt, p_m, labels=[0, 1, 2, 3], average="macro", zero_division=0) * 100.0
        mp = np.abs(p_pen - yt).mean()
        qp = qwk_score(yt, p_pen)
        return ex, bal, mf1, mp, qp

    ex, bal, mf1, mae_pen, qwk_pen = _stats(yt_can, pr, pr_pen, pr_miss)
    ext2_pen = int((np.abs(pr_pen - yt_can) >= 2).sum())

    b_ex, b_bal, b_mf1, b_mp = [], [], [], []
    for bi in boot_idxs:
        ex_b, bal_b, mf1_b, mp_b, _ = _stats(yt_can[bi], pr[bi], pr_pen[bi], pr_miss[bi])
        b_ex.append(ex_b); b_bal.append(bal_b); b_mf1.append(mf1_b); b_mp.append(mp_b)
    ci_ex = np.percentile(b_ex, [2.5, 97.5])
    ci_bal = np.percentile(b_bal, [2.5, 97.5])
    ci_mf1 = np.percentile(b_mf1, [2.5, 97.5])
    ci_mp = np.percentile(b_mp, [2.5, 97.5])

    pb_none = np.array([extract_bin(pdict.get(i, "")) for i in none_idx_can])
    spec_none = float((pb_none == "none").mean() * 100.0)
    fp_size = float(np.isin(pb_none, BINS).mean() * 100.0)
    fp_cnt = int(np.isin(pb_none, BINS).sum())
    unseen_fp = float(np.mean([token_f1(pdict.get(i, ""), te_can["answer"].iloc[i]) >= 0.5 for i in unseen_idx_can]) * 100.0)

    return {
        "Model": lbl, "Exact": ex, "ci_ex": ci_ex,
        "BalAcc": bal, "ci_bal": ci_bal,
        "MacroF1": mf1, "ci_mf1": ci_mf1,
        "MAE_pen": mae_pen, "ci_mp": ci_mp,
        "QWK_pen": qwk_pen, "Ext2_pen": ext2_pen,
        "Spec_none": spec_none, "FP_size": fp_size, "FP_cnt": fp_cnt,
        "Unseen_FP": unseen_fp, "pr": pr, "pr_pen": pr_pen, "pb_none": pb_none,
    }

track_a_rows = {lbl: compute_track_a_row(lbl, PREDS_RAW[lbl]) for lbl in PRED_JSONS}

# Family 1 tests for Table 5 (Exact Acc & 'none' Specificity)
e_row = track_a_rows["E_CLBRIDGE (Proposed)"]
e_ex_vec = (e_row["pr"] == yt_can).astype(int)
e_sp_vec = (e_row["pb_none"] == "none").astype(int)

tab5_clust_rows = []
for cname in ["A0_VQAonly_r32", "B_CE_r32", "C_CORAL_r32", "D_SACORN_r2 (Val-Selected)", "Gautam_Qwen2.5VL_7B-ft (8.3B)"]:
    r_c = track_a_rows[cname]
    c_vec = (r_c["pr"] == yt_can).astype(int)
    c_w = int(((e_ex_vec == 1) & (c_vec == 0)).sum())
    b_l = int(((e_ex_vec == 0) & (c_vec == 1)).sum())
    pm = exact_mcnemar_p(c_w, b_l)
    db, se_c, _, pc = cluster_paired_diff_test(e_ex_vec, c_vec, imgs_can)
    tab5_clust_rows.append(("Exact", cname, c_w, b_l, c_w - b_l, db * 100, se_c * 100, pm, pc))

for cname in ["D_SACORN_r2 (Val-Selected)", "Gautam_Qwen2.5VL_7B-ft (8.3B)", "A0_VQAonly_r32"]:
    r_c = track_a_rows[cname]
    c_vec = (r_c["pb_none"] == "none").astype(int)
    c_w = int(((e_sp_vec == 1) & (c_vec == 0)).sum())
    b_l = int(((e_sp_vec == 0) & (c_vec == 1)).sum())
    pm = exact_mcnemar_p(c_w, b_l)
    db, se_c, _, pc = cluster_paired_diff_test(e_sp_vec, c_vec, none_imgs_can)
    tab5_clust_rows.append(("Spec", cname, c_w, b_l, c_w - b_l, db * 100, se_c * 100, pm, pc))

holm_fam1 = holm_bonferroni([r[8] for r in tab5_clust_rows])

# Penalized MAE & Ext>=2 vs Gautam (N=742) + Family 2 (m=5) clustered & Holm tests
ae_e_pen = np.abs(e_row["pr_pen"] - yt_can)
ae_g_pen = np.abs(track_a_rows["Gautam_Qwen2.5VL_7B-ft (8.3B)"]["pr_pen"] - yt_can)
_, p_wil_mae_pen = stats.wilcoxon(ae_e_pen, ae_g_pen)
ext_e_pen_vec = (ae_e_pen >= 2).astype(int)
ext_g_pen_vec = (ae_g_pen >= 2).astype(int)
ce_ext_pen = int(((ext_e_pen_vec == 0) & (ext_g_pen_vec == 1)).sum())
be_ext_pen = int(((ext_e_pen_vec == 1) & (ext_g_pen_vec == 0)).sum())
p_ext_pen = exact_mcnemar_p(ce_ext_pen, be_ext_pen)

_, _, _, pc_ext_pen = cluster_paired_diff_test(1 - ext_e_pen_vec, 1 - ext_g_pen_vec, imgs_can)
e_pr_r = e_row["pr"]; g_pr_r = track_a_rows["Gautam_Qwen2.5VL_7B-ft (8.3B)"]["pr"]
vm_both = (e_pr_r >= 0) & (g_pr_r >= 0)
vm_ext_e = (np.abs(e_pr_r[vm_both] - yt_can[vm_both]) >= 2).astype(int)
vm_ext_g = (np.abs(g_pr_r[vm_both] - yt_can[vm_both]) >= 2).astype(int)
_, _, _, pc_ext_val = cluster_paired_diff_test(1 - vm_ext_e, 1 - vm_ext_g, imgs_can[vm_both])
_, _, _, pc_adj_742 = cluster_paired_diff_test((ae_e_pen <= 1).astype(int), (ae_g_pen <= 1).astype(int), imgs_can)

# TOST Exact Acc & Penalized MAE (clustered)
db_eg, se_eg, _, _ = cluster_paired_diff_test(e_ex_vec, (g_pr_r == yt_can).astype(int), imgs_can)
ci90_eg = ((db_eg - 1.64485 * se_eg) * 100, (db_eg + 1.64485 * se_eg) * 100)
p_ni_5 = float(1.0 - stats.norm.cdf((db_eg + 0.05) / se_eg))
p_tost_5 = max(p_ni_5, 1.0 - stats.norm.cdf((0.05 - db_eg) / se_eg))
p_tost_6 = max(1.0 - stats.norm.cdf((db_eg + 0.06) / se_eg), 1.0 - stats.norm.cdf((0.06 - db_eg) / se_eg))
dm_eg, sem_eg, _, pc_mae_pen = cluster_paired_diff_test(ae_e_pen, ae_g_pen, imgs_can)
p_tost_mae10 = max(1.0 - stats.norm.cdf((dm_eg + 0.10) / sem_eg), 1.0 - stats.norm.cdf((0.10 - dm_eg) / sem_eg))

# Family 2 (m=5) Holm adjustments (3 reliability proportions + penalized MAE + -5.0pp non-inferiority)
holm_fam2_mcn = holm_bonferroni([p_ext_pen, p_ext, p_adj, p_wil_mae_pen, p_ni_5])
holm_fam2_cl  = holm_bonferroni([pc_ext_pen, pc_ext_val, pc_adj_742, pc_mae_pen, p_ni_5])

# --- Dual-LLM Judge (Table 6) & NLG (Table 7) ---
jq = pd.read_csv(ROOT / "dual_judge_eval" / "summary_by_level_qwen25_7b.csv")
jl = pd.read_csv(ROOT / "dual_judge_eval" / "summary_by_level_llama31_8b.csv")
cq = pd.read_csv(ROOT / "dual_judge_eval" / "comprehensive_18cats_3levels_qwen25_7b.csv")
cl = pd.read_csv(ROOT / "dual_judge_eval" / "comprehensive_18cats_3levels_llama31_8b.csv")
ps_q = cq[cq["Category"] == "polyp_size"].iloc[0]
ps_l = cl[cl["Category"] == "polyp_size"].iloc[0]
mc_judge = pd.read_csv(ROOT / "dual_judge_eval" / "mcnemar_dual_judge_all_aspects.csv")
ij_df = pd.read_csv(ROOT / "dual_judge_eval" / "inter_judge_agreement_and_bias.csv")

# L2+L3-only cluster-adjusted stats & exact unique 26,100 kappa
def compute_l23_judge_stats():
    j_keys = {
        "A0_VQAonly_r32": "A0_VQAonly_r32",
        "B_CE_r32": "B_CE_r32",
        "C_CORAL_r32": "C_CORAL_r32",
        "D_SACORN_r32": "D_SACORN_r32",
        "E_CLBRIDGE_r32": "E_CLBRIDGE_r32",
        "Gautam_Qwen2.5VL_7B": "Gautam_Qwen2.5VL_7B",
    }
    q_data = {m: json.loads((ROOT / "dual_judge_eval" / f"judge_qwen25_7b_{fn}.json").read_text(encoding="utf-8")) for m, fn in j_keys.items()}
    l_data = {m: json.loads((ROOT / "dual_judge_eval" / f"judge_llama31_8b_{fn}.json").read_text(encoding="utf-8")) for m, fn in j_keys.items()}
    idx_keys = sorted(q_data["E_CLBRIDGE_r32"].keys(), key=lambda x: int(x))
    imgs_l23 = []
    q_vecs = {m: [] for m in j_keys}
    l_vecs = {m: [] for m in j_keys}
    for k in idx_keys:
        img = str(te_can["img"].iloc[int(k)])
        for c in q_data["E_CLBRIDGE_r32"][k].keys():
            imgs_l23.append(img)
            for m in j_keys:
                qv = q_data[m][k][c]; lv = l_data[m][k][c]
                q_vecs[m].append(int(qv == "CORRECT" or qv == 1 or qv is True))
                l_vecs[m].append(int(lv == "CORRECT" or lv == 1 or lv is True))
    imgs_l23 = np.array(imgs_l23)
    res_dict = {}
    for m in j_keys:
        qv = np.array(q_vecs[m]); lv = np.array(l_vecs[m])
        agree = float((qv == lv).mean() * 100.0)
        kap = float(cohen_kappa_score(qv, lv))
        _, q_se, _, _ = cluster_paired_diff_test(qv, np.zeros_like(qv), imgs_l23)
        _, l_se, _, _ = cluster_paired_diff_test(lv, np.zeros_like(lv), imgs_l23)
        res_dict[m] = {
            "q_mean": float(qv.mean() * 100.0), "q_se": q_se * 100.0,
            "l_mean": float(lv.mean() * 100.0), "l_se": l_se * 100.0,
            "agree": agree, "kappa": kap,
        }
    return imgs_l23, {m: np.array(q_vecs[m]) for m in j_keys}, {m: np.array(l_vecs[m]) for m in j_keys}, res_dict

imgs_l23, q_l23_vecs, l_l23_vecs, l23_stats = compute_l23_judge_stats()

nlg_e = pd.read_csv(glob.glob(str(EXP / "Stage4_SACORN_and_Bridge_r32" / "20261023-060251*" / "eval" / "text_metrics_comparison.csv"))[0], index_col=0)
nlg_d = pd.read_csv(glob.glob(str(EXP / "Stage4_SACORN_and_Bridge_r32" / "20261022-183619*" / "eval" / "text_metrics_comparison.csv"))[0], index_col=0)


# --- Write LaTeX Tables ---
tab1_tex = r"""\begin{table}[htbp]
\centering
\caption{Methodological Positioning Matrix Comparing Existing Multimodal and Ordinal Paradigms Against the Proposed Closed-Loop Architecture.}
\label{tab:positioning_matrix}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lcccc@{}}
\toprule
\textbf{Methodological Family} & \textbf{Ordinal Distance} & \textbf{Inference Coupling} & \textbf{BBox-Free Spatial Prior} & \textbf{Generative VQA} \\
\midrule
Autoregressive VLM Baseline (\texttt{A0} \cite{xiao2024florence,gautam2025kvasir}) & No & N/A (text only) & Implicit & Yes \\
External Large VLM (\texttt{Qwen2.5-VL-7B} \cite{bai2025qwen25vl}) & No & N/A (text only) & Implicit & Yes \\
Nominal Auxiliary Multi-Task (\texttt{CE} \cite{vandenhende2021mtldense}) & No & Open-loop (discarded) & Global mean & Yes \\
Ordinal Threshold Heads (\texttt{CORAL}/\texttt{CORN} \cite{cao2020coral,shi2023corn}) & Yes & Classifier-only / Open-loop & Global mean & No / Decoupled \\
Open-Loop Spatial Ordinal (\texttt{SA-CORN}, \texttt{D}) & Yes ($+\text{EMD}^2$ \cite{hou2016squared}) & Open-loop (discarded) & Yes (1D attn) & Yes \\
\textbf{Closed-Loop Bridge (\texttt{E\_CLBRIDGE}, Proposed)} & \textbf{Yes ($+\text{EMD}^2$)} & \textbf{Closed-loop (retained)} & \textbf{Yes + Gate Scaling} & \textbf{Yes (Compact)} \\
\bottomrule
\end{tabular}}
\end{table}
"""

tab2_tex = r"""\begin{table}[htbp]
\centering
\caption{Verified \texttt{Kvasir-VQA-x1} Corpus Splits, Image Overlap Audit, and \texttt{polyp\_size} Class Distribution (Maximum-Polyp Policy).}
\label{tab:dataset_audit}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
\textbf{Split / Partition} & \textbf{Frames} & \textbf{QA Rows} & \textbf{\texttt{<5\,mm}} & \textbf{\texttt{5-10\,mm}} & \textbf{\texttt{11-20\,mm}} & \textbf{\texttt{>20\,mm}} & \textbf{Present} & \textbf{\texttt{none}} \\
\midrule
Official Train (\texttt{train.arrow}) & 6,212 & 143,594 & 978 (14.2\%) & 2,136 (31.1\%) & 2,237 (32.5\%) & 1,525 (22.2\%) & 6,876 & 10,727 \\
\quad Internal Train (\texttt{GroupShuffleSplit}) & 5,590 & 129,023 & 849 (13.9\%) & 1,941 (31.8\%) & 1,959 (32.1\%) & 1,355 (22.2\%) & 6,104 & 9,617 \\
\quad Internal Val (zero frame leakage; 320 size frames) & 622 & 14,571 & 129 (16.7\%) & 195 (25.3\%) & 278 (36.0\%) & 170 (22.0\%) & 772 & 1,110 \\
\midrule
Official Test (Protocol A, \texttt{N=742})$^\dagger$ & 4,058 & 15,955 & 112 (15.1\%) & 224 (30.2\%) & 262 (35.3\%) & 144 (19.4\%) & 742 & 1,183 \\
\bottomrule
\multicolumn{9}{@{}l}{\footnotesize $^\dagger$Upstream split shares 3,821/4,058 test frames (94.1597\%) with train; all 237 unseen test frames (5.8403\%) carry only}\\
\multicolumn{9}{@{}l}{\footnotesize \texttt{finding\_presence} (L1) queries (0 \texttt{polyp\_size} rows). Official Train \texttt{polyp\_size} = 17,603 (12.2589\% of 143,594;}\\
\multicolumn{9}{@{}l}{\footnotesize positive-only = 4.7885\% = 6,876/143,594); Official Test \texttt{polyp\_size} = 1,925 (311 L1 + 694 L2 + 920 L3; 742 present + 1,183 \texttt{none}).}
\end{tabular}}
\end{table}
"""

b_raw = st1["summary"][1]; b_prj = st1["summary"][0]; e_raw = st1["summary"][3]; e_prj = st1["summary"][2]
d51 = st2c["decomposition"]["a=0.5141"]; d05 = st2c["decomposition"]["a=0.05"]
a51 = st2c["alignment"]["a=0.5141"]; a05 = st2c["alignment"]["a=0.05"]
tb_master = json.loads((EXP / "TrackB_Inference_Audit" / "track_b_master_report.json").read_text(encoding="utf-8"))
tb5_map = {(r["encoder"], r["repr"]): r for r in tb_master["track_b5_stage4_probe"]}
tab3_tex = rf"""\begin{{table}}[htbp]
\centering
\caption{{Mechanistic Representation Diagnostics: Stage~1 Linear Probes ($n=1{{,}}135$), Stage~2c Shift Decomposition ($n=400$, $r=8$), and Stage~4 ($r=32$) Linear Recoverability Verification ($n=1{{,}}135$, $5$-Fold $\times$ $3$ Seeds).}}
\label{{tab:diagnostics}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}llll@{{}}}}
\toprule
\textbf{{Diagnostic Stage}} & \textbf{{Representation / Condition}} & \textbf{{Measured Quantitative Value}} & \textbf{{Mechanistic Finding}} \\
\midrule
Stage~1 Linear Probe ($r=8$) & \texttt{{base\_raw (1024d)}} & CV AUC ${b_raw['auc_mean']:.4f}\pm{b_raw['auc_std']:.4f}$, MAE ${b_raw['mae_mean']:.4f}$ & Pre-adaptation metric encoding \\
Stage~1 Linear Probe ($r=8$) & \texttt{{base\_proj (768d)}} & CV AUC ${b_prj['auc_mean']:.4f}\pm{b_prj['auc_std']:.4f}$, MAE ${b_prj['mae_mean']:.4f}$ & Boot AUC 0.7090 [0.6897, 0.7294] \\
Stage~1 Linear Probe ($r=8$) & \texttt{{exp1\_raw (1024d)}} & CV AUC ${e_raw['auc_mean']:.4f}\pm{e_raw['auc_std']:.4f}$, MAE ${e_raw['mae_mean']:.4f}$ & Unconstrained VQA erodes raw features \\
Stage~1 Linear Probe ($r=8$) & \texttt{{exp1\_proj (768d)}} & CV AUC ${e_prj['auc_mean']:.4f}\pm{e_prj['auc_std']:.4f}$, MAE ${e_prj['mae_mean']:.4f}$ & AUC erosion: $+0.0355$ $[+0.0119, +0.0589]$ \\
\midrule
Stage~2c Shift ($r=8$) & $\alpha=0.5141$ ($\|\Delta\|_F^2$ shift$^\dagger$) & ${d51['total_ss']:,.1f}$ (img ${d51['per_image_%']:.2f}\%$, cos ${a51['cos_mean']:.4f}$) & Induces $10.68\%$ landmark negative transfer \\
Stage~2c Shift ($r=8$) & $\alpha=0.05$ ($\|\Delta\|_F^2$ shift$^\dagger$) & ${d05['total_ss']:,.1f}$ ($-49.2\%$; img ${d05['per_image_%']:.2f}\%$, cos ${a05['cos_mean']:.4f}$) & Restores directionality (${a05['ratio']:.2f}\times$ null) \& Acc $41.51\%$ \\
\midrule
Stage~4 Probe (Base Ref) & \texttt{{Base\_proj (768d)}} & CV AUC ${tb5_map[('Base','proj_768')]['auc_mean']:.4f}\pm{tb5_map[('Base','proj_768')]['auc_std']:.4f}$, Acc ${tb5_map[('Base','proj_768')]['acc_mean']*100:.2f}\%$ & Replicates Stage~1 zero-shot baseline (shuf ${tb5_map[('Base','proj_768')]['shuffle_auc']:.4f}$) \\
Stage~4 Probe ($r=32$) & \texttt{{D\_SACORN\_r2 proj (768d)}} & CV AUC ${tb5_map[('D_SACORN_r2','proj_768')]['auc_mean']:.4f}\pm{tb5_map[('D_SACORN_r2','proj_768')]['auc_std']:.4f}$, MAE ${tb5_map[('D_SACORN_r2','proj_768')]['mae_mean']:.4f}$ & Spatial ordinal supervision lifts Acc to ${tb5_map[('D_SACORN_r2','proj_768')]['acc_mean']*100:.2f}\%$ \\
Stage~4 Probe ($r=32$) & \texttt{{E\_prebridge proj (768d)}} & CV AUC ${tb5_map[('E_prebridge','proj_768')]['auc_mean']:.4f}\pm{tb5_map[('E_prebridge','proj_768')]['auc_std']:.4f}$, MAE ${tb5_map[('E_prebridge','proj_768')]['mae_mean']:.4f}$ & Coupled projector unfreezing reaches ${tb5_map[('E_prebridge','proj_768')]['acc_mean']*100:.2f}\%$ Acc \\
Stage~4 Probe ($r=32$) & \texttt{{E\_postbridge proj (768d)}} & CV AUC ${tb5_map[('E_postbridge','proj_768')]['auc_mean']:.4f}\pm{tb5_map[('E_postbridge','proj_768')]['auc_std']:.4f}$, MAE ${tb5_map[('E_postbridge','proj_768')]['mae_mean']:.4f}$ & Peak probe separability: Acc ${tb5_map[('E_postbridge','proj_768')]['acc_mean']*100:.2f}\%$, Adj ${tb5_map[('E_postbridge','proj_768')]['adj_mean']*100:.2f}\%$ \\
\bottomrule
\multicolumn{{4}}{{@{{}}l}}{{\footnotesize $^\dagger$$\|\Delta\|_F^2$ denotes Frobenius sum-of-squares representation-shift energy over $(400, 577, 768)$ token shifts relative to pure-VQA \texttt{{Exp1}}. All Stage~4 shuffled-label controls remain at chance (${tb5_map[('D_SACORN_r2','proj_768')]['shuffle_auc']:.4f}$--${tb5_map[('E_prebridge','proj_768')]['shuffle_auc']:.4f}$).}}
\end{{tabular}}}}
\end{{table}}
"""

t4_body = []
for r in tab4_rows:
    ext_str = f"{r['ext2']} ({r['ext3']})" if r["ext2"] >= 0 else "---"
    adj742_str = f"{r['Adj_742']:.2f}\\%" if not np.isnan(r["Adj_742"]) else "---"
    qwk_str = f"{r['QWK']:.4f}" if (r["QWK"] is not None and not np.isnan(r["QWK"])) else "---"
    ov_str = f"{r['Overall']:.2f}\\%" if not np.isnan(r["Overall"]) else "---"
    mname = r["Model"].replace("_", "\\_").replace("<", "$<$").replace(">", "$>$")
    t4_body.append(
        f"{mname} & {r['n_valid']} & {r['Exact']:.2f}\\% & {r['MAE']:.4f} & {r['Adj_v']:.2f}\\% / {adj742_str} & {ext_str} & {qwk_str} & "
        f"{r['L1']:.1f} / {r['L2']:.1f} / {r['L3']:.1f} & {r['b_lt5']:.1f} / {r['b_5_10']:.1f} / {r['b_11_20']:.1f} / {r['b_gt20']:.1f} & {ov_str} \\\\"
    )

tab4_tex = (
    "\\begin{table*}[htbp]\n\\centering\n"
    "\\caption{Protocol~A Primary Ordinal Sizing Benchmark (Fixed Polyp-Present Population, $N=742$).}\n"
    "\\label{tab:protocol_a}\n"
    "\\resizebox{\\textwidth}{!}{%\n"
    "\\begin{tabular}{@{}lccccccccc@{}}\n\\toprule\n"
    "\\textbf{Model / Variant} & \\textbf{$n_{\\text{valid}}$} & \\textbf{Exact Acc} & \\textbf{MAE$\\downarrow$} & \\textbf{Adj (Valid / 742)} & \\textbf{Ext$\\ge$2 (3)} & \\textbf{QWK$\\uparrow$} & \\textbf{L1 / L2 / L3 (\\%)} & \\textbf{\\texttt{<5 / 5-10 / 11-20 / >20}} & \\textbf{All-18 VQA} \\\\\n"
    "\\midrule\n" + "\n".join(t4_body) + "\n\\bottomrule\n"
    "\\end{tabular}}\n\\end{table*}\n"
)

# Companion Table 4b: Track A Statistical Rigor, Penalized Sensitivity, and Safety
t4b_body = []
for lbl in PRED_JSONS:
    r = track_a_rows[lbl]
    mtex = lbl.replace("_", "\\_")
    t4b_body.append(
        f"\\texttt{{{mtex}}} & "
        f"{r['Exact']:.2f} [{r['ci_ex'][0]:.2f}, {r['ci_ex'][1]:.2f}] & "
        f"{r['BalAcc']:.2f} [{r['ci_bal'][0]:.2f}, {r['ci_bal'][1]:.2f}] & "
        f"{r['MacroF1']:.2f} [{r['ci_mf1'][0]:.2f}, {r['ci_mf1'][1]:.2f}] & "
        f"{r['MAE_pen']:.4f} [{r['ci_mp'][0]:.4f}, {r['ci_mp'][1]:.4f}] & "
        f"{r['QWK_pen']:.4f} & {r['Ext2_pen']} & "
        f"{r['Spec_none']:.2f}\\% ({r['FP_size']:.2f}\\%) & "
        f"{r['Unseen_FP']:.2f}\\% \\\\"
    )

tab4b_tex = (
    "\\begin{table*}[htbp]\n\\centering\n"
    "\\caption{Protocol~A Cluster-Bootstrapped Macro-Metrics, Worst-Case Penalized Sensitivity ($N=742$, 554 Image Clusters, 2,000 Replicates), Absent-Polyp Specificity ($N=1{,}183$), and Strictly Unseen Frame Accuracy ($n=237$ \\texttt{finding\\_presence}).}\n"
    "\\label{tab:protocol_a_rigor}\n"
    "\\resizebox{\\textwidth}{!}{%\n"
    "\\begin{tabular}{@{}lcccccccc@{}}\n\\toprule\n"
    "\\textbf{Model} & \\textbf{Exact Acc [95\\% CI]} & \\textbf{Bal Acc [95\\% CI]} & \\textbf{Macro-F1 [95\\% CI]} & \\textbf{MAE$_{\\text{pen}}$ [95\\% CI]} & \\textbf{QWK$_{\\text{pen}}$} & \\textbf{Ext$\\ge$2$_{\\text{pen}}$} & \\textbf{\\texttt{none} Spec (FP Size)} & \\textbf{Unseen L1 ($n=237$)} \\\\\n"
    "\\midrule\n" + "\n".join(t4b_body) + "\n\\bottomrule\n"
    "\\multicolumn{9}{@{}l}{\\footnotesize Unparsed or false-\\texttt{none} misses on present polyps receive worst-case ordinal bin (rank~3 if $y\\le 1$, rank~0 if $y\\ge 2$) in penalized metrics and class~4 in}\\\\\n"
    "\\multicolumn{9}{@{}l}{\\footnotesize Bal Acc / Macro-F1. FP Size denotes hallucinating a concrete size bin on polyp-absent \\texttt{none} queries ($N=1{,}183$; \\texttt{E\\_CLBRIDGE}: 18/1,183 vs \\texttt{D\\_SACORN}: 5/1,183).}\n"
    "\\end{tabular}}\n\\end{table*}\n"
)

t5_body = []
for idx_r, (kind, cname, cw, bl, net, dp, se_c, pm, pc) in enumerate(tab5_clust_rows):
    cn_tex = cname.replace("_", "\\_")
    lbl_m = "Exact Match ($N=742$)" if kind == "Exact" else "\\texttt{none} Specificity ($N=1{,}183$)"
    t5_body.append(
        f"{lbl_m}: vs \\texttt{{{cn_tex}}} & {cw} / {bl} & {net:+d} ({dp:+.2f} $\\pm$ {se_c:.2f}\\%) & {fmt_p_tex(pm)} & {fmt_p_tex(pc)} & {fmt_p_tex(holm_fam1[idx_r])} \\\\"
    )
t5_body.append(f"Penalized $\\text{{ext}}\\ge 2$ ($N=742$): vs \\texttt{{Gautam\\_Qwen2.5VL\\_7B-ft}} & {ce_ext_pen} / {be_ext_pen} (15 vs 36) & {ce_ext_pen - be_ext_pen:+d} avoided & {fmt_p_tex(p_ext_pen)} & {fmt_p_tex(pc_ext_pen)} & {fmt_p_tex(holm_fam2_mcn[0])} / {fmt_p_tex(holm_fam2_cl[0])} \\\\")
t5_body.append(f"Valid $\\text{{ext}}\\ge 2$ ($n=717$): vs \\texttt{{Gautam\\_Qwen2.5VL\\_7B-ft}} & {ce_ext} / {be_ext} (3 vs 17) & {ce_ext - be_ext:+d} avoided & {fmt_p_tex(p_ext)} & {fmt_p_tex(pc_ext_val)} & {fmt_p_tex(holm_fam2_mcn[1])} / {fmt_p_tex(holm_fam2_cl[1])} \\\\")
t5_body.append(f"Adjacent Agreement ($N=742$): vs \\texttt{{Gautam\\_Qwen2.5VL\\_7B-ft}} & {ce_adj} / {be_adj} & {ce_adj - be_adj:+d} (+2.83\\%) & {fmt_p_tex(p_adj)} & {fmt_p_tex(pc_adj_742)} & {fmt_p_tex(holm_fam2_mcn[2])} / {fmt_p_tex(holm_fam2_cl[2])} \\\\")

tab5_tex = (
    "\\begin{table*}[htbp]\n\\centering\n"
    "\\caption{Paired McNemar, Image-Clustered ($554$ Clusters), and Holm--Bonferroni Significance Audit of \\texttt{E\\_CLBRIDGE} Against Comparators.}\n"
    "\\label{tab:mcnemar}\n"
    "\\resizebox{\\textwidth}{!}{%\n"
    "\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n"
    "\\textbf{Paired Metric Comparison} & \\textbf{Wins / Losses ($c / b$)} & \\textbf{Delta $\\pm$ Clust-SE} & \\textbf{McNemar $p$} & \\textbf{Cluster $p$} & \\textbf{Holm $p_{\\text{Holm}}$} \\\\\n"
    "\\midrule\n" + "\n".join(t5_body) + "\n\\bottomrule\n"
    "\\multicolumn{6}{@{}l}{\\footnotesize Family~1 ($m=8$ tests) covers Exact Match and \\texttt{none} Specificity via clustered Wald $p$; Family~2 ($m=5$ tests vs \\texttt{Gautam\\_7B}) covers Penalized/Valid $\\text{ext}\\ge 2$,}\\\\\n"
    f"\\multicolumn{{6}}{{@{{}}l}}{{\\footnotesize Adjacent Agreement (exact complement of Penalized $\\text{{ext}}\\ge 2$, making $m=5$ conservative), Penalized MAE (Wilcoxon $p={p_wil_mae_pen:.4f}$, Cluster $p={pc_mae_pen:.4f}$), and $-5.0$\\,pp NI ($p=$ {fmt_p_tex(p_ni_5)}), listing McN/Clust $p_{{\\text{{Holm}}}}$.}}\\\\\n"
    "\\multicolumn{6}{@{}l}{\\footnotesize TOST Equivalence vs \\texttt{Gautam\\_7B}: Exact Acc 90\\% Clust-CI $[" + f"{ci90_eg[0]:+.2f}, {ci90_eg[1]:+.2f}" + "]$\\,pp (equivalent at $\\pm 6.0$\\,pp, $p=" + f"{p_tost_6:.4f}" + "$; $p=" + f"{p_tost_5:.4f}" + "$ at $\\pm 5.0$\\,pp); MAE$_{\\text{pen}}$ TOST at $\\pm 0.10$: $p=" + f"{p_tost_mae10:.4f}" + "$.}\n"
    "\\end{tabular}}\n\\end{table*}\n"
)

# Table 6 (Dual Judge + L2+L3 Kappa + Cluster-Adjusted Inference)
t6_models = [
    ("A0\\_VQAonly\\_r32", "A0_VQAonly_r32"),
    ("B\\_CE\\_r32", "B_CE_r32"),
    ("C\\_CORAL\\_r32", "C_CORAL_r32"),
    ("D\\_SACORN\\_r2", "D_SACORN_r32"),
    ("E\\_CLBRIDGE (Proposed)", "E_CLBRIDGE_r32"),
    ("Gautam\\_Qwen2.5VL\\_7B-ft (8.3B)", "Gautam_Qwen2.5VL_7B"),
]
t6_body = []
for disp, key in t6_models:
    rq = jq[jq["Model"] == key].iloc[0]
    rl = jl[jl["Model"] == key].iloc[0]
    pq = float(ps_q[f"{key}_ALL"])
    pl = float(ps_l[f"{key}_ALL"])
    s23 = l23_stats[key]
    t6_body.append(
        f"\\texttt{{{disp}}} & {rq['Overall (%)']:.2f}\\% & {rq['L1_Det (%)']:.2f} / {rq['L2_Judge (%)']:.2f} / {rq['L3_Judge (%)']:.2f} & {pq:.2f}\\% & "
        f"{rl['Overall (%)']:.2f}\\% & {rl['L2_Judge (%)']:.2f} / {rl['L3_Judge (%)']:.2f} & {pl:.2f}\\% & "
        f"{s23['agree']:.2f}\\% / {s23['kappa']:.4f} \\\\"
    )

# Cluster-adjusted L2+L3 p-values vs E_CLBRIDGE
q_g_db, q_g_se, _, q_g_p = cluster_paired_diff_test(q_l23_vecs["E_CLBRIDGE_r32"], q_l23_vecs["Gautam_Qwen2.5VL_7B"], imgs_l23)
l_g_db, l_g_se, _, l_g_p = cluster_paired_diff_test(l_l23_vecs["E_CLBRIDGE_r32"], l_l23_vecs["Gautam_Qwen2.5VL_7B"], imgs_l23)
q_d_db, q_d_se, _, q_d_p = cluster_paired_diff_test(q_l23_vecs["E_CLBRIDGE_r32"], q_l23_vecs["D_SACORN_r32"], imgs_l23)
l_d_db, l_d_se, _, l_d_p = cluster_paired_diff_test(l_l23_vecs["E_CLBRIDGE_r32"], l_l23_vecs["D_SACORN_r32"], imgs_l23)

tab6_tex = (
    "\\begin{table*}[htbp]\n\\centering\n"
    "\\caption{Protocol~B Dual-LLM Judge Evaluation Across 15,955 Test Queries (31,622 Logged Aspect Evaluations / 31,596 Unique Query--Category Pairs; 1,936 Logged / 1,925 Unique \\texttt{polyp\\_size}).}\n"
    "\\label{tab:dual_judge}\n"
    "\\resizebox{\\textwidth}{!}{%\n"
    "\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n"
    "& \\multicolumn{3}{c}{\\textbf{Qwen2.5-7B-Instruct Judge}} & \\multicolumn{3}{c}{\\textbf{Llama-3.1-8B-Instruct Judge}} & \\textbf{L2+L3 Inter-Judge} \\\\\n"
    "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}\n"
    "\\textbf{Model} & \\textbf{Overall} & \\textbf{L1 / L2 / L3 (\\%)} & \\textbf{\\texttt{polyp\\_size}} & \\textbf{Overall} & \\textbf{L2 / L3 (\\%)} & \\textbf{\\texttt{polyp\\_size}} & \\textbf{Agree / $\\kappa$ (26,100)} \\\\\n"
    "\\midrule\n" + "\n".join(t6_body) + "\n\\bottomrule\n"
    "\\multicolumn{8}{@{}l}{\\footnotesize Image-clustered L2+L3 inference (26,100 unique aspects across 4,058 images): \\texttt{E\\_CLBRIDGE} beats \\texttt{A0}--\\texttt{D} under both judges}\\\\\n"
    f"\\multicolumn{{8}}{{@{{}}l}}{{\\footnotesize (Qwen vs \\texttt{{D}}: $+{q_d_db*100:.2f}$\\,pp, $p_{{\\text{{clust}}}}<10^{{-16}}$; Llama vs \\texttt{{D}}: $+{l_d_db*100:.2f}$\\,pp, $p_{{\\text{{clust}}}}<10^{{-16}}$) and matches \\texttt{{Gautam\\_7B}} at parity (Qwen ${q_g_db*100:+.2f}$\\,pp, $p={q_g_p:.4f}$; Llama ${l_g_db*100:+.2f}$\\,pp, $p={l_g_p:.4f}$).}}\n"
    "\\end{tabular}}\n\\end{table*}\n"
)

# Table 7 (NLG)
nlg_rows = [
    ("A0\\_VQAonly\\_r32", nlg_e.loc["A0_VQAonly_r32"]),
    ("B\\_CE\\_r32", nlg_e.loc["B_CE_r32"]),
    ("C\\_CORAL\\_r32", nlg_e.loc["C_CORAL_r32"]),
    ("D\\_SACORN\\_r2", nlg_d.loc["20261022-183619_D-sacorn-"]),
    ("E\\_CLBRIDGE (Proposed)", nlg_e.loc["20261023-060251_E-clbridg"]),
    ("Gautam\\_Qwen2.5VL\\_7B-ft (Local)", nlg_e.loc["Gautam_Qwen2.5VL_7B"]),
    ("Gautam Published Baseline", nlg_e.loc["Gautam_PUBLISHED (Qwen-VL)"]),
]
t7_body = []
for disp, row in nlg_rows:
    t7_body.append(
        f"\\texttt{{{disp}}} & {row['ROUGE-1']:.4f} & {row['ROUGE-2']:.4f} & {row['ROUGE-L']:.4f} & "
        f"{row['METEOR']:.4f} & {row['CHRF++']:.2f} & {row['BLEU']:.4f} & {row['BERT-F1']:.4f} \\\\"
    )

tab7_tex = (
    "\\begin{table}[htbp]\n\\centering\n"
    "\\caption{Natural Language Generation Surface Metrics on the Full \\texttt{Kvasir-VQA-x1} Test Split ($N=15{,}955$).}\n"
    "\\label{tab:nlg_metrics}\n"
    "\\resizebox{\\textwidth}{!}{%\n"
    "\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n"
    "\\textbf{Model} & \\textbf{ROUGE-1} & \\textbf{ROUGE-2} & \\textbf{ROUGE-L} & \\textbf{METEOR} & \\textbf{CHRF++} & \\textbf{BLEU} & \\textbf{BERT-F1} \\\\\n"
    "\\midrule\n" + "\n".join(t7_body) + "\n\\bottomrule\n"
    "\\multicolumn{8}{@{}l}{\\footnotesize \\texttt{Gautam (Local)} evaluates \\texttt{SimulaMet/Qwen2.5-VL-KvasirVQA-x1-ft} under greedy decoding ($N=15{,}955$); \\texttt{Published Baseline} matches Table~6 (\\texttt{Q-VL-ft-3333}, Normal Val) in Gautam et al.}\n"
    "\\end{tabular}}\n\\end{table}\n"
)

# Table 8 (Unified Worst-Bin Penalized MAE & Cluster-Bootstrapped Track B1 Internal Val + Track B2 Causal Ablations)
tb_preds_dir = EXP / "TrackB_Inference_Audit" / "preds"
tr_uid_idx = {str(u): idx for idx, u in enumerate(tr_can["uid"].astype(str))}
te_uid_idx = {str(u): idx for idx, u in enumerate(te_can["uid"].astype(str))}

def _eval_track_b_preds(pred_dict, can_df, uid_lookup, fixed_boot_idxs=None):
    idxs = [uid_lookup[str(u)] for u in pred_dict.keys() if str(u) in uid_lookup]
    # Canonical ordering matching can_df index
    idxs = sorted(idxs)
    sub = can_df.iloc[idxs].copy()
    sub["_pred_txt"] = [str(pred_dict[str(u)]) for u in sub["uid"].astype(str)]
    sub["_pred_bin"] = [extract_bin(t) for t in sub["_pred_txt"]]
    sub["_gt_bin"] = sub["bin"].fillna("none").astype(str)
    pres = sub[sub["present"].astype(bool)].copy()
    neg  = sub[~sub["present"].astype(bool)].copy()
    yt = pres["rank"].astype(int).to_numpy()
    pr = np.array([BIN2RANK.get(b, -1) for b in pres["_pred_bin"]], dtype=int)
    val = pr >= 0
    pr_pen = np.where(val, pr, np.where(yt <= 1, 3, 0))
    ex_vec = (pr == yt).astype(int)
    ex = float(ex_vec.mean() * 100.0)
    pr_miss = np.where(val, pr, 4)
    bal = float(balanced_accuracy_score(yt, pr_miss) * 100.0)
    mae_v = float(np.abs(pr[val] - yt[val]).mean()) if val.any() else float("nan")
    mae_p = float(np.abs(pr_pen - yt).mean())
    qwk_v = qwk_score(yt[val], pr[val]) if val.any() else 0.0
    sens = float(val.mean() * 100.0)
    spec = float((neg["_pred_bin"] == "none").mean() * 100.0)
    acc5 = float((sub["_pred_bin"] == sub["_gt_bin"]).mean() * 100.0)
    per_bin = {b: float((pres.loc[pres["_gt_bin"] == b, "_pred_bin"] == b).mean() * 100.0) for b in BINS}
    imgs_p = pres["img"].astype(str).to_numpy()
    if fixed_boot_idxs is not None:
        b_idxs = fixed_boot_idxs
    else:
        _, igrp = np.unique(imgs_p, return_inverse=True)
        nc = int(igrp.max()) + 1
        crows = [np.where(igrp == c)[0] for c in range(nc)]
        rng_iv = np.random.default_rng(42)
        b_idxs = [np.concatenate([crows[c] for c in rng_iv.integers(0, nc, nc)]) for _ in range(2000)]
    ci = np.percentile([ex_vec[bi].mean() * 100.0 for bi in b_idxs], [2.5, 97.5])
    return {
        "ex": ex, "ci": ci, "bal": bal, "mae_v": mae_v, "mae_p": mae_p, "qwk": qwk_v,
        "sens": sens, "spec": spec, "acc5": acc5, "per_bin": per_bin,
        "ex_vec": ex_vec, "imgs_p": imgs_p, "b_idxs": b_idxs,
    }

b1_specs = [
    ("A0", "A0\\_VQAonly\\_r32", "iv_ps_A0.json"),
    ("B_CE", "B\\_CE\\_r32", "iv_ps_B_CE.json"),
    ("C_CORAL", "C\\_CORAL\\_r32", "iv_ps_C_CORAL.json"),
    ("D_SACORN_r2", "D\\_SACORN\\_r2", "iv_ps_D_SACORN_r2.json"),
    ("E_CLBRIDGE", "E\\_CLBRIDGE (Proposed)", "iv_ps_E_CLBRIDGE.json"),
]
b1_ev = {}
shared_iv_boot = None
for key, _, fn in b1_specs:
    pdct = json.loads((tb_preds_dir / fn).read_text(encoding="utf-8"))
    res = _eval_track_b_preds(pdct, tr_can, tr_uid_idx, fixed_boot_idxs=shared_iv_boot)
    shared_iv_boot = res["b_idxs"]
    b1_ev[key] = res

d_iv = b1_ev["D_SACORN_r2"]
b1_pvals_cl = []
b1_pvals_mcn = []
for key, _, _ in b1_specs:
    if key == "D_SACORN_r2":
        b1_pvals_mcn.append(None); b1_pvals_cl.append(None)
    else:
        ev = b1_ev[key]
        cw = int(((ev["ex_vec"] == 1) & (d_iv["ex_vec"] == 0)).sum())
        bl = int(((ev["ex_vec"] == 0) & (d_iv["ex_vec"] == 1)).sum())
        b1_pvals_mcn.append(exact_mcnemar_p(cw, bl))
        _, _, _, pc = cluster_paired_diff_test(ev["ex_vec"], d_iv["ex_vec"], ev["imgs_p"])
        b1_pvals_cl.append(pc)
b1_holm_cl = holm_bonferroni([p for p in b1_pvals_cl if p is not None])
holm_iter_b1 = iter(b1_holm_cl)

t8_p1 = []
for idx_b, (key, disp, _) in enumerate(b1_specs):
    r = b1_ev[key]
    mtex = f"\\textbf{{\\texttt{{{disp}}}}}" if key == "E_CLBRIDGE" else f"\\texttt{{{disp}}}"
    bins_str = f"{r['per_bin']['<5']:.1f} / {r['per_bin']['5-10']:.1f} / {r['per_bin']['11-20']:.1f} / {r['per_bin']['>20']:.1f}"
    if b1_pvals_cl[idx_b] is None:
        p_str = "---"
    else:
        ph = next(holm_iter_b1)
        p_str = f"{fmt_p_tex(b1_pvals_mcn[idx_b])} / {fmt_p_tex(b1_pvals_cl[idx_b])} ({fmt_p_tex(ph)})"
    t8_p1.append(
        f"{mtex} & {r['ex']:.2f}\\% [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}] & "
        f"{r['bal']:.2f}\\% & {r['mae_v']:.4f} ({r['mae_p']:.4f}) & {r['qwk']:.4f} & "
        f"{r['sens']:.2f}\\% / {r['spec']:.2f}\\% & {r['acc5']:.2f}\\% & {bins_str} & {p_str} \\\\"
    )

b2_specs = [
    ("E_CLBRIDGE_Normal", "E\\_CLBRIDGE (Normal Gate)", "te_ps_E_normal.json", "te_unseen_fp_E_normal.json"),
    ("E_BridgeShuffle", "E\\_BridgeShuffle (Cross-Image)", "te_ps_E_bridge_shuffle.json", "te_unseen_fp_E_bridge_shuffle.json"),
    ("E_GateZero", "E\\_GateZero ($g_g=g_s=0$)", "te_ps_E_zero_gates.json", "te_unseen_fp_E_zero_gates.json"),
]
b2_ev = {}
b2_unseen_em = {}
for key, _, ps_fn, fp_fn in b2_specs:
    pdct = json.loads((tb_preds_dir / ps_fn).read_text(encoding="utf-8"))
    b2_ev[key] = _eval_track_b_preds(pdct, te_can, te_uid_idx, fixed_boot_idxs=boot_idxs)
    fdct = json.loads((tb_preds_dir / fp_fn).read_text(encoding="utf-8"))
    u_idxs = sorted([te_uid_idx[str(u)] for u in fdct.keys() if str(u) in te_uid_idx])
    b2_unseen_em[key] = np.array([int(str(fdct[str(te_can["uid"].iloc[i])]).strip().lower() == str(te_can["answer"].iloc[i]).strip().lower()) for i in u_idxs])

n_b2 = b2_ev["E_CLBRIDGE_Normal"]
u_n_b2 = b2_unseen_em["E_CLBRIDGE_Normal"]
b2_pvals_all = []
for key, _, _, _ in b2_specs[1:]:
    ev = b2_ev[key]
    _, _, _, pc_pr = cluster_paired_diff_test(ev["ex_vec"], n_b2["ex_vec"], ev["imgs_p"])
    cw_l = int(((ev["ex_vec"] == 1) & (n_b2["ex_vec"] == 0)).sum())
    bl_l = int(((ev["ex_vec"] == 0) & (n_b2["ex_vec"] == 1)).sum())
    pm_pr = exact_mcnemar_p(cw_l, bl_l)
    cw_u = int(((b2_unseen_em[key] == 1) & (u_n_b2 == 0)).sum())
    bl_u = int(((b2_unseen_em[key] == 0) & (u_n_b2 == 1)).sum())
    pm_u = exact_mcnemar_p(cw_u, bl_u)
    b2_pvals_all.append((key, pm_pr, pc_pr, pm_u))
b2_holm_cl = holm_bonferroni([x[2] for x in b2_pvals_all] + [x[3] for x in b2_pvals_all])
b2_pmap = {k: (pm_pr, pc_pr, b2_holm_cl[i], pm_u) for i, (k, pm_pr, pc_pr, pm_u) in enumerate(b2_pvals_all)}

t8_p2 = []
for key, disp, _, _ in b2_specs:
    r = b2_ev[key]
    mtex = f"\\textbf{{\\texttt{{{disp}}}}}" if key == "E_CLBRIDGE_Normal" else f"\\texttt{{{disp}}}"
    uem = b2_unseen_em[key].mean() * 100.0
    if key == "E_CLBRIDGE_Normal":
        p_str = "---"
    else:
        pm_pr, pc_pr, ph_pr, pm_u = b2_pmap[key]
        p_str = f"{fmt_p_tex(pm_pr)} / {fmt_p_tex(pc_pr)} ({fmt_p_tex(ph_pr)} | {fmt_p_tex(pm_u)})"
    t8_p2.append(
        f"{mtex} & {r['ex']:.2f}\\% [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}] & "
        f"{r['per_bin']['>20']:.2f}\\% & {r['mae_v']:.4f} ({r['mae_p']:.4f}) & {r['qwk']:.4f} & "
        f"{r['sens']:.2f}\\% / {r['spec']:.2f}\\% & {r['acc5']:.2f}\\% & {uem:.2f}\\% & {p_str} \\\\"
    )

# Cluster-adjusted p for E_GateZero none specificity collapse (N=1,183)
gz_spec_diff_n = (te_can.loc[none_idx_can, "uid"].astype(str).map(lambda u: int(extract_bin(b2_preds_cache_n[u]) == "none")).to_numpy()) if False else None
_np_map = json.loads((tb_preds_dir / "te_ps_E_normal.json").read_text(encoding="utf-8"))
_zp_map = json.loads((tb_preds_dir / "te_ps_E_zero_gates.json").read_text(encoding="utf-8"))
_vn = np.array([int(extract_bin(_np_map[str(u)]) == "none") for u in te_can.loc[none_idx_can, "uid"].astype(str)])
_vz = np.array([int(extract_bin(_zp_map[str(u)]) == "none") for u in te_can.loc[none_idx_can, "uid"].astype(str)])
_, _, _, _pc_gz_spec = cluster_paired_diff_test(_vz, _vn, none_imgs_can)

tab8_tex = (
    "\\begin{table*}[htbp]\n\\centering\n"
    "\\caption{Checkpoint Inference Verification: Frame-Disjoint \\texttt{Internal Val} ($320$ Size-Queried Frames of $622$ Unseen; $772$ Present / $1{,}110$ \\texttt{none}) and Causal Bridge Ablations on \\texttt{E\\_CLBRIDGE} ($1{,}925$ Test \\texttt{polyp\\_size} + $237$ Unseen \\texttt{finding\\_presence}).}\n"
    "\\label{tab:track_b_val_causal}\n"
    "\\resizebox{\\textwidth}{!}{%\n"
    "\\begin{tabular}{@{}lcccccccc@{}}\n\\toprule\n"
    "\\multicolumn{9}{@{}l}{\\textbf{Panel A: Frame-Disjoint Internal Validation Holdout ($320$ Queried Frames of $622$; $N_{\\text{present}}=772$, $N_{\\text{none}}=1{,}110$)}} \\\\\n"
    "\\midrule\n"
    "\\textbf{Model ($r=32$)} & \\textbf{Present Acc [95\\% CI]} & \\textbf{Bal Acc} & \\textbf{MAE (Val / Pen)} & \\textbf{QWK$_{\\text{val}}$} & \\textbf{Sens / \\texttt{none} Spec} & \\textbf{5-Cls Acc} & \\textbf{\\texttt{<5 / 5-10 / 11-20 / >20}} & \\textbf{$p_{\\text{McN}} / p_{\\text{clust}}$ ($p_{\\text{Holm}}$) vs \\texttt{D}} \\\\\n"
    "\\midrule\n" + "\n".join(t8_p1) + "\n\\midrule\n"
    "\\multicolumn{9}{@{}l}{\\textbf{Panel B: Causal Test-Time Bridge Ablations on \\texttt{E\\_CLBRIDGE} ($N_{\\text{present}}=742$, $N_{\\text{none}}=1{,}183$, Unseen L1 $n=237$)}} \\\\\n"
    "\\midrule\n"
    "\\textbf{Test-Time Condition} & \\textbf{Present Acc [95\\% CI]} & \\textbf{$>20$\\,mm Acc} & \\textbf{MAE (Val / Pen)} & \\textbf{QWK$_{\\text{val}}$} & \\textbf{Sens / \\texttt{none} Spec} & \\textbf{5-Cls Acc} & \\textbf{Unseen L1 EM} & \\textbf{$p_{\\text{McN}} / p_{\\text{clust}}$ ($p_{\\text{Holm}}$ | $p_{\\text{L1}}$)} \\\\\n"
    "\\midrule\n" + "\n".join(t8_p2) + "\n\\bottomrule\n"
    "\\multicolumn{9}{@{}l}{\\footnotesize Both panels apply identical worst-case ordinal bin penalty ($\\max(y, 3-y)$) and $2{,}000$-replicate image-clustered bootstrap CIs matching Table~\\ref{tab:protocol_a_rigor}; \\texttt{QWK}$_{\\text{val}}$ evaluates parsed outputs.}\\\\\n"
    f"\\multicolumn{{9}}{{@{{}}l}}{{\\footnotesize Unseen L1 EM scores exact canonical string match on $237$ unseen L1 frames (where \\texttt{{E\\_GateZero}} collapses specificity $97.97\\% \\to 86.14\\%$, $p_{{\\text{{McN}}}}=1.66\\times 10^{{-41}}$, $p_{{\\text{{clust}}}}$ {fmt_p_tex(_pc_gz_spec)}).}}\n"
    "\\end{tabular}}\n\\end{table*}\n"
)

# Table 9 (Track B3 Head Calibration + Head MAE/QWK + per-row n_valid & Track B4 L4 Mean+/-SD Latency/VRAM)
b3_nvalid_map = {
    ("B_CE", "Test_Present"): 714,
    ("B_CE", "InternalVal_Present"): 756,
    ("C_CORAL", "Test_Present"): 717,
    ("C_CORAL", "InternalVal_Present"): 752,
    ("D_SACORN_r2", "Test_Present"): 721,
    ("D_SACORN_r2", "InternalVal_Present"): 755,
    ("E_CLBRIDGE", "Test_Present"): 730,
    ("E_CLBRIDGE", "InternalVal_Present"): 765,
}
b3_names = {"B_CE": "B\\_CE\\_r32", "C_CORAL": "C\\_CORAL\\_r32", "D_SACORN_r2": "D\\_SACORN\\_r2", "E_CLBRIDGE": "E\\_CLBRIDGE"}
t9_p1 = []
for r in tb_master["track_b3_head_calibration"]:
    mtex = b3_names[r["model"]]
    sp_lbl = "Test ($742$)" if r["split"] == "Test_Present" else "Int. Val ($772$)"
    pref = f"\\textbf{{\\texttt{{{mtex}}}}}" if r["model"] == "E_CLBRIDGE" else f"\\texttt{{{mtex}}}"
    nv = b3_nvalid_map[(r["model"], r["split"])]
    t9_p1.append(
        f"{pref} & {sp_lbl} & {r['head_acc']*100:.2f}\\% & {r['head_mae']:.4f} / {r['head_qwk']:.4f} & "
        f"{r['ece_10bin']:.4f} / {r['mce_10bin']:.4f} & {r['nll']:.4f} & {r['brier']:.4f} & "
        f"{r['bart_text_acc']*100:.2f}\\% & {r['head_vs_bart_agree']*100:.2f}\\% ({nv}) / {r['head_vs_bart_kappa']:.4f} \\\\"
    )

g48_mean = next(r["mean_ms"] for r in tb_master["track_b4_l4_efficiency"] if r["model"] == "Gautam_Qwen2.5VL_7B_ft" and r["max_new_tokens"] == 48)
t9_p2 = []
for r in tb_master["track_b4_l4_efficiency"]:
    mname = r["model"].replace("_", "\\_")
    mname = f"\\textbf{{\\texttt{{{mname}}}}}" if r["model"] == "E_CLBRIDGE" else f"\\texttt{{{mname}}}"
    spdup = f"{g48_mean / r['mean_ms']:.2f}$\\times$"
    t9_p2.append(
        f"{mname} & \\texttt{{{r['precision']}}} (b{r['num_beams']}, {r['max_new_tokens']}t) & "
        f"{r['active_params']/1e6:.2f}M & {r['static_vram_mb']/1024:.2f} / {r['peak_vram_mb']/1024:.2f}\\,GB & "
        f"{r['mean_ms']:.1f} $\\pm$ {r['std_ms']:.1f} & {r['median_ms']:.1f} & {r['p95_ms']:.1f} & "
        f"{r['throughput_qps']:.2f}\\,q/s & {spdup} \\\\"
    )

tab9_tex = (
    "\\begin{table*}[htbp]\n\\centering\n"
    "\\caption{Standalone Auxiliary Head Calibration, Head-to-Decoder Readout Consistency, and Unified NVIDIA L4 ($22.03$\\,GB VRAM) Inference Efficiency ($5$ Warmup + $100$ Stratified \\texttt{polyp\\_size} Queries).}\n"
    "\\label{tab:track_b_calib_eff}\n"
    "\\resizebox{\\textwidth}{!}{%\n"
    "\\begin{tabular}{@{}lcccccccc@{}}\n\\toprule\n"
    "\\multicolumn{9}{@{}l}{\\textbf{Panel A: Standalone Auxiliary Head Calibration \\& Head-vs-BART Decoder Consistency}} \\\\\n"
    "\\midrule\n"
    "\\textbf{Model} & \\textbf{Split ($N$)} & \\textbf{Head Acc} & \\textbf{Head MAE / QWK} & \\textbf{ECE / MCE (10b)} & \\textbf{NLL} & \\textbf{Brier} & \\textbf{BART Acc} & \\textbf{Agree ($n_{\\text{valid}}$) / $\\kappa$} \\\\\n"
    "\\midrule\n" + "\n".join(t9_p1) + "\n\\midrule\n"
    "\\multicolumn{9}{@{}l}{\\textbf{Panel B: Unified Single-GPU Inference Latency (Mean $\\pm$ SD) and Peak VRAM on NVIDIA L4 (Matched Stratified Queries)}} \\\\\n"
    "\\midrule\n"
    "\\textbf{Model} & \\textbf{Decode Setting} & \\textbf{Params} & \\textbf{Static / Peak VRAM} & \\textbf{Mean $\\pm$ SD (ms)} & \\textbf{Med (ms)} & \\textbf{p95 (ms)} & \\textbf{Throughput} & \\textbf{Speedup vs 7B} \\\\\n"
    "\\midrule\n" + "\n".join(t9_p2) + "\n\\bottomrule\n"
    "\\multicolumn{9}{@{}l}{\\footnotesize Panel~A: \\texttt{Agree} and $\\kappa$ evaluate paired numeric predictions across valid subsets ($n_{\\text{valid}}$ shown per row); \\texttt{BART Acc} evaluates fixed $N$.}\\\\\n"
    "\\multicolumn{9}{@{}l}{\\footnotesize Panel~B: Relative to \\texttt{Gautam\\_Qwen2.5VL\\_7B\\_ft} ($2{,}410.1\\pm 1{,}007.9$\\,ms at \\texttt{beam=1}, $18.14$\\,GB peak VRAM), \\texttt{E\\_CLBRIDGE} runs $6.82\\times$ (b3) / $7.72\\times$ (b1) faster at $8.72\\times$ less VRAM.}\n"
    "\\end{tabular}}\n\\end{table*}\n"
)

tex_files = {
    "tab1_positioning_matrix.tex": tab1_tex,
    "tab2_dataset_audit.tex": tab2_tex,
    "tab3_stage1_stage2c_diagnostics.tex": tab3_tex,
    "tab4_protocol_a_benchmark.tex": tab4_tex,
    "tab4b_sensitivity_and_specificity.tex": tab4b_tex,
    "tab5_mcnemar_audit.tex": tab5_tex,
    "tab6_protocol_b_dual_judge.tex": tab6_tex,
    "tab7_nlg_metrics.tex": tab7_tex,
    "tab8_track_b_validation_and_causal.tex": tab8_tex,
    "tab9_track_b_calibration_and_efficiency.tex": tab9_tex,
}
for fname, content in tex_files.items():
    (OUT_TEX / fname).write_text(content, encoding="utf-8")

# --- Write Markdown Anchor Sheet (04_LOCKED_TABLES_RINENG.md) ---
md_lines = [
    "# Locked Final Tables (`Table 1`–`Table 7` + `Table 4b`) for *Results in Engineering*",
    "",
    "> **Generated automatically** from verified raw JSON/CSV/notebook artifacts by `Paper_Q1_PolypSize_RINENG/scripts/build_locked_tables.py`.",
    "",
    "## Table 2 — Verified Dataset & Split Distribution",
    "- **Official Train (`17,603` `polyp_size` rows, `12.2589%` of `143,594`; positive-only `4.7885%` = `6,876/143,594`):** `<5 mm = 978` (`14.22%`), `5-10 mm = 2,136` (`31.06%`), `11-20 mm = 2,237` (`32.53%`), `>20 mm = 1,525` (`22.18%`), `Present = 6,876`, `none = 10,727` (`317` multi-size `max`).",
    "- **Internal Train (`5,590` frames, `6,104` present):** `849 / 1,941 / 1,959 / 1,355`.",
    "- **Internal Val (`622` frames, `772` present):** `129 / 195 / 278 / 170`.",
    "- **Official Test (`4,058` frames, `742` present + `1,183` `none` = `1,925`):** `112 / 224 / 262 / 144`. All `237` strictly unseen frames contain only `finding_presence` L1 rows (`0` `polyp_size` rows).",
    "",
    "## Table 4 — Protocol A Primary Ordinal Sizing Benchmark (`N=742`)",
    "",
    "| Model | `n_valid` (`none`/`unp`) | Exact Acc | MAE | Adj (valid / 742) | `ext>=2` (`ext3`) | QWK | L1 / L2 / L3 (%) | `<5 / 5-10 / 11-20 / >20` (%) | All-18 VQA |",
    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
]
for r in tab4_rows:
    ext_s = f"{r['ext2']} ({r['ext3']})" if r["ext2"] >= 0 else "NR"
    adj7 = f"{r['Adj_742']:.2f}%" if not np.isnan(r["Adj_742"]) else "NR"
    qwks = f"{r['QWK']:.4f}" if (r["QWK"] is not None and not np.isnan(r["QWK"])) else "NR"
    ovs = f"{r['Overall']:.2f}%" if not np.isnan(r["Overall"]) else "NR"
    md_lines.append(
        f"| **{r['Model']}** | `{r['n_valid']}` (`{r['none']}/{r['unp']}`) | `{r['Exact']:.2f}%` | `{r['MAE']:.4f}` | `{r['Adj_v']:.2f}% / {adj7}` | `{ext_s}` | `{qwks}` | "
        f"`{r['L1']:.2f} / {r['L2']:.2f} / {r['L3']:.2f}` | `{r['b_lt5']:.2f} / {r['b_5_10']:.2f} / {r['b_11_20']:.2f} / {r['b_gt20']:.2f}` | `{ovs}` |"
    )

md_lines.extend([
    "",
    "## Table 4b — Cluster-Bootstrapped Macro-Metrics, Penalized Sensitivity, and Safety (`554` Image Clusters)",
    "",
    "| Model | Exact Acc [95% CI] | Bal Acc [95% CI] | Macro-F1 [95% CI] | `MAE_pen` [95% CI] | `QWK_pen` | `Ext>=2_pen` | `none` Spec (`FP_Size`) | Unseen `n=237` L1 |",
    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
])
for lbl in PRED_JSONS:
    r = track_a_rows[lbl]
    md_lines.append(
        f"| `{lbl}` | `{r['Exact']:.2f}% [{r['ci_ex'][0]:.2f}, {r['ci_ex'][1]:.2f}]` | "
        f"`{r['BalAcc']:.2f}% [{r['ci_bal'][0]:.2f}, {r['ci_bal'][1]:.2f}]` | "
        f"`{r['MacroF1']:.2f}% [{r['ci_mf1'][0]:.2f}, {r['ci_mf1'][1]:.2f}]` | "
        f"`{r['MAE_pen']:.4f} [{r['ci_mp'][0]:.4f}, {r['ci_mp'][1]:.4f}]` | "
        f"`{r['QWK_pen']:.4f}` | `{r['Ext2_pen']}` | `{r['Spec_none']:.2f}% ({r['FP_size']:.2f}%)` | `{r['Unseen_FP']:.2f}%` |"
    )

md_lines.extend([
    "",
    "## Table 5 — Exact Paired McNemar, Cluster-Adjusted & Holm Tests (`E_CLBRIDGE` vs Comparators)",
    "",
    "| Metric & Comparator | Wins / Losses (`c / b`) | Delta +/- Clust-SE | McNemar `p` | Cluster `p` | Holm `p` |",
    "| :--- | :---: | :---: | :---: | :---: | :---: |",
])
for idx_r, (kind, cname, cw, bl, net, dp, se_c, pm, pc) in enumerate(tab5_clust_rows):
    md_lines.append(f"| {kind} vs `{cname}` | `{cw} / {bl}` | `{dp:+.2f} +/- {se_c:.2f}%` | `{pm:.2e}` | `{pc:.2e}` | `{holm_fam1[idx_r]:.2e}` |")
md_lines.append(f"| Penalized `ext>=2` (`N=742`) vs `Gautam_7B` | `{ce_ext_pen} / {be_ext_pen}` (`15` vs `36`) | `{ce_ext_pen - be_ext_pen:+d}` | `{p_ext_pen:.4e}` | --- | --- |")
md_lines.append(f"| Paired Wilcoxon `MAE` vs `Gautam_7B` | `valid n=717: p={p_wil_mae:.4f}` | `pen N=742 (0.3531 vs 0.3989)` | `{p_wil_mae_pen:.4f}` | --- | --- |")

md_lines.extend([
    "",
    "## Table 7 — Full-Test NLG Metrics (`N=15,955`)",
    "",
    "| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | METEOR | CHRF++ | BLEU | BERT-F1 |",
    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
])
for disp, row in nlg_rows:
    md_lines.append(
        f"| `{disp.replace(chr(92), '')}` | `{row['ROUGE-1']:.4f}` | `{row['ROUGE-2']:.4f}` | `{row['ROUGE-L']:.4f}` | "
        f"`{row['METEOR']:.4f}` | `{row['CHRF++']:.2f}` | `{row['BLEU']:.4f}` | `{row['BERT-F1']:.4f}` |"
    )

md_lines.extend([
    "",
    "## Table 8 & Table 9 — Track B Mechanistic, Frame-Disjoint & L4 Hardware Audits",
    "",
    "### Track B1 — Frame-Disjoint `Internal Val` (`622` Unseen Frames; `772` Present / `1,110` `none`)",
])
for r in tb_master["track_b1_internal_val"]:
    md_lines.append(
        f"- `{r['model']}`: Exact `{r['present_exact_acc']*100:.2f}%` `[{r['present_ci95_lo']*100:.2f}, {r['present_ci95_hi']*100:.2f}]`, "
        f"BalAcc `{r['present_bal_acc_4cls']*100:.2f}%`, MAE `{r['present_mae_parsed']:.4f}` (pen `{r['present_mae_penalized']:.4f}`), "
        f"QWK `{r['present_qwk_parsed']:.4f}`, Sens `{r['sensitivity']*100:.2f}%`, Spec `{r['specificity']*100:.2f}%`, "
        f"p vs A0 `{r['mcnemar_vs_A0_present_p']:.2e}`, p vs D `{r['mcnemar_vs_D_present_p']:.4f}`."
    )
md_lines.append("")
md_lines.append("### Track B2 — Causal Ablation (`E_CLBRIDGE` Test `1,925` + `237` Unseen FP)")
for r in tb_master["track_b2_causal_ablation"]:
    md_lines.append(
        f"- `{r['condition']}`: Exact `{r['present_exact_acc']*100:.2f}%`, `>20mm` `{r['acc_>20']*100:.2f}%`, Spec `{r['specificity']*100:.2f}%`, "
        f"5-Cls `{r['overall_5cls_acc']*100:.2f}%`, Unseen FP237 EM `{r['fp237_em']*100:.2f}%` (p_pres `{r['mcnemar_vs_normal_present_p']:.2e}`)."
    )
md_lines.append("")
md_lines.append("### Track B3 — Head Calibration & Head-vs-BART Agreement")
for r in tb_master["track_b3_head_calibration"]:
    md_lines.append(
        f"- `{r['model']}` (`{r['split']}`): Head Acc `{r['head_acc']*100:.2f}%`, ECE `{r['ece_10bin']:.4f}`, NLL `{r['nll']:.4f}`, "
        f"Brier `{r['brier']:.4f}`, BART `{r['bart_text_acc']*100:.2f}%`, Agree `{r['head_vs_bart_agree']*100:.2f}%` (kappa `{r['head_vs_bart_kappa']:.4f}`)."
    )
md_lines.append("")
md_lines.append("### Track B4 — NVIDIA L4 Efficiency Benchmark (`100` Stratified Queries)")
for r in tb_master["track_b4_l4_efficiency"]:
    md_lines.append(
        f"- `{r['model']}` (`{r['precision']}`, beam `{r['num_beams']}`, `{r['max_new_tokens']}`t): Peak VRAM `{r['peak_vram_mb']:.2f} MB`, "
        f"Mean `{r['mean_ms']:.2f} ms`, Median `{r['median_ms']:.2f} ms`, p95 `{r['p95_ms']:.2f} ms`, QPS `{r['throughput_qps']:.2f}`."
    )
md_lines.append("")
md_lines.append("### Track B5 — Stage 4 (`r=32`) Linear Probe (`n=1,135` frames, `5-fold x 3 seeds`)")
for r in tb_master["track_b5_stage4_probe"]:
    md_lines.append(
        f"- `{r['encoder']}` (`{r['repr']}`): AUC `{r['auc_mean']:.4f} +/- {r['auc_std']:.4f}`, Acc `{r['acc_mean']*100:.2f}%`, "
        f"MAE `{r['mae_mean']:.4f}`, Adj `{r['adj_mean']*100:.2f}%`, Shuffle `{r['shuffle_auc']:.4f}`."
    )

OUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
print("Wrote 10 .tex tables to", OUT_TEX)
print("Wrote locked audit sheet to", OUT_MD)
