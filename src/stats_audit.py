"""Cluster-aware bootstrap CIs, exact McNemar tests, Holm-Bonferroni, and Protocol A metrics."""

from typing import Dict, Iterable, List, Tuple
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score

from .parsing import ALL_5CLS, BIN2IDX, BINS, extract_bin, token_f1


def cluster_bootstrap_ci(
    y_true: Iterable, y_pred: Iterable, clusters: Iterable, n_boot: int = 2000, seed: int = 42
) -> Tuple[float, float]:
    """Compute 95% CI resampled over image_id clusters."""
    rng = np.random.default_rng(seed)
    df_tmp = pd.DataFrame({"c": list(clusters), "yt": list(y_true), "yp": list(y_pred)})
    grouped = [g for _, g in df_tmp.groupby("c", sort=True)]
    n_c = len(grouped)
    accs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_c, size=n_c)
        samp = pd.concat([grouped[k] for k in idx], ignore_index=True)
        accs.append(float((samp["yt"] == samp["yp"]).mean()))
    lo, hi = np.percentile(accs, [2.5, 97.5])
    return float(lo), float(hi)


def mcnemar_exact(corr_a: Iterable[bool], corr_b: Iterable[bool]) -> Dict[str, float]:
    """Exact two-sided binomial McNemar test on discordant pairs."""
    a = np.asarray(list(corr_a), dtype=bool)
    b = np.asarray(list(corr_b), dtype=bool)
    b_only = int((~a & b).sum())
    a_only = int((a & ~b).sum())
    n_disc = a_only + b_only
    if n_disc == 0:
        return {"a_only": 0, "b_only": 0, "p_exact": 1.0}
    res = binomtest(b_only, n_disc, 0.5, alternative="two-sided")
    return {"a_only": a_only, "b_only": b_only, "p_exact": float(res.pvalue)}


def holm_bonferroni(pvals: List[float]) -> List[float]:
    """Step-down Holm-Bonferroni family-wise error correction."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def compute_polyp_metrics(
    df_sub: pd.DataFrame, uid_to_pred: Dict[str, str], n_boot: int = 2000
) -> Dict[str, object]:
    """Evaluate fixed-population Protocol A, valid-only vs penalized metrics, and none specificity."""
    gt_bin = df_sub["bin"].fillna("none").astype(str).tolist()
    pred_txt = [uid_to_pred.get(str(u), "") for u in df_sub["uid"].tolist()]
    pred_bin = [extract_bin(t) for t in pred_txt]
    f1s = [token_f1(t, a) for t, a in zip(pred_txt, df_sub["answer"].astype(str).tolist())]
    em = [float(str(t).strip().lower() == str(a).strip().lower()) for t, a in zip(pred_txt, df_sub["answer"].astype(str).tolist())]

    df_eval = df_sub[["uid", "img", "bin", "present"]].copy()
    df_eval["pred_bin"] = pred_bin
    df_eval["gt_bin"] = gt_bin
    df_eval["exact_5cls"] = df_eval["pred_bin"] == df_eval["gt_bin"]
    df_eval["gt_present"] = df_eval["present"].astype(bool)
    df_eval["pred_present"] = df_eval["pred_bin"].isin(BINS)
    df_eval["pred_unparsed"] = df_eval["pred_bin"] == "unparsed"

    pres = df_eval[df_eval["gt_present"]].copy()
    pres["yt_idx"] = pres["gt_bin"].map(BIN2IDX)
    pres["yp_idx"] = pres["pred_bin"].map(BIN2IDX)
    pres["is_parsed_bin"] = pres["yp_idx"].notna()
    pres["exact"] = pres["gt_bin"] == pres["pred_bin"]

    pen_yp = pres["yp_idx"].fillna(-99).to_numpy()
    yt_np = pres["yt_idx"].to_numpy()
    pen_err = np.where(pres["is_parsed_bin"].to_numpy(), np.abs(pen_yp - yt_np), np.maximum(yt_np, 3.0 - yt_np))
    parsed_sub = pres[pres["is_parsed_bin"]]
    mae_parsed = float(np.abs(parsed_sub["yp_idx"] - parsed_sub["yt_idx"]).mean()) if len(parsed_sub) else float("nan")
    adj_parsed = float((np.abs(parsed_sub["yp_idx"] - parsed_sub["yt_idx"]) <= 1).mean()) if len(parsed_sub) else 0.0
    mae_penalized = float(pen_err.mean())
    adj_incl_miss = float(np.where(pres["is_parsed_bin"], np.abs(pen_yp - yt_np) <= 1, False).mean())

    qwk_parsed = (
        float(cohen_kappa_score(parsed_sub["yt_idx"], parsed_sub["yp_idx"], weights="quadratic"))
        if len(parsed_sub) > 0
        else 0.0
    )
    recalls_4 = [float((pres.loc[pres["gt_bin"] == b, "pred_bin"] == b).mean()) for b in BINS]
    bal_acc_4 = float(np.mean(recalls_4))
    ci_lo, ci_hi = cluster_bootstrap_ci(pres["gt_bin"], pres["pred_bin"], pres["img"], n_boot=n_boot)

    neg = df_eval[~df_eval["gt_present"]]
    sensitivity = float(pres["pred_present"].mean()) if len(pres) else 0.0
    specificity = float((neg["pred_bin"] == "none").mean()) if len(neg) else 0.0
    presence_acc = float((df_eval["gt_present"] == df_eval["pred_present"]).mean()) if len(df_eval) else 0.0
    per_bin = {f"acc_{b}": float((pres.loc[pres["gt_bin"] == b, "pred_bin"] == b).mean()) for b in BINS}

    return {
        "n_total": int(len(df_eval)),
        "n_present": int(len(pres)),
        "n_none": int(len(neg)),
        "present_exact_acc": float(pres["exact"].mean()),
        "present_ci95_lo": ci_lo,
        "present_ci95_hi": ci_hi,
        "present_bal_acc_4cls": bal_acc_4,
        "present_mae_parsed": mae_parsed,
        "present_mae_penalized": mae_penalized,
        "present_adj_parsed": adj_parsed,
        "present_adj_incl_miss": adj_incl_miss,
        "present_qwk_parsed": qwk_parsed,
        "present_miss_rate": float((~pres["is_parsed_bin"]).mean()),
        "unparsed_count_all": int(df_eval["pred_unparsed"].sum()),
        "overall_5cls_acc": float(df_eval["exact_5cls"].mean()),
        "presence_acc": presence_acc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "mean_token_f1": float(np.mean(f1s)),
        "exact_string_match": float(np.mean(em)),
        **per_bin,
    }
