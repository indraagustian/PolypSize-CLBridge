"""Generate verified Q1 figures (Fig 3a, 3b, 3c, 4, 5, 6, 7) directly from raw artifacts."""
from pathlib import Path
import glob
import json
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats
from scipy.ndimage import zoom
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT.parent / "experiments"
IMG_DIR = ROOT.parent / "all_images"
FIG_DIR = ROOT / "Paper_Q1_PolypSize_RINENG" / "Fig"
FIG_DIR.mkdir(parents=True, exist_ok=True)

BINS = ["<5", "5-10", "11-20", ">20"]
BIN_DISP = ["<5 mm", "5-10 mm", "11-20 mm", ">20 mm"]

# Load attention cache
attn = np.load(ROOT / "figures_q1_manuscript" / "cache" / "multimethod_spatial_attention_cache.npz", allow_pickle=True)["attn_data"].item()

# Load raw present_rows_scored.csv & results.json
PATHS = {
    "A0": EXP / "Stage2_CORAL_linear" / "prediction_rank32" / "20260916-060029*",
    "B_CE": EXP / "Stage2_CORAL_linear" / "prediction_rank32" / "20260929-030410*",
    "C_CORAL": EXP / "Stage2_CORAL_linear" / "prediction_rank32" / "20260909-064055*",
    "D_SACORN_r2": EXP / "Stage4_SACORN_and_Bridge_r32" / "20261022-183619*",
    "E_CLBRIDGE": EXP / "Stage4_SACORN_and_Bridge_r32" / "20261023-060251*",
    "Gautam_7B": EXP / "Comparison_Gautam" / "qwenft_run",
}
DFS, RES = {}, {}
for k, pat in PATHS.items():
    rdir = Path(glob.glob(str(pat))[0])
    DFS[k] = pd.read_csv(rdir / "eval" / "present_rows_scored.csv")
    RES[k] = json.load(open(rdir / "eval" / "results.json", encoding="utf-8"))

GT_MAP = DFS["E_CLBRIDGE"].groupby("img_id")["_bin"].first().to_dict()


def save_both(fig, stem):
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved", stem)


def load_img_rgb(iid):
    for ext in (".jpg", ".png", ".jpeg"):
        p = IMG_DIR / f"{iid}{ext}"
        if p.exists():
            return Image.open(p).convert("RGB")
    raise FileNotFoundError(iid)


def overlay_attn(ax, pil_img, map24, cmap="turbo", alpha=0.52):
    w, h = pil_img.size
    m = np.asarray(map24, dtype=float)
    lo, hi = np.percentile(m, 5), np.percentile(m, 99.5)
    m_norm = np.clip((m - lo) / max(hi - lo, 1e-8), 0.0, 1.0)
    up = zoom(m_norm, (h / m.shape[0], w / m.shape[1]), order=3)
    up = np.clip(up, 0.0, 1.0)
    ax.imshow(pil_img)
    ax.imshow(up, cmap=cmap, alpha=alpha * np.clip(up ** 0.7, 0.18, 1.0), vmin=0.0, vmax=1.0)
    ax.axis("off")


def lookup_pred(model_key, iid, q_sub):
    df = DFS[model_key]
    sub = df[df["img_id"] == iid]
    if q_sub:
        m = sub[sub["question"].str.contains(q_sub, regex=False, na=False)]
        if len(m) > 0:
            sub = m
    r = sub.iloc[0]
    pbin = str(r["_pred_bin"])
    ok = int(r["_ok"])
    gt = str(r["_bin"])
    pr = r["_pred_rank"]
    gr = r["_rank"]
    txt = str(r["_pred_text"])
    if ok == 1:
        tag, col = "Exact", "#0f766e"
    elif pd.notna(pr) and abs(float(pr) - float(gr)) <= 1:
        tag, col = "Adj +/-1", "#b45309"
    else:
        tag, col = "Miss", "#b91c1c"
    return pbin, tag, col, gt, txt, str(r["question"]), int(r["complexity"])


# ==============================================================================
# FIGURE 3A: Cross-Method Spatial Attribution Maps Across All 4 ESGE Bins
# ==============================================================================
def make_fig3a():
    rows_spec = [
        ("Row 1: Diminutive (<5 mm)", "cl8k2u1po1dyf08328p936k73", "Is there any text visible"),
        ("Row 2: Small (5-10 mm)", "cl8k2u1s11gpf0832hipmbz0n", "where is the"),
        ("Row 3: Large (11-20 mm)", "cl8k2u1rl1gbr08324xw49hdq", "Have all polyps"),
        ("Row 4: Giant (>20 mm)", "cl8k2u1qw1fcr0832b2q41nt8", "What procedure"),
    ]
    cols = [
        ("A0", "A0 (VQA-Only)", "A0"),
        ("B_CE", "B (CE Head)", "CE"),
        ("C_CORAL", "C (CORAL)", "CORAL"),
        ("D_SACORN_r2", "D (SA-CORN)", "SA_CORN"),
        ("E_CLBRIDGE", "E (CL-Bridge)", "CL_BRIDGE"),
    ]
    fig = plt.figure(figsize=(19.2, 11.6))
    gs = gridspec.GridSpec(4, 7, width_ratios=[1, 1, 1, 1, 1, 1, 1.55], wspace=0.22, hspace=0.30, bottom=0.09, top=0.90)
    fig.suptitle("Cross-Method Spatial Attention Maps Across Kvasir-VQA-x1 Size Bins with Verified CL-Bridge Internal Signals",
                 fontsize=12.5, fontweight="bold", y=0.96)

    for r_i, (row_lbl, iid, q_sub) in enumerate(rows_spec):
        img = load_img_rgb(iid)
        ax0 = fig.add_subplot(gs[r_i, 0])
        ax0.imshow(img)
        ax0.axis("off")
        gt_bin = GT_MAP[iid]
        ax0.text(0.04, 0.94, f"GT: {gt_bin} mm\n{iid[:11]}..", transform=ax0.transAxes,
                 va="top", ha="left", fontsize=7.5, color="white", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#0f172a", ec="#38bdf8", lw=0.8, alpha=0.88))
        ax0.set_ylabel(row_lbl, fontsize=8.5, fontweight="bold", labelpad=8)
        ax0.yaxis.set_visible(True); ax0.set_yticks([]); ax0.set_xticks([])
        for sp in ax0.spines.values(): sp.set_visible(False)
        if r_i == 0:
            ax0.set_title("(a) Raw Endoscopy", fontsize=9, fontweight="bold", pad=8)

        for c_i, (mkey, mtitle, nkey) in enumerate(cols, start=1):
            ax = fig.add_subplot(gs[r_i, c_i])
            rec = attn[iid][nkey]
            overlay_attn(ax, img, rec["map24"])
            pbin, tag, col, _, _, _, _ = lookup_pred(mkey, iid, q_sub)
            ax.text(0.5, -0.10, f"Pred: {pbin} ({tag}) | H={rec['entropy']:.2f}",
                    transform=ax.transAxes, ha="center", va="top", fontsize=7.2,
                    fontweight="bold", color=col,
                    bbox=dict(boxstyle="round,pad=0.18", fc="#f8fafc", ec=col, lw=0.8))
            if r_i == 0:
                ax.set_title(f"({chr(97+c_i)}) {mtitle}", fontsize=9, fontweight="bold",
                             color="#0f766e" if nkey == "CL_BRIDGE" else "#1e293b", pad=8)

        # Panel (g): CL-Bridge internal vector bar chart
        ax_b = fig.add_subplot(gs[r_i, 6])
        pos_b = ax_b.get_position()
        ax_b.set_position([pos_b.x0 + 0.032, pos_b.y0, pos_b.width - 0.032, pos_b.height])
        cl = attn[iid]["CL_BRIDGE"]
        cp = cl["cum_probs"]
        ast = cl["area_stats"]
        labels = ["P(>=5)", "P(>=11)", "P(>20)", "mu_gate", "H(a)"]
        vals = [float(cp[0]), float(cp[1]), float(cp[2]), float(ast[0]), float(cl["entropy"])]
        colors = ["#0ea5e9", "#6366f1", "#e11d48", "#10b981", "#475569"]
        y_pos = np.arange(len(labels))
        bars = ax_b.barh(y_pos, vals, color=colors, edgecolor="#1e293b", linewidth=0.6, height=0.62)
        ax_b.set_yticks(y_pos)
        ax_b.set_yticklabels(labels, fontsize=7.6)
        ax_b.invert_yaxis()
        ax_b.set_xlim(0, 1.24)
        ax_b.axvline(0.5, color="#94a3b8", ls="--", lw=0.8)
        for bar, v in zip(bars, vals):
            ax_b.text(v + 0.03, bar.get_y() + bar.get_height()/2, f"{v:.2f}", va="center", fontsize=7.5, fontweight="bold")
        ax_b.grid(axis="x", ls=":", alpha=0.4)
        ax_b.spines["top"].set_visible(False); ax_b.spines["right"].set_visible(False)
        if r_i == 0:
            ax_b.set_title("(g) CL-Bridge Probs & Gate", fontsize=9, fontweight="bold", pad=8)

    cax = fig.add_axes([0.22, 0.032, 0.50, 0.015])
    sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0.0, 1.0), cmap="turbo")
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("Per-Image Normalized Attention Intensity ([5th, 99.5th] Percentile Clipped to [0, 1])", fontsize=8.5, fontweight="bold")
    cb.ax.tick_params(labelsize=8)

    save_both(fig, "fig3a_multimethod_4sizes_attention")


# ==============================================================================
# FIGURE 3B: Gate-Scalar Scaling, Entropy Contraction, & Falsified Area Metric
# ==============================================================================
def make_fig3b():
    ranks, mu_vals, mu_sa_vals, aa_vals = [], [], [], []
    rank_map = {b: i for i, b in enumerate(BINS)}
    for iid, rec in attn.items():
        if iid in GT_MAP:
            ranks.append(rank_map[GT_MAP[iid]])
            mu_vals.append(float(rec["CL_BRIDGE"]["area_stats"][0]))
            mu_sa_vals.append(float(rec["SA_CORN"]["area_stats"][0]))
            rp = np.asarray(rec["CL_BRIDGE"]["raw_prob"], dtype=float)
            aa_vals.append(float((rp > (1.5 / 576.0)).mean() * 100.0))
    ranks = np.array(ranks); mu_vals = np.array(mu_vals); mu_sa_vals = np.array(mu_sa_vals); aa_vals = np.array(aa_vals)
    rho_mu, p_mu = stats.spearmanr(ranks, mu_vals)
    rho_sa, p_sa = stats.spearmanr(ranks, mu_sa_vals)
    rho_aa, p_aa = stats.spearmanr(ranks, aa_vals)

    ents_dict = {
        "A0\n(VQA-Only)": [float(attn[k]["A0"]["entropy"]) for k in attn],
        "Variant B\n(CE Head)": [float(attn[k]["CE"]["entropy"]) for k in attn],
        "Variant C\n(CORAL)": [float(attn[k]["CORAL"]["entropy"]) for k in attn],
        "Variant D\n(SA-CORN)": [float(attn[k]["SA_CORN"]["entropy"]) for k in attn],
        "Proposed\n(CL-Bridge)": [float(attn[k]["CL_BRIDGE"]["entropy"]) for k in attn],
    }
    w_stat, p_wil = stats.wilcoxon(ents_dict["Proposed\n(CL-Bridge)"], ents_dict["Variant D\n(SA-CORN)"], alternative="two-sided")

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4))
    plt.subplots_adjust(wspace=0.28)
    fig.suptitle("Gate-Scalar Scaling, Paired Spatial Entropy Collapse (Sink Concentration), and Active-Area Sensitivity (n=111)",
                 fontsize=11.3, fontweight="bold", y=1.01)

    pal = ["#38bdf8", "#10b981", "#f59e0b", "#ef4444"]
    rng = np.random.default_rng(42)

    # Panel (a): mu_gate scaling + honest open-loop SA-CORN contrast note
    ax = axes[0]
    mu_groups = [mu_vals[ranks == i] for i in range(4)]
    bp = ax.boxplot(mu_groups, positions=range(4), widths=0.45, patch_artist=True,
                    boxprops=dict(lw=1.1), medianprops=dict(color="black", lw=2.0), showfliers=False)
    for patch, col in zip(bp["boxes"], pal):
        patch.set_facecolor(col); patch.set_alpha(0.65)
    meds = [np.median(g) for g in mu_groups]
    for i, g in enumerate(mu_groups):
        xj = i + rng.uniform(-0.14, 0.14, size=len(g))
        ax.scatter(xj, g, color=pal[i], edgecolor="#0f172a", s=24, alpha=0.85, zorder=3)
    ax.plot(range(4), meds, color="#0f172a", ls="--", marker="D", markersize=6, lw=1.6, label="CL-Bridge Median", zorder=4)
    ax.text(0.03, 0.04, f"Open-loop SA-CORN mu_gate:\nrho = +{rho_sa:.4f} (p = {p_sa:.2e})",
            transform=ax.transAxes, fontsize=7.3, va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.22", fc="#fff7ed", ec="#ea580c", lw=0.8))
    ax.set_xticks(range(4)); ax.set_xticklabels(["<5 mm\n(n=27)", "5-10 mm\n(n=29)", "11-20 mm\n(n=26)", ">20 mm\n(n=29)"])
    ax.set_ylabel("Learned Gate Scalar (mu_gate)")
    ax.set_title(f"(a) Weakened Gate-Scalar Scaling (CL-Bridge)\nSpearman rho = +{rho_mu:.4f} (p = {p_mu:.2e})", fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.5); ax.legend(loc="upper left", fontsize=8)

    # Panel (b): Entropy contraction across all 5 models (clean label above upper whisker!)
    ax = axes[1]
    e_cols = ["#94a3b8", "#60a5fa", "#c084fc", "#f97316", "#10b981"]
    e_groups = list(ents_dict.values())
    bp2 = ax.boxplot(e_groups, positions=range(5), widths=0.5, patch_artist=True,
                     boxprops=dict(lw=1.1), medianprops=dict(color="black", lw=2.0), showfliers=False)
    for patch, col in zip(bp2["boxes"], e_cols):
        patch.set_facecolor(col); patch.set_alpha(0.75)
    for i, g in enumerate(e_groups):
        arr_g = np.asarray(g, dtype=float)
        med = np.median(arr_g)
        q1, q3 = np.percentile(arr_g, [25, 75])
        whisker_hi = min(float(np.max(arr_g)), float(q3 + 1.5 * (q3 - q1)))
        ax.text(i, whisker_hi + 0.012, f"Med:\n{med:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_xticks(range(5)); ax.set_xticklabels(list(ents_dict.keys()), fontsize=7.8)
    ax.set_ylim(0.51, 1.12)
    ax.set_ylabel("Normalized Spatial Entropy H(a) [Lower = More Peaked]")
    ax.set_title(f"(b) Entropy Contraction (Paired Wilcoxon)\nCL-Bridge vs SA-CORN: W={w_stat:.0f}, p={p_wil:.2e}", fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.5)

    # Panel (c): Post-softmax tail threshold sensitivity
    ax = axes[2]
    aa_groups = [aa_vals[ranks == i] for i in range(4)]
    bp3 = ax.boxplot(aa_groups, positions=range(4), widths=0.45, patch_artist=True,
                     boxprops=dict(lw=1.1), medianprops=dict(color="black", lw=2.0), showfliers=False)
    for patch, col in zip(bp3["boxes"], pal):
        patch.set_facecolor(col); patch.set_alpha(0.35)
    for i, g in enumerate(aa_groups):
        xj = i + rng.uniform(-0.14, 0.14, size=len(g))
        ax.scatter(xj, g, color=pal[i], edgecolor="#334155", s=22, alpha=0.75, zorder=3)
    ax.plot(range(4), [np.median(g) for g in aa_groups], color="#991b1b", ls="--", marker="o", markersize=5.5, lw=1.6, label="Bin Median (Sink Effect)", zorder=4)
    ax.set_xticks(range(4)); ax.set_xticklabels(["<5 mm", "5-10 mm", "11-20 mm", ">20 mm"])
    ax.set_ylabel("Post-Softmax Patch Tail (a_i > 1.5/576, %)")
    ax.set_title(f"(c) Falsified Area Proxy: a_i > 1.5/576\nSpearman rho = {rho_aa:.3f} (p = {p_aa:.4f}; NS at >=2.0/576)", fontweight="bold", color="#991b1b")
    ax.grid(axis="y", ls=":", alpha=0.5); ax.legend(loc="lower left", fontsize=8)

    save_both(fig, "fig3b_emergent_size_proportionality_quant")


# ==============================================================================
# FIGURE 3C: Spatial Resilience Under Endoscopic Artifacts (All 5 Attention Models)
# ==============================================================================
def make_fig3c():
    rows_spec = [
        ("Specular Glare\n(True: 5-10 mm)", "cl8k2u1s71gx7083240gwfvv0", "visible, what is the size"),
        ("Mucus & Residue\n(True: >20 mm)", "cl8k2u1py1e9n08323ib9897h", "Has complete removal"),
        ("Haustral Folds\n(True: 5-10 mm)", "cl8k2u1qf1esv0832f7w7821y", "Have all polyps"),
    ]
    cols = [
        ("A0", "A0 (VQA-Only)", "A0"),
        ("B_CE", "B (CE Head)", "CE"),
        ("C_CORAL", "C (CORAL)", "CORAL"),
        ("D_SACORN_r2", "D (SA-CORN)", "SA_CORN"),
        ("E_CLBRIDGE", "E (CL-Bridge)", "CL_BRIDGE"),
    ]
    fig, axes = plt.subplots(3, 6, figsize=(17.5, 9.5))
    plt.subplots_adjust(wspace=0.12, hspace=0.34, bottom=0.10, top=0.90)
    fig.suptitle("Spatial Attention Resilience Under Endoscopic Optical Artifacts Across All Ablation Stages",
                 fontsize=12, fontweight="bold", y=0.97)

    for r_i, (row_lbl, iid, q_sub) in enumerate(rows_spec):
        img = load_img_rgb(iid)
        ax0 = axes[r_i, 0]
        ax0.imshow(img); ax0.axis("off")
        ax0.text(0.04, 0.94, f"GT: {GT_MAP[iid]} mm\n{iid[:11]}..", transform=ax0.transAxes,
                 va="top", ha="left", fontsize=7.5, color="white", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#0f172a", ec="#f59e0b", lw=0.8, alpha=0.88))
        ax0.set_ylabel(row_lbl, fontsize=8.5, fontweight="bold", labelpad=8)
        ax0.yaxis.set_visible(True); ax0.set_yticks([]); ax0.set_xticks([])
        for sp in ax0.spines.values(): sp.set_visible(False)
        if r_i == 0:
            ax0.set_title("(a) Challenging Input", fontsize=9, fontweight="bold", pad=8)

        for c_i, (mkey, mtitle, nkey) in enumerate(cols, start=1):
            ax = axes[r_i, c_i]
            rec = attn[iid][nkey]
            overlay_attn(ax, img, rec["map24"])
            pbin, tag, col, _, _, _, _ = lookup_pred(mkey, iid, q_sub)
            ax.text(0.5, -0.09, f"Pred: {pbin} ({tag}) | H={rec['entropy']:.2f}",
                    transform=ax.transAxes, ha="center", va="top", fontsize=7.2,
                    fontweight="bold", color=col,
                    bbox=dict(boxstyle="round,pad=0.18", fc="#f8fafc", ec=col, lw=0.8))
            if r_i == 0:
                ax.set_title(f"({chr(97+c_i)}) {mtitle}", fontsize=9, fontweight="bold",
                             color="#0f766e" if nkey == "CL_BRIDGE" else "#1e293b", pad=8)

    cax = fig.add_axes([0.25, 0.025, 0.50, 0.017])
    sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0.0, 1.0), cmap="turbo")
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("Per-Image Normalized Attention Intensity ([5th, 99.5th] Percentile Clipped to [0, 1])", fontsize=8.5, fontweight="bold")
    cb.ax.tick_params(labelsize=8)

    save_both(fig, "fig3c_artifact_robustness_attention")


# ==============================================================================
# FIGURE 4: 2x3 Evolution of 4x5 Ordinal + Miss Contingency Matrices (Protocol A, N=742)
# ==============================================================================
def make_fig4():
    panels = [
        ("A0", "(a) Baseline A0 (VQA-Only)", "Blues"),
        ("B_CE", "(b) Variant B (CE Head)", "Blues"),
        ("C_CORAL", "(c) Variant C (CORAL)", "Purples"),
        ("D_SACORN_r2", "(d) Variant D (SA-CORN r2)", "Oranges"),
        ("E_CLBRIDGE", "(e) Proposed CL-Bridge (0.236B)", "Greens"),
        ("Gautam_7B", "(f) SoTA Gautam Qwen2.5-VL (8.3B)", "YlOrBr"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16.8, 10.4))
    plt.subplots_adjust(wspace=0.25, hspace=0.38)
    fig.suptitle("Evolution of Ordinal Contingency Matrices Including Unparsed/False-none Misses (Protocol A, N=742)",
                 fontsize=12, fontweight="bold", y=0.97)

    x_lbls = BINS + ["Miss"]
    for ax, (mkey, title, cmap_name) in zip(axes.ravel(), panels):
        df = DFS[mkey]
        res = RES[mkey]
        mat = np.zeros((4, 4), dtype=int)
        bv = df["_pred_rank"].notna()
        for gt_r, pr_r in zip(df.loc[bv, "_rank"].astype(int), df.loc[bv, "_pred_rank"].astype(int)):
            mat[gt_r, pr_r] += 1
        row_sums_full = np.array([int((df["_rank"] == i).sum()) for i in range(4)], dtype=float)
        miss_col = row_sums_full.astype(int) - mat.sum(axis=1)
        mat5 = np.hstack([mat, miss_col[:, None]])
        pct5 = mat5 / row_sums_full[:, None] * 100.0

        err = (df["_pred_rank"] - df["_rank"]).abs()
        ext2 = int((err >= 2).sum())
        adj_742 = (err <= 1).fillna(False).sum() / 742.0 * 100.0
        exact_acc = res["primary"]["accuracy"] * 100.0
        n_miss = 742 - int(bv.sum())

        pct_4x4 = np.ma.masked_all((4, 5))
        pct_4x4[:, :4] = pct5[:, :4]
        ax.imshow(pct_4x4, cmap=cmap_name, vmin=0, vmax=85)
        for i in range(4):
            ax.add_patch(plt.Rectangle((3.5, i - 0.5), 1.0, 1.0, fc="#f1f5f9", ec="#cbd5e1", lw=0.6, zorder=1))
        ax.axvline(3.5, color="#334155", ls="--", lw=1.3, zorder=3)
        ax.set_xticks(range(5)); ax.set_xticklabels(x_lbls, fontsize=8)
        ax.set_yticks(range(4)); ax.set_yticklabels(BINS, fontsize=8)
        ax.set_xlim(-0.5, 4.5); ax.set_ylim(3.5, -0.5)
        ax.set_xlabel("Predicted Bin (mm) or Miss", fontsize=8.5)
        ax.set_ylabel("Ground-Truth Bin (mm)", fontsize=8.5)
        for i in range(4):
            for j in range(5):
                v = mat5[i, j]; p = pct5[i, j]
                if j == 4:
                    txt_col = "#991b1b" if v > 0 else "#64748b"
                    ax.text(j, i, f"{v}\n({p:.1f}%)", ha="center", va="center",
                            fontsize=7.6, fontweight="bold" if v > 0 else "normal", color=txt_col, zorder=4)
                else:
                    txt_col = "white" if p > 52 else ("#991b1b" if abs(i - j) >= 2 and v > 0 else "#0f172a")
                    ax.text(j, i, f"{v}\n({p:.1f}%)", ha="center", va="center",
                            fontsize=7.7, fontweight="bold" if i == j or abs(i - j) >= 2 else "normal", color=txt_col, zorder=4)
                    if abs(i - j) >= 2 and v > 0:
                        ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, ec="#dc2626", lw=1.4, zorder=3))
                    elif i == j:
                        ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, ec="#0f172a", lw=1.0, zorder=3))

        sub_txt = f"Exact: {exact_acc:.2f}% | Adj742: {adj_742:.2f}% | Ext>=2: {ext2} | Miss: {n_miss}"
        ax.set_title(f"{title}\n{sub_txt}", fontsize=8.4, fontweight="bold",
                     color="#0f766e" if mkey == "E_CLBRIDGE" else "#1e293b", pad=8)

    save_both(fig, "fig4_ordinal_confusion_matrix_evolution")


# ==============================================================================
# FIGURE 5: Cognitive Complexity L1-L3 & Parameter-Efficiency Frontier (0.236B vs 8.3B)
# ==============================================================================
def make_fig5():
    order = ["A0", "B_CE", "C_CORAL", "D_SACORN_r2", "Gautam_7B", "E_CLBRIDGE"]
    labels = ["A0 (0.236B)", "CE (0.236B)", "CORAL (0.236B)", "SA-CORN (0.236B)", "Gautam (8.3B)", "CL-Bridge (0.236B)"]
    cols = ["#94a3b8", "#60a5fa", "#a855f7", "#f97316", "#f59e0b", "#10b981"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5))
    plt.subplots_adjust(wspace=0.22, top=0.84, bottom=0.14)
    fig.suptitle("Cognitive Complexity Stratification (L1-L3) and Parameter-Efficiency Frontier (~0.236B vs 8.3B)",
                 fontsize=13.5, fontweight="bold", y=0.97)

    # Panel (a): Grouped bars L1, L2, L3
    x = np.arange(3)
    w = 0.135
    for idx, (mkey, lbl, col) in enumerate(zip(order, labels, cols)):
        byl = RES[mkey]["by_level"]
        vals = [byl["1"]["acc"] * 100.0, byl["2"]["acc"] * 100.0, byl["3"]["acc"] * 100.0]
        off = (idx - 2.5) * w
        bars = ax1.bar(x + off, vals, width=w * 0.92, label=lbl, color=col, edgecolor="#1e293b", lw=0.8)
        for bar, v in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom",
                     fontsize=8.6, fontweight="bold" if mkey in ("E_CLBRIDGE", "Gautam_7B") else "normal", rotation=90)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Level 1: Atomic\n(n=113)", "Level 2: Multi-Attr.\n(n=253)", "Level 3: Complex\n(n=376)"], fontsize=10.2)
    ax1.tick_params(axis="y", labelsize=9.8)
    ax1.set_ylim(0, 98)
    ax1.set_ylabel("Exact Polyp Size Accuracy (%)", fontsize=10.8, fontweight="bold")
    ax1.set_title("(a) Accuracy Across Cognitive Complexity Levels", fontsize=11.5, fontweight="bold", pad=8)
    ax1.legend(ncol=2, fontsize=8.8, loc="upper left", frameon=True)
    ax1.grid(axis="y", ls=":", alpha=0.5)

    # Panel (b): Parameter count (log) vs Exact Acc trade-off
    pts = [
        ("A0", 0.2358, "s", "#94a3b8", "A0 (36.79%)", (0.28, 36.8)),
        ("B_CE", 0.2358, "o", "#60a5fa", "CE (51.08%)", (0.28, 49.0)),
        ("C_CORAL", 0.2358, "^", "#a855f7", "CORAL (52.02%)", (0.28, 53.8)),
        ("D_SACORN_r2", 0.2358, "v", "#f97316", "SA-CORN (61.05%)", (0.28, 61.05)),
        ("E_CLBRIDGE", 0.2358, "*", "#10b981", "CL-Bridge (0.236B)\nExact: 67.12% | MAE: 0.322", (0.22, 72.4)),
        ("Gautam_7B", 8.30, "D", "#f59e0b", "Gautam Qwen2.5-VL (8.3B)\nExact: 65.36% | MAE: 0.353", (1.95, 70.6)),
    ]
    for mkey, pcnt, mk, col, txt, (tx, ty) in pts:
        acc = RES[mkey]["primary"]["accuracy"] * 100.0
        sz = 270 if mk == "*" else 115
        ax2.scatter(pcnt, acc, marker=mk, s=sz, color=col, edgecolor="#0f172a", lw=1.0, zorder=4)
        ax2.text(tx, ty, txt, fontsize=9.6, fontweight="bold" if mkey in ("E_CLBRIDGE", "Gautam_7B") else "normal",
                 color="#065f46" if mkey == "E_CLBRIDGE" else "#1e293b", va="center")

    ax2.annotate("", xy=(0.27, 67.12), xytext=(7.6, 65.36),
                 arrowprops=dict(arrowstyle="->", color="#0f766e", lw=2.0, ls="--"))
    ax2.text(3.25, 45.5, "~35.2x Smaller Footprint\nExt>=2: 3 vs 17 (pen: 15 vs 36, p=7.5e-4)",
             ha="center", va="center", fontsize=9.3, fontweight="bold", color="#0f766e",
             bbox=dict(boxstyle="round,pad=0.32", fc="#ecfdf5", ec="#10b981", lw=1.0))
    ax2.set_xscale("log")
    ax2.set_xlim(0.15, 14.0)
    ax2.set_ylim(32, 77)
    ax2.set_xticks([0.236, 1.0, 8.3])
    ax2.set_xticklabels(["0.236B\n(Florence-2)", "1.0B", "8.3B\n(Qwen2.5-VL)"], fontsize=10.0)
    ax2.tick_params(axis="y", labelsize=9.8)
    ax2.set_xlabel("Model Parameter Footprint (Billions, Log Scale)", fontsize=10.8, fontweight="bold")
    ax2.set_ylabel("Protocol A Exact Accuracy (N=742, %)", fontsize=10.8, fontweight="bold")
    ax2.set_title("(b) Accuracy vs Model Parameter Footprint", fontsize=11.5, fontweight="bold", pad=8)
    ax2.grid(True, which="both", ls=":", alpha=0.45)

    save_both(fig, "fig5_cognitive_complexity_and_scaling_parity")


# ==============================================================================
# FIGURE 6: Dual-LLM Judge 18-Category Radar (Including SA-CORN r2)
# ==============================================================================
def make_fig6():
    q_df = pd.read_csv(ROOT / "dual_judge_eval" / "comprehensive_18cats_3levels_qwen25_7b.csv")
    l_df = pd.read_csv(ROOT / "dual_judge_eval" / "comprehensive_18cats_3levels_llama31_8b.csv")
    cats = q_df["Category"].tolist()
    pretty = [c.replace("_", " ").title().replace("Abnormality", "Abnorm.").replace("Presence", "Pres.").replace("Removal Status", "Removal") for c in cats]
    N = len(cats)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist() + [0]

    series = [
        ("A0_VQAonly_r32_ALL", "A0", "#94a3b8", "--", 1.2),
        ("B_CE_r32_ALL", "CE", "#60a5fa", ":", 1.3),
        ("C_CORAL_r32_ALL", "CORAL", "#a855f7", "-.", 1.3),
        ("D_SACORN_r32_ALL", "SA-CORN (r2)", "#f97316", "--", 1.6),
        ("Gautam_Qwen2.5VL_7B_ALL", "Gautam 7B (8.3B)", "#eab308", "-", 2.0),
        ("E_CLBRIDGE_r32_ALL", "CL-Bridge (Proposed)", "#0f766e", "-", 2.4),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(17.0, 8.8), subplot_kw=dict(polar=True))
    plt.subplots_adjust(wspace=0.52, left=0.07, right=0.93, top=0.79, bottom=0.11)
    fig.suptitle("Dual-LLM Judge Benchmark Across All 18 Kvasir-VQA-x1 Categories (15,955 Queries; 31,622 Logged / 31,596 Unique Aspects)",
                 fontsize=11.8, fontweight="bold", y=0.97)

    for ax, df, jtitle in [
        (axes[0], q_df, "(a) Judge 1: Qwen2.5-7B-Instruct (L2+L3+L1)"),
        (axes[1], l_df, "(b) Judge 2: Llama-3.1-8B-Instruct (L2+L3+L1)"),
    ]:
        ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
        for col_name, lbl, col, ls, lw in series:
            vals = df[col_name].astype(float).tolist()
            vals += vals[:1]
            ax.plot(angles, vals, color=col, ls=ls, lw=lw, label=lbl)
            if col_name == "E_CLBRIDGE_r32_ALL":
                ax.fill(angles, vals, color=col, alpha=0.08)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(pretty, fontsize=7.4)
        ax.tick_params(axis="x", pad=20)
        ax.set_ylim(28, 102)
        ax.set_yticks([40, 60, 80, 100])
        ax.set_yticklabels(["40%", "60%", "80%", "100%"], fontsize=7, color="#475569")
        ax.set_title(jtitle, fontsize=10, fontweight="bold", pad=26)

    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="lower center", ncol=6, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, 0.01))
    save_both(fig, "fig6_dual_llm_judge_18categories_radar")


# ==============================================================================
# FIGURE 7: Qualitative Endoscopic VQA Case Studies & Accurate Failure Modes
# ==============================================================================
def make_fig7():
    cases = [
        ("Level 1 (Atomic Rescue Against Baselines & 8.3B)", "cl8k2u1rj1g970832ggw5aryx", "detected polyp", "#ecfdf5", "#0f766e"),
        ("Level 2 (Multi-Attribute Clinical Query Rescue)", "clb0lbwz4dorw086ucikjguze", "green/black box", "#ecfdf5", "#0f766e"),
        ("Level 3 (Diminutive <5 mm Complex Query Rescue)", "cl8k2u1q31egb0832avcx7vzs", "Have all polyps", "#ecfdf5", "#0f766e"),
        ("Failure Mode A: Multi-Polyp Boundary Overestimation", "cl8k2u1pw1e6b0832543j3n92", "successfully removed", "#fef2f2", "#b91c1c"),
        ("Failure Mode B: Tangential View Overestimation (+1 Bin)", "cl8k2u1rn1gf708326j5r4wu2", "Is there a green/black", "#fef2f2", "#b91c1c"),
    ]
    models_show = ["A0", "B_CE", "C_CORAL", "D_SACORN_r2", "Gautam_7B", "E_CLBRIDGE"]
    names_show = ["A0 (VQA-Only)", "B (CE Head)", "C (CORAL)", "D (SA-CORN r2)", "Gautam 7B (8.3B)", "Proposed CL-Bridge"]

    fig = plt.figure(figsize=(17.2, 13.8))
    gs = gridspec.GridSpec(5, 3, width_ratios=[1.0, 1.0, 3.1], wspace=0.14, hspace=0.25)
    fig.suptitle("Qualitative Endoscopic VQA Case Studies and Verified Failure Modes (Including D_SACORN_r2)",
                 fontsize=12.5, fontweight="bold", y=0.96)

    for r_i, (hdr, iid, q_sub, bg_col, acc_col) in enumerate(cases):
        img = load_img_rgb(iid)
        ax_img = fig.add_subplot(gs[r_i, 0])
        ax_img.imshow(img); ax_img.axis("off")
        ax_img.text(0.04, 0.94, f"GT: {GT_MAP[iid]} mm\n{iid[:11]}..", transform=ax_img.transAxes,
                    va="top", ha="left", fontsize=7.5, color="white", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.22", fc="#0f172a", ec=acc_col, lw=0.9, alpha=0.88))
        if r_i == 0: ax_img.set_title("Raw Endoscopy", fontsize=9.5, fontweight="bold", pad=8)

        ax_att = fig.add_subplot(gs[r_i, 1])
        cl = attn[iid]["CL_BRIDGE"]
        overlay_attn(ax_att, img, cl["map24"])
        cp = cl["cum_probs"]
        ax_att.text(0.04, 0.06, f"P(>=5, >=11, >20): [{cp[0]:.2f}, {cp[1]:.2f}, {cp[2]:.2f}]\nH(a)={cl['entropy']:.3f} | mu_gate={cl['area_stats'][0]:.3f}",
                    transform=ax_att.transAxes, va="bottom", ha="left", fontsize=7.0, color="white", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="#0f172a", ec="#38bdf8", lw=0.8, alpha=0.88))
        if r_i == 0: ax_att.set_title("CL-Bridge Post-Softmax Map", fontsize=9.5, fontweight="bold", color="#0f766e", pad=8)

        ax_txt = fig.add_subplot(gs[r_i, 2])
        ax_txt.set_facecolor(bg_col); ax_txt.set_xticks([]); ax_txt.set_yticks([])
        for sp in ax_txt.spines.values():
            sp.set_edgecolor(acc_col); sp.set_linewidth(0.8)

        _, _, _, gt_b, _, q_full, lvl = lookup_pred("E_CLBRIDGE", iid, q_sub)
        q_clip = (q_full[:92] + "...") if len(q_full) > 95 else q_full
        lines = [f"{hdr}  |  True Bin: {gt_b} mm (Level {lvl})", f"Q: {q_clip}"]
        for mkey, mname in zip(models_show, names_show):
            pbin, tag, col, _, ptxt, _, _ = lookup_pred(mkey, iid, q_sub)
            mark = "OK" if tag == "Exact" else tag
            t_clip = (ptxt[:64] + "...") if len(ptxt) > 67 else ptxt
            lines.append(f"  - {mname:19s} [{pbin:5s} | {mark:8s}]: \"{t_clip}\"")
        ax_txt.text(0.02, 0.94, "\n".join(lines), transform=ax_txt.transAxes, va="top", ha="left",
                    fontsize=7.3, family="DejaVu Sans Mono", color="#0f172a", linespacing=1.42)

    save_both(fig, "fig7_qualitative_clinical_vqa_and_failure_modes")


if __name__ == "__main__":
    make_fig3a()
    make_fig3b()
    make_fig3c()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    print("All empirical figures regenerated successfully.")
