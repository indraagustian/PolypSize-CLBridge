"""Generate RINENG print-scale empirical figures (Fig 3a, 3b, 3c, 4, 5, 6, 7) with 7-8 pt typography."""
from pathlib import Path
import glob
import json
import os
import textwrap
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
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 7.5,
    "axes.titlesize": 8.2,
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

PKG_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("KVASIR_VQA_X1_ROOT", PKG_ROOT.parent / "KvasirVQAX1"))
ROOT = DATA_ROOT / "PolypSize"
EXP = DATA_ROOT / "experiments"
IMG_DIR = DATA_ROOT / "all_images"
FIG_DIR = PKG_ROOT / "01_Main_Manuscript" / "TeX_Source" / "Fig"
FIG_DIR.mkdir(parents=True, exist_ok=True)

BINS = ["<5", "5-10", "11-20", ">20"]

attn = np.load(ROOT / "figures_q1_manuscript" / "cache" / "multimethod_spatial_attention_cache.npz",
               allow_pickle=True)["attn_data"].item()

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
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=450, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.03)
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
        tag, col = "Adj ±1", "#b45309"
    else:
        tag, col = "Miss", "#b91c1c"
    return pbin, tag, col, gt, txt, str(r["question"]), int(r["complexity"])


# ==============================================================================
# FIGURE 3A (Manuscript Fig. 6): Cross-Method Spatial Attribution Maps (4x7)
# ==============================================================================
def make_fig3a():
    rows_spec = [
        ("Diminutive\n(<5 mm)", "cl8k2u1po1dyf08328p936k73", "Is there any text visible"),
        ("Small\n(5–10 mm)", "cl8k2u1s11gpf0832hipmbz0n", "where is the"),
        ("Intermediate\n(11–20 mm)", "cl8k2u1rl1gbr08324xw49hdq", "Have all polyps"),
        ("Large\n(>20 mm)", "cl8k2u1qw1fcr0832b2q41nt8", "What procedure"),
    ]
    cols = [
        ("A0", "A0", "A0"),
        ("B_CE", "B (CE)", "CE"),
        ("C_CORAL", "CORAL", "CORAL"),
        ("D_SACORN_r2", "SA-CORN", "SA_CORN"),
        ("E_CLBRIDGE", "CL-Bridge", "CL_BRIDGE"),
    ]
    fig = plt.figure(figsize=(7.25, 5.15))
    gs = gridspec.GridSpec(4, 7, width_ratios=[1, 1, 1, 1, 1, 1, 1.48],
                           wspace=0.14, hspace=0.42, bottom=0.11, top=0.94, left=0.07, right=0.99)

    for r_i, (row_lbl, iid, q_sub) in enumerate(rows_spec):
        img = load_img_rgb(iid)
        ax0 = fig.add_subplot(gs[r_i, 0])
        ax0.imshow(img)
        ax0.axis("off")
        gt_bin = GT_MAP[iid]
        ax0.text(0.05, 0.93, f"GT: {gt_bin}", transform=ax0.transAxes,
                 va="top", ha="left", fontsize=6.6, color="white", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.18", fc="#0f172a", ec="#38bdf8", lw=0.7, alpha=0.90))
        ax0.text(-0.14, 0.50, row_lbl, transform=ax0.transAxes, rotation=90,
                 va="center", ha="center", fontsize=6.8, fontweight="bold", color="#0f172a")
        if r_i == 0:
            ax0.set_title("(a) Frame", fontsize=7.4, fontweight="bold", pad=5)

        for c_i, (mkey, mtitle, nkey) in enumerate(cols, start=1):
            ax = fig.add_subplot(gs[r_i, c_i])
            rec = attn[iid][nkey]
            overlay_attn(ax, img, rec["map24"])
            pbin, tag, col, _, _, _, _ = lookup_pred(mkey, iid, q_sub)
            short_tag = "OK" if tag == "Exact" else ("±1" if "Adj" in tag else "Miss")
            ax.text(0.5, -0.06, f"{pbin} ({short_tag})\nH={rec['entropy']:.2f}",
                    transform=ax.transAxes, ha="center", va="top", fontsize=6.5,
                    fontweight="bold", color=col, linespacing=1.12,
                    bbox=dict(boxstyle="round,pad=0.14", fc="#f8fafc", ec=col, lw=0.65))
            if r_i == 0:
                ax.set_title(f"({chr(97+c_i)}) {mtitle}", fontsize=7.4, fontweight="bold",
                             color="#0f766e" if nkey == "CL_BRIDGE" else "#1e293b", pad=5)

        ax_b = fig.add_subplot(gs[r_i, 6])
        pos_b = ax_b.get_position()
        ax_b.set_position([pos_b.x0 + 0.038, pos_b.y0, pos_b.width - 0.038, pos_b.height])
        cl = attn[iid]["CL_BRIDGE"]
        cp = cl["cum_probs"]
        ast = cl["area_stats"]
        labels = ["P≥5", "P≥11", "P>20", "μ_g", "H(a)"]
        vals = [float(cp[0]), float(cp[1]), float(cp[2]), float(ast[0]), float(cl["entropy"])]
        colors = ["#0ea5e9", "#6366f1", "#e11d48", "#10b981", "#475569"]
        y_pos = np.arange(len(labels))
        bars = ax_b.barh(y_pos, vals, color=colors, edgecolor="#1e293b", linewidth=0.5, height=0.64)
        ax_b.set_yticks(y_pos)
        ax_b.set_yticklabels(labels, fontsize=6.6)
        ax_b.invert_yaxis()
        ax_b.set_xlim(0, 1.38)
        ax_b.set_xticks([0.0, 0.5, 1.0])
        ax_b.tick_params(axis="x", labelsize=6.5, pad=1)
        ax_b.axvline(0.5, color="#94a3b8", ls="--", lw=0.7)
        for bar, v in zip(bars, vals):
            ax_b.text(v + 0.04, bar.get_y() + bar.get_height() / 2, f"{v:.2f}",
                      va="center", fontsize=6.5, fontweight="bold")
        ax_b.grid(axis="x", ls=":", alpha=0.4)
        ax_b.spines["top"].set_visible(False)
        ax_b.spines["right"].set_visible(False)
        if r_i == 0:
            ax_b.set_title("(g) Bridge State", fontsize=7.4, fontweight="bold", pad=5)

    cax = fig.add_axes([0.18, 0.038, 0.56, 0.016])
    sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0.0, 1.0), cmap="turbo")
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("Per-Image Attention Intensity ([5th, 99.5th] Percentile Scaled to [0, 1])",
                 fontsize=7.2, fontweight="bold", labelpad=2)
    cb.ax.tick_params(labelsize=6.8, pad=1)

    save_both(fig, "fig3a_multimethod_4sizes_attention")


# ==============================================================================
# FIGURE 3B (Manuscript Fig. 7): Gate Scaling, Entropy Collapse, & Tail Sweep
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
    ranks = np.array(ranks)
    mu_vals = np.array(mu_vals)
    mu_sa_vals = np.array(mu_sa_vals)
    aa_vals = np.array(aa_vals)
    rho_mu, p_mu = stats.spearmanr(ranks, mu_vals)
    rho_sa, p_sa = stats.spearmanr(ranks, mu_sa_vals)
    rho_aa, p_aa = stats.spearmanr(ranks, aa_vals)

    ents_dict = {
        "A0": [float(attn[k]["A0"]["entropy"]) for k in attn],
        "CE": [float(attn[k]["CE"]["entropy"]) for k in attn],
        "CORAL": [float(attn[k]["CORAL"]["entropy"]) for k in attn],
        "SA-\nCORN": [float(attn[k]["SA_CORN"]["entropy"]) for k in attn],
        "CL-\nBridge": [float(attn[k]["CL_BRIDGE"]["entropy"]) for k in attn],
    }
    w_stat, p_wil = stats.wilcoxon(ents_dict["CL-\nBridge"], ents_dict["SA-\nCORN"], alternative="two-sided")

    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.75))
    plt.subplots_adjust(wspace=0.33, top=0.84, bottom=0.18, left=0.07, right=0.99)

    pal = ["#38bdf8", "#10b981", "#f59e0b", "#ef4444"]
    rng = np.random.default_rng(42)

    # Panel (a)
    ax = axes[0]
    mu_groups = [mu_vals[ranks == i] for i in range(4)]
    bp = ax.boxplot(mu_groups, positions=range(4), widths=0.46, patch_artist=True,
                    boxprops=dict(lw=0.9), medianprops=dict(color="black", lw=1.6), showfliers=False)
    for patch, col in zip(bp["boxes"], pal):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    meds = [np.median(g) for g in mu_groups]
    for i, g in enumerate(mu_groups):
        xj = i + rng.uniform(-0.14, 0.14, size=len(g))
        ax.scatter(xj, g, color=pal[i], edgecolor="#0f172a", s=12, lw=0.4, alpha=0.85, zorder=3)
    ax.plot(range(4), meds, color="#0f172a", ls="--", marker="D", markersize=4, lw=1.2, label="Bridge Med.", zorder=4)
    ax.text(0.03, 0.04, f"SA-CORN: ρ=+{rho_sa:.3f}\n(p={p_sa:.1e})",
            transform=ax.transAxes, fontsize=6.5, va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.18", fc="#fff7ed", ec="#ea580c", lw=0.7))
    ax.set_xticks(range(4))
    ax.set_xticklabels(["<5\n(27)", "5–10\n(29)", "11–20\n(26)", ">20\n(29)"], fontsize=6.8)
    ax.tick_params(axis="y", labelsize=6.8)
    ax.set_ylim(0.252, 0.515)
    ax.set_ylabel("Gate Mean $\\mu_{\\mathrm{gate}}$", fontsize=7.4, fontweight="bold")
    ax.set_title(f"(a) Gate Scaling\nρ=+{rho_mu:.3f} (p={p_mu:.1e})", fontsize=7.6, fontweight="bold", pad=5)
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.legend(loc="upper left", fontsize=6.6, handlelength=1.4)

    # Panel (b)
    ax = axes[1]
    e_cols = ["#94a3b8", "#60a5fa", "#c084fc", "#f97316", "#10b981"]
    e_groups = list(ents_dict.values())
    bp2 = ax.boxplot(e_groups, positions=range(5), widths=0.50, patch_artist=True,
                     boxprops=dict(lw=0.9), medianprops=dict(color="black", lw=1.6), showfliers=False)
    for patch, col in zip(bp2["boxes"], e_cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    for i, g in enumerate(e_groups):
        arr_g = np.asarray(g, dtype=float)
        med = np.median(arr_g)
        q1, q3 = np.percentile(arr_g, [25, 75])
        whisker_hi = min(float(np.max(arr_g)), float(q3 + 1.5 * (q3 - q1)))
        y_txt = whisker_hi + (0.025 if i not in (1, 2) else (0.045 if i == 1 else 0.010))
        ax.text(i, whisker_hi + 0.015, f"{med:.3f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.set_xticks(range(5))
    ax.set_xticklabels(list(ents_dict.keys()), fontsize=6.7)
    ax.tick_params(axis="y", labelsize=6.8)
    ax.set_ylim(0.51, 1.11)
    ax.set_ylabel("Normalized Entropy $H(\\mathbf{a})$", fontsize=7.4, fontweight="bold")
    ax.set_title(f"(b) Entropy Collapse\nW={w_stat:.0f}, p={p_wil:.1e}", fontsize=7.6, fontweight="bold", pad=5)
    ax.grid(axis="y", ls=":", alpha=0.5)

    # Panel (c)
    ax = axes[2]
    aa_groups = [aa_vals[ranks == i] for i in range(4)]
    bp3 = ax.boxplot(aa_groups, positions=range(4), widths=0.46, patch_artist=True,
                     boxprops=dict(lw=0.9), medianprops=dict(color="black", lw=1.6), showfliers=False)
    for patch, col in zip(bp3["boxes"], pal):
        patch.set_facecolor(col)
        patch.set_alpha(0.35)
    for i, g in enumerate(aa_groups):
        xj = i + rng.uniform(-0.14, 0.14, size=len(g))
        ax.scatter(xj, g, color=pal[i], edgecolor="#334155", s=12, lw=0.4, alpha=0.75, zorder=3)
    ax.plot(range(4), [np.median(g) for g in aa_groups], color="#991b1b", ls="--",
            marker="o", markersize=4, lw=1.2, label="Sink Median", zorder=4)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["<5", "5–10", "11–20", ">20"], fontsize=6.8)
    ax.tick_params(axis="y", labelsize=6.8)
    ax.set_ylabel("Tail $a_i > 1.5/576$ (%)", fontsize=7.4, fontweight="bold")
    ax.set_title(f"(c) Tail Inversion\nρ={rho_aa:.3f} (p={p_aa:.3f})",
                 fontsize=7.6, fontweight="bold", color="#991b1b", pad=5)
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.legend(loc="lower left", fontsize=6.6, handlelength=1.4)

    save_both(fig, "fig3b_emergent_size_proportionality_quant")


# ==============================================================================
# FIGURE 3C (Manuscript Fig. 8): Spatial Resilience Under Optical Artifacts (3x6)
# ==============================================================================
def make_fig3c():
    rows_spec = [
        ("Specular Glare\n(GT: 5–10 mm)", "cl8k2u1s71gx7083240gwfvv0", "visible, what is the size"),
        ("Mucus/Residue\n(GT: >20 mm)", "cl8k2u1py1e9n08323ib9897h", "Has complete removal"),
        ("Haustral Folds\n(GT: 5–10 mm)", "cl8k2u1qf1esv0832f7w7821y", "Have all polyps"),
    ]
    cols = [
        ("A0", "A0", "A0"),
        ("B_CE", "B (CE)", "CE"),
        ("C_CORAL", "C (CORAL)", "CORAL"),
        ("D_SACORN_r2", "D (SA-CORN)", "SA_CORN"),
        ("E_CLBRIDGE", "E (CL-Bridge)", "CL_BRIDGE"),
    ]
    fig, axes = plt.subplots(3, 6, figsize=(7.20, 4.15))
    plt.subplots_adjust(wspace=0.12, hspace=0.40, bottom=0.13, top=0.93, left=0.09, right=0.99)

    for r_i, (row_lbl, iid, q_sub) in enumerate(rows_spec):
        img = load_img_rgb(iid)
        ax0 = axes[r_i, 0]
        ax0.imshow(img)
        ax0.axis("off")
        ax0.text(0.05, 0.93, f"GT: {GT_MAP[iid]}", transform=ax0.transAxes,
                 va="top", ha="left", fontsize=6.7, color="white", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.18", fc="#0f172a", ec="#f59e0b", lw=0.7, alpha=0.90))
        ax0.text(-0.14, 0.50, row_lbl, transform=ax0.transAxes, rotation=90,
                 va="center", ha="center", fontsize=6.8, fontweight="bold", color="#0f172a")
        if r_i == 0:
            ax0.set_title("(a) Input", fontsize=7.5, fontweight="bold", pad=5)

        for c_i, (mkey, mtitle, nkey) in enumerate(cols, start=1):
            ax = axes[r_i, c_i]
            rec = attn[iid][nkey]
            overlay_attn(ax, img, rec["map24"])
            pbin, tag, col, _, _, _, _ = lookup_pred(mkey, iid, q_sub)
            short_tag = "OK" if tag == "Exact" else ("±1" if "Adj" in tag else "Miss")
            p_disp = "unp." if pbin == "unparsed" else pbin
            ax.text(0.5, -0.06, f"{p_disp} ({short_tag})\nH={rec['entropy']:.2f}",
                    transform=ax.transAxes, ha="center", va="top", fontsize=6.6,
                    fontweight="bold", color=col, linespacing=1.12,
                    bbox=dict(boxstyle="round,pad=0.15", fc="#f8fafc", ec=col, lw=0.65))
            if r_i == 0:
                ax.set_title(f"({chr(97+c_i)}) {mtitle}", fontsize=7.5, fontweight="bold",
                             color="#0f766e" if nkey == "CL_BRIDGE" else "#1e293b", pad=5)

    cax = fig.add_axes([0.20, 0.042, 0.58, 0.020])
    sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0.0, 1.0), cmap="turbo")
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("Per-Image Attention Intensity ([5th, 99.5th] Percentile Scaled to [0, 1])",
                 fontsize=7.2, fontweight="bold", labelpad=2)
    cb.ax.tick_params(labelsize=6.8, pad=1)

    save_both(fig, "fig3c_artifact_robustness_attention")


# ==============================================================================
# FIGURE 4 (Manuscript Fig. 3): 2x3 Ordinal + Miss Contingency Matrices
# ==============================================================================
def make_fig4():
    panels = [
        ("A0", "(a) Baseline A0 (VQA-Only)", "Blues"),
        ("B_CE", "(b) Variant B (CE Head)", "Blues"),
        ("C_CORAL", "(c) Variant C (CORAL)", "Purples"),
        ("D_SACORN_r2", "(d) Variant D (SA-CORN r2)", "Oranges"),
        ("E_CLBRIDGE", "(e) Proposed CL-Bridge (0.236B)", "Greens"),
        ("Gautam_7B", "(f) Gautam Qwen2.5-VL (8.3B)", "YlOrBr"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(7.25, 4.75))
    plt.subplots_adjust(wspace=0.14, hspace=0.32, left=0.08, right=0.99, top=0.92, bottom=0.09)

    x_lbls = ["<5", "5–10", "11–20", ">20", "Miss"]
    y_lbls = ["<5", "5–10", "11–20", ">20"]
    for idx, (ax, (mkey, title, cmap_name)) in enumerate(zip(axes.ravel(), panels)):
        r_idx, c_idx = divmod(idx, 3)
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
        exact_acc = res["primary"]["accuracy"] * 100.0
        n_miss = 742 - int(bv.sum())

        pct_4x4 = np.ma.masked_all((4, 5))
        pct_4x4[:, :4] = pct5[:, :4]
        ax.imshow(pct_4x4, cmap=cmap_name, vmin=0, vmax=85, aspect="auto")
        for i in range(4):
            ax.add_patch(plt.Rectangle((3.5, i - 0.5), 1.0, 1.0, fc="#f1f5f9", ec="#cbd5e1", lw=0.5, zorder=1))
        ax.axvline(3.5, color="#334155", ls="--", lw=1.0, zorder=3)
        ax.set_xticks(range(5))
        ax.set_xticklabels(x_lbls if r_idx == 1 else [], fontsize=6.8)
        ax.set_yticks(range(4))
        ax.set_yticklabels(y_lbls if c_idx == 0 else [], fontsize=6.8)
        ax.tick_params(length=2, pad=2)
        ax.set_xlim(-0.5, 4.5)
        ax.set_ylim(3.5, -0.5)
        if r_idx == 1:
            ax.set_xlabel("Predicted Bin (mm) or Miss", fontsize=7.2, fontweight="bold", labelpad=3)
        if c_idx == 0:
            ax.set_ylabel("Ground-Truth Bin (mm)", fontsize=7.2, fontweight="bold", labelpad=3)

        for i in range(4):
            for j in range(5):
                v = mat5[i, j]
                p = pct5[i, j]
                if j == 4:
                    txt_col = "#991b1b" if v > 0 else "#64748b"
                    ax.text(j, i, f"{v}\n({p:.0f}%)" if p >= 10 else f"{v}\n({p:.1f}%)",
                            ha="center", va="center", fontsize=6.4,
                            fontweight="bold" if v > 0 else "normal", color=txt_col, linespacing=1.08, zorder=4)
                else:
                    txt_col = "white" if p > 52 else ("#991b1b" if abs(i - j) >= 2 and v > 0 else "#0f172a")
                    ax.text(j, i, f"{v}\n({p:.0f}%)" if p >= 10 else f"{v}\n({p:.1f}%)",
                            ha="center", va="center", fontsize=6.5,
                            fontweight="bold" if i == j or abs(i - j) >= 2 else "normal",
                            color=txt_col, linespacing=1.08, zorder=4)
                    if abs(i - j) >= 2 and v > 0:
                        ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96,
                                                   fill=False, ec="#dc2626", lw=1.1, zorder=3))
                    elif i == j:
                        ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96,
                                                   fill=False, ec="#0f172a", lw=0.8, zorder=3))

        sub_txt = f"Acc: {exact_acc:.2f}% | Ext≥2: {ext2} (pen {ext2 + n_miss})"
        ax.set_title(f"{title}\n{sub_txt}", fontsize=7.1, fontweight="bold",
                     color="#0f766e" if mkey == "E_CLBRIDGE" else "#1e293b", pad=4)

    save_both(fig, "fig4_ordinal_confusion_matrix_evolution")


# ==============================================================================
# FIGURE 5 (Manuscript Fig. 4): Cognitive Complexity L1-L3 & Parameter Frontier
# ==============================================================================
def make_fig5():
    order = ["A0", "B_CE", "C_CORAL", "D_SACORN_r2", "Gautam_7B", "E_CLBRIDGE"]
    labels = ["A0 (0.236B)", "CE (0.236B)", "CORAL (0.236B)", "SA-CORN", "Gautam (8.3B)", "CL-Bridge"]
    cols = ["#94a3b8", "#60a5fa", "#a855f7", "#f97316", "#f59e0b", "#10b981"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.20, 3.15))
    plt.subplots_adjust(wspace=0.25, top=0.90, bottom=0.17, left=0.07, right=0.99)

    # Panel (a)
    x = np.arange(3)
    w = 0.135
    for idx, (mkey, lbl, col) in enumerate(zip(order, labels, cols)):
        byl = RES[mkey]["by_level"]
        vals = [byl["1"]["acc"] * 100.0, byl["2"]["acc"] * 100.0, byl["3"]["acc"] * 100.0]
        off = (idx - 2.5) * w
        bars = ax1.bar(x + off, vals, width=w * 0.92, label=lbl, color=col, edgecolor="#1e293b", lw=0.6)
        for bar, v in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom",
                     fontsize=6.4, fontweight="bold" if mkey in ("E_CLBRIDGE", "Gautam_7B") else "normal", rotation=90)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Level 1\n(n=113)", "Level 2\n(n=253)", "Level 3\n(n=376)"], fontsize=7.3)
    ax1.tick_params(axis="y", labelsize=7.2)
    ax1.set_ylim(0, 115)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Exact Polyp Size Accuracy (%)", fontsize=7.8, fontweight="bold")
    ax1.set_title("(a) Complexity Stratification", fontsize=8.2, fontweight="bold", pad=6)
    ax1.legend(ncol=2, fontsize=6.6, loc="upper left", frameon=True, handlelength=1.2, columnspacing=0.8)
    ax1.grid(axis="y", ls=":", alpha=0.5)

    # Panel (b)
    pts = [
        ("A0", 0.2358, "s", "#94a3b8", "A0 (36.8%)", (0.29, 36.8), "left"),
        ("B_CE", 0.2358, "o", "#60a5fa", "CE (51.1%)", (0.29, 48.6), "left"),
        ("C_CORAL", 0.2358, "^", "#a855f7", "CORAL (52.0%)", (0.29, 54.0), "left"),
        ("D_SACORN_r2", 0.2358, "v", "#f97316", "SA-CORN (61.1%)", (0.29, 60.8), "left"),
        ("E_CLBRIDGE", 0.2358, "*", "#10b981", "CL-Bridge (67.12%)\nMAE: 0.353 / 0.322", (0.18, 73.2), "left"),
        ("Gautam_7B", 8.30, "D", "#f59e0b", "Qwen2.5-VL 8.3B (65.36%)\nMAE: 0.399 / 0.353", (12.8, 57.5), "right"),
    ]
    for mkey, pcnt, mk, col, txt, (tx, ty), halign in pts:
        acc = RES[mkey]["primary"]["accuracy"] * 100.0
        sz = 140 if mk == "*" else 55
        ax2.scatter(pcnt, acc, marker=mk, s=sz, color=col, edgecolor="#0f172a", lw=0.8, zorder=4)
        ax2.text(tx, ty, txt, fontsize=6.8, fontweight="bold" if mkey in ("E_CLBRIDGE", "Gautam_7B") else "normal",
                 color="#065f46" if mkey == "E_CLBRIDGE" else "#1e293b", va="center", ha=halign, linespacing=1.15)

    ax2.annotate("", xy=(0.28, 67.12), xytext=(7.5, 65.36),
                 arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.5, ls="--"))
    ax2.text(3.1, 43.2, "35.2× Smaller Model\nExt≥2: 3 vs 17 (pen 15 vs 36)",
             ha="center", va="center", fontsize=6.8, fontweight="bold", color="#0f766e",
             bbox=dict(boxstyle="round,pad=0.24", fc="#ecfdf5", ec="#10b981", lw=0.8))
    ax2.set_xscale("log")
    ax2.set_xlim(0.15, 15.0)
    ax2.set_ylim(32, 78.5)
    ax2.set_xticks([0.236, 1.0, 8.3])
    ax2.set_xticklabels(["0.236B\n(Florence-2)", "1.0B", "8.3B\n(Qwen2.5-VL)"], fontsize=7.2)
    ax2.tick_params(axis="y", labelsize=7.2)
    ax2.set_xlabel("Parameters (Billions, Log Scale)", fontsize=7.8, fontweight="bold")
    ax2.set_ylabel("Protocol A Exact Acc (%)", fontsize=7.8, fontweight="bold")
    ax2.set_title("(b) Parameter-Efficiency Frontier", fontsize=8.2, fontweight="bold", pad=6)
    ax2.grid(True, which="both", ls=":", alpha=0.45)

    save_both(fig, "fig5_cognitive_complexity_and_scaling_parity")


# ==============================================================================
# FIGURE 6 (Manuscript Fig. 5): 18-Category Dual-LLM Radar (7-8 pt Typography!)
# ==============================================================================
def make_fig6():
    q_df = pd.read_csv(ROOT / "dual_judge_eval" / "comprehensive_18cats_3levels_qwen25_7b.csv")
    l_df = pd.read_csv(ROOT / "dual_judge_eval" / "comprehensive_18cats_3levels_llama31_8b.csv")
    cats = q_df["Category"].tolist()

    short_map = {
        "abnormality_color": "Abnorm.\nColor",
        "abnormality_location": "Abnorm.\nLocation",
        "abnormality_presence": "Abnorm.\nPres.",
        "box_artifact_presence": "Artifact\nPres.",
        "finding_count": "Finding\nCount",
        "finding_presence": "Finding\nPres.",
        "instrument_count": "Instrum.\nCount",
        "instrument_location": "Instrum.\nLocation",
        "instrument_presence": "Instrum.\nPres.",
        "landmark_color": "Landmark\nColor",
        "landmark_location": "Landmark\nLocation",
        "landmark_presence": "Landmark\nPres.",
        "polyp_count": "Polyp\nCount",
        "polyp_removal_status": "Polyp\nRemoval",
        "polyp_size": "Polyp\nSize",
        "polyp_type": "Polyp\nType",
        "procedure_type": "Procedure\nType",
        "text_presence": "Text\nPres.",
    }
    pretty = [short_map.get(c, c.replace("_", "\n").title()) for c in cats]
    N = len(cats)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist() + [0]

    series = [
        ("A0_VQAonly_r32_ALL", "A0", "#94a3b8", "--", 1.0),
        ("B_CE_r32_ALL", "B (CE)", "#60a5fa", ":", 1.1),
        ("C_CORAL_r32_ALL", "C (CORAL)", "#a855f7", "-.", 1.1),
        ("D_SACORN_r32_ALL", "D (SA-CORN)", "#f97316", "--", 1.3),
        ("Gautam_Qwen2.5VL_7B_ALL", "Qwen2.5-VL (8.3B)", "#eab308", "-", 1.6),
        ("E_CLBRIDGE_r32_ALL", "CL-Bridge (Ours)", "#0f766e", "-", 2.0),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.85), subplot_kw=dict(polar=True))
    plt.subplots_adjust(wspace=0.46, left=0.06, right=0.94, top=0.86, bottom=0.14)

    for ax, df, jtitle in [
        (axes[0], q_df, "(a) Qwen2.5-7B-Instruct Judge"),
        (axes[1], l_df, "(b) Llama-3.1-8B-Instruct Judge"),
    ]:
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_rlabel_position(10)
        for col_name, lbl, col, ls, lw in series:
            vals = df[col_name].astype(float).tolist()
            vals += vals[:1]
            ax.plot(angles, vals, color=col, ls=ls, lw=lw, label=lbl)
            if col_name == "E_CLBRIDGE_r32_ALL":
                ax.fill(angles, vals, color=col, alpha=0.10)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([])
        ax.set_ylim(28, 103)
        ax.set_yticks([40, 60, 80, 100])
        ax.set_yticklabels(["40%", "60%", "80%", "100%"], fontsize=6.5, fontweight="bold", color="#334155")

        # Place directional radial labels cleanly outside the outer ring at 6.8 pt
        for ang, lbl_txt in zip(angles[:-1], pretty):
            deg = (np.degrees(ang)) % 360.0
            if deg < 12 or deg > 348:
                ha, va, r_pos = "center", "bottom", 108
            elif 168 < deg < 192:
                ha, va, r_pos = "center", "top", 109
            elif deg <= 168:
                ha = "left"
                va = "bottom" if deg < 70 else ("top" if deg > 110 else "center")
                r_pos = 107
            else:
                ha = "right"
                va = "top" if deg < 250 else ("bottom" if deg > 290 else "center")
                r_pos = 107
            is_ps = "Polyp\nSize" in lbl_txt
            ax.text(ang, r_pos, lbl_txt, fontsize=6.8 if not is_ps else 7.2,
                    fontweight="bold" if is_ps else "normal",
                    color="#0f766e" if is_ps else "#0f172a",
                    ha=ha, va=va, linespacing=1.05)

        ax.set_title(jtitle, fontsize=8.2, fontweight="bold", pad=22)

    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="lower center", ncol=6, fontsize=6.9, frameon=True,
               handlelength=1.5, columnspacing=0.9, bbox_to_anchor=(0.5, 0.005))
    save_both(fig, "fig6_dual_llm_judge_18categories_radar")


# ==============================================================================
# FIGURE 7 (Manuscript Fig. 9): Qualitative Endoscopic VQA Case Studies
# ==============================================================================
def make_fig7():
    cases = [
        ("Row 1: L1 Atomic Rescue", "cl8k2u1rj1g970832ggw5aryx", "detected polyp", "#ecfdf5", "#0f766e"),
        ("Row 2: L2 Multi-Attr. Rescue", "clb0lbwz4dorw086ucikjguze", "green/black box", "#ecfdf5", "#0f766e"),
        ("Row 3: L3 Diminutive Rescue", "cl8k2u1q31egb0832avcx7vzs", "Have all polyps", "#ecfdf5", "#0f766e"),
        ("Row 4: Multi-Polyp Ambiguity", "cl8k2u1pw1e6b0832543j3n92", "successfully removed", "#fef2f2", "#b91c1c"),
        ("Row 5: Tangential Drift (+1 Bin)", "cl8k2u1rn1gf708326j5r4wu2", "Is there a green/black", "#fef2f2", "#b91c1c"),
    ]
    models_show = ["A0", "B_CE", "C_CORAL", "D_SACORN_r2", "Gautam_7B", "E_CLBRIDGE"]
    names_show = ["A0", "B (CE)", "C (CORAL)", "D (SA-CORN)", "Qwen 8.3B", "CL-Bridge"]

    fig = plt.figure(figsize=(7.25, 6.85))
    gs = gridspec.GridSpec(5, 3, width_ratios=[0.95, 0.95, 3.25],
                           wspace=0.10, hspace=0.18, left=0.01, right=0.99, top=0.95, bottom=0.01)

    for r_i, (hdr, iid, q_sub, bg_col, acc_col) in enumerate(cases):
        img = load_img_rgb(iid)
        ax_img = fig.add_subplot(gs[r_i, 0])
        ax_img.imshow(img)
        ax_img.axis("off")
        ax_img.text(0.05, 0.94, f"GT: {GT_MAP[iid]} mm", transform=ax_img.transAxes,
                    va="top", ha="left", fontsize=6.7, color="white", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.18", fc="#0f172a", ec=acc_col, lw=0.8, alpha=0.90))
        if r_i == 0:
            ax_img.set_title("Endoscopy Frame", fontsize=7.8, fontweight="bold", pad=5)

        ax_att = fig.add_subplot(gs[r_i, 1])
        cl = attn[iid]["CL_BRIDGE"]
        overlay_attn(ax_att, img, cl["map24"])
        cp = cl["cum_probs"]
        ax_att.text(0.04, 0.05, f"P:[{cp[0]:.2f},{cp[1]:.2f},{cp[2]:.2f}]\nH={cl['entropy']:.2f} | μ={cl['area_stats'][0]:.2f}",
                    transform=ax_att.transAxes, va="bottom", ha="left", fontsize=6.3, color="white", fontweight="bold",
                    linespacing=1.10, bbox=dict(boxstyle="round,pad=0.16", fc="#0f172a", ec="#38bdf8", lw=0.7, alpha=0.90))
        if r_i == 0:
            ax_att.set_title("CL-Bridge Map", fontsize=7.8, fontweight="bold", color="#0f766e", pad=5)

        ax_txt = fig.add_subplot(gs[r_i, 2])
        ax_txt.set_facecolor(bg_col)
        ax_txt.set_xticks([])
        ax_txt.set_yticks([])
        for sp in ax_txt.spines.values():
            sp.set_edgecolor(acc_col)
            sp.set_linewidth(0.9)
        if r_i == 0:
            ax_txt.set_title("Prompt & Parsed Model Responses", fontsize=7.8, fontweight="bold", pad=5)

        _, _, _, gt_b, _, q_full, lvl = lookup_pred("E_CLBRIDGE", iid, q_sub)
        q_clip = (q_full[:64] + "...") if len(q_full) > 67 else q_full

        ax_txt.text(0.02, 0.93, f"{hdr}  (GT: {gt_b} mm, L{lvl})", transform=ax_txt.transAxes,
                    va="top", ha="left", fontsize=7.2, fontweight="bold", color=acc_col)
        ax_txt.text(0.02, 0.78, f"Q: {q_clip}", transform=ax_txt.transAxes,
                    va="top", ha="left", fontsize=6.7, style="italic", color="#1e293b")

        y_cursor = 0.63
        for mkey, mname in zip(models_show, names_show):
            pbin, tag, col, _, ptxt, _, _ = lookup_pred(mkey, iid, q_sub)
            mark = "OK" if tag == "Exact" else ("±1" if "Adj" in tag else "Miss")
            t_clip = (ptxt[:39] + "...") if len(ptxt) > 42 else ptxt
            is_ours = (mkey == "E_CLBRIDGE")
            ax_txt.text(0.02, y_cursor, f"{mname}:", transform=ax_txt.transAxes,
                        va="top", ha="left", fontsize=6.6, fontweight="bold",
                        color="#0f766e" if is_ours else "#334155")
            ax_txt.text(0.21, y_cursor, f"[{pbin} | {mark}]", transform=ax_txt.transAxes,
                        va="top", ha="left", fontsize=6.6, fontweight="bold", color=col)
            ax_txt.text(0.415, y_cursor, f"\"{t_clip}\"", transform=ax_txt.transAxes,
                        va="top", ha="left", fontsize=6.5,
                        fontweight="bold" if is_ours else "normal", color="#0f172a")
            y_cursor -= 0.102

    save_both(fig, "fig7_qualitative_clinical_vqa_and_failure_modes")


if __name__ == "__main__":
    make_fig3a()
    make_fig3b()
    make_fig3c()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    print("All empirical figures regenerated at RINENG print scale.")
