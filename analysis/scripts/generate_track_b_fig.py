"""Generate Fig 10 (fig8_track_b_mechanistic_audit) at RINENG print scale (7-8 pt typography)."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 7.5,
    "axes.titlesize": 8.2,
    "axes.labelsize": 7.6,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

PKG_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = PKG_ROOT / "01_Main_Manuscript" / "TeX_Source" / "Fig"
REPORT = PKG_ROOT / "03_Supplementary" / "track_b_master_report.json"

tb = json.loads(REPORT.read_text(encoding="utf-8"))

b3_te_map = {r["model"]: r["bart_text_acc"] * 100.0 for r in tb["track_b3_head_calibration"] if r["split"] == "Test_Present"}
test_acc_map = {
    "A0": 36.79245283018868,
    "B_CE": b3_te_map["B_CE"],
    "C_CORAL": b3_te_map["C_CORAL"],
    "D_SACORN_r2": b3_te_map["D_SACORN_r2"],
    "E_CLBRIDGE": b3_te_map["E_CLBRIDGE"],
}

fig, axes = plt.subplots(2, 2, figsize=(7.25, 5.25))
plt.subplots_adjust(wspace=0.25, hspace=0.36, top=0.94, bottom=0.09, left=0.08, right=0.99)

# --- Panel (a): Frame-Disjoint Internal Val vs Official Test ---
ax = axes[0, 0]
b1 = tb["track_b1_internal_val"]
mods = [r["model"] for r in b1]
disp = ["A0", "B\n(CE)", "C\n(CORAL)", "D\n(SA-CORN)", "E\n(Bridge)"]
iv_vals = [r["present_exact_acc"] * 100.0 for r in b1]
iv_lo = [(r["present_exact_acc"] - r["present_ci95_lo"]) * 100.0 for r in b1]
iv_hi = [(r["present_ci95_hi"] - r["present_exact_acc"]) * 100.0 for r in b1]
te_vals = [test_acc_map[m] for m in mods]

x = np.arange(len(mods))
w = 0.34
off = 0.195
bars1 = ax.bar(x - off, te_vals, width=w, color="#94a3b8", edgecolor="#1e293b", lw=0.6, label="Official Test (N=742)")
bars2 = ax.bar(
    x + off, iv_vals, width=w, color="#0f766e", edgecolor="#0f172a", lw=0.6,
    yerr=[iv_lo, iv_hi], capsize=2.5, error_kw=dict(lw=0.9, ecolor="#0f172a"),
    label="Unseen Int. Val (N=772)",
)
for b, v in zip(bars1, te_vals):
    ax.text(b.get_x() + b.get_width() / 2 - 0.025, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=6.1, color="#334155")
for b, v, hi in zip(bars2, iv_vals, iv_hi):
    ax.text(b.get_x() + b.get_width() / 2 + 0.025, v + hi + 1.4, f"{v:.1f}", ha="center", va="bottom",
            fontsize=6.2, fontweight="bold", color="#065f46")

ax.annotate("+5.18 pp vs D\n(McN p=0.0027)", xy=(4 + off + 0.02, 76.0), xytext=(1.75, 86.0),
            fontsize=6.6, fontweight="bold", color="#065f46",
            bbox=dict(boxstyle="round,pad=0.20", fc="#ecfdf5", ec="#10b981", lw=0.8),
            arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.1, connectionstyle="arc3,rad=-0.16"))
ax.set_xticks(x)
ax.set_xticklabels(disp, fontsize=6.8)
ax.set_ylim(0, 115)
ax.set_ylabel("Exact Accuracy (%)", fontweight="bold")
ax.set_title("(a) Unseen Internal Val vs Test", fontweight="bold", pad=5)
ax.legend(loc="upper left", fontsize=6.6, frameon=True, handlelength=1.2)
ax.grid(axis="y", ls=":", alpha=0.5)

# --- Panel (b): Causal Ablations on E_CLBRIDGE ---
ax = axes[0, 1]
b2_map = {r["condition"]: r for r in tb["track_b2_causal_ablation"]}
cond_keys = ["E_CLBRIDGE_Normal", "E_BridgeShuffle", "E_GateZero"]
cond_lbls = ["Normal\nBridge", "Bridge-\nShuffle", "Gate-Zero\n(g_g=g_s=0)"]
x2 = np.arange(3)
w2 = 0.25
pres_v = [b2_map[k]["present_exact_acc"] * 100.0 for k in cond_keys]
gt20_v = [b2_map[k]["acc_>20"] * 100.0 for k in cond_keys]
spec_v = [b2_map[k]["specificity"] * 100.0 for k in cond_keys]

r1 = ax.bar(x2 - w2, pres_v, width=w2, color="#0f766e", edgecolor="#0f172a", lw=0.6, label="Present Acc (742)")
r2 = ax.bar(x2, gt20_v, width=w2, color="#f59e0b", edgecolor="#0f172a", lw=0.6, label=">20 mm Recall")
r3 = ax.bar(x2 + w2, spec_v, width=w2, color="#3b82f6", edgecolor="#0f172a", lw=0.6, label="none Spec (1,183)")
for bars in (r1, r2, r3):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}",
                ha="center", va="bottom", fontsize=6.5, fontweight="bold")

ax.annotate("−13.88 pp\n(p=1.81e−13)", xy=(1.75, 62.5), xytext=(1.75, 83.5),
            ha="center", va="center", fontsize=6.3, fontweight="bold", color="#991b1b",
            bbox=dict(boxstyle="round,pad=0.16", fc="#fef2f2", ec="#ef4444", lw=0.8),
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.0))
ax.set_xticks(x2)
ax.set_xticklabels(cond_lbls, fontsize=6.8)
ax.set_ylim(0, 138)
ax.set_ylabel("Accuracy / Specificity (%)", fontweight="bold")
ax.set_title("(b) Causal Test-Time Gate Ablation", fontweight="bold", pad=5)
ax.legend(loc="upper center", ncol=2, fontsize=6.2, frameon=True, handlelength=1.1, columnspacing=0.8)
ax.grid(axis="y", ls=":", alpha=0.5)

# --- Panel (c): Standalone Head vs BART-Text Readout Agreement ---
ax = axes[1, 0]
b3_te = {r["model"]: r for r in tb["track_b3_head_calibration"] if r["split"] == "Test_Present"}
b3_iv = {r["model"]: r for r in tb["track_b3_head_calibration"] if r["split"] == "InternalVal_Present"}
m_ord = ["B_CE", "C_CORAL", "D_SACORN_r2", "E_CLBRIDGE"]
m_lbl = ["B (CE)", "C (CORAL)", "D (SA-CORN)", "E (Bridge)"]
x3 = np.arange(4)
h_te = [b3_te[m]["head_acc"] * 100.0 for m in m_ord]
b_te = [b3_te[m]["bart_text_acc"] * 100.0 for m in m_ord]
ag_te = [b3_te[m]["head_vs_bart_agree"] * 100.0 for m in m_ord]
ag_iv = [b3_iv[m]["head_vs_bart_agree"] * 100.0 for m in m_ord]

w3 = 0.25
ba1 = ax.bar(x3 - w3, h_te, width=w3, color="#6366f1", edgecolor="#0f172a", lw=0.6, label="Head Alone (Test)")
ba2 = ax.bar(x3, b_te, width=w3, color="#14b8a6", edgecolor="#0f172a", lw=0.6, label="BART Text (Test)")
ba3 = ax.bar(x3 + w3, ag_te, width=w3, color="#1e293b", edgecolor="#0f172a", lw=0.6, label="Head–BART Agree")
for bars in (ba1, ba2, ba3):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}",
                ha="center", va="bottom", fontsize=6.4, fontweight="bold")

ax.text(2.38, 95.5, f"Val Agree: {ag_iv[-1]:.1f}% (κ=0.80)", ha="center", va="center", fontsize=6.5,
        fontweight="bold", color="#065f46", bbox=dict(boxstyle="round,pad=0.18", fc="#ecfdf5", ec="#10b981", lw=0.8))
ax.set_xticks(x3)
ax.set_xticklabels(m_lbl, fontsize=6.9)
ax.set_ylim(0, 110)
ax.set_ylabel("Accuracy / Agreement (%)", fontweight="bold")
ax.set_title("(c) Head–Decoder Readout Closure", fontweight="bold", pad=5)
ax.legend(loc="upper left", fontsize=6.4, frameon=True, handlelength=1.1)
ax.grid(axis="y", ls=":", alpha=0.5)

# --- Panel (d): Unified NVIDIA L4 Latency vs Peak VRAM ---
ax = axes[1, 1]
b4 = tb["track_b4_l4_efficiency"]
pts = [
    ("A0 (b3: 346 ms)", next(r for r in b4 if r["model"] == "A0" and r["num_beams"] == 3), "#64748b", "s", (820, 4.0), 4),
    ("D (b3: 354 ms)", next(r for r in b4 if r["model"] == "D_SACORN_r2" and r["num_beams"] == 3), "#ea580c", "v", (820, 6.3), 5),
    ("Bridge (b1: 312 ms)", next(r for r in b4 if r["model"] == "E_CLBRIDGE" and r["num_beams"] == 1), "#10b981", "o", (960, 8.6), 6),
    ("CL-Bridge (b3: 353 ms, 2.08 GB)", next(r for r in b4 if r["model"] == "E_CLBRIDGE" and r["num_beams"] == 3), "#0f766e", "*", (660, 1.4), 8),
    ("Qwen2.5-VL 8.3B\n(2410 ms, 18.14 GB)", next(r for r in b4 if r["model"] == "Gautam_Qwen2.5VL_7B_ft" and r["max_new_tokens"] == 48), "#f59e0b", "D", (750, 18.2), 7),
]
for lbl, rec, col, mk, (tx, ty), zord in pts:
    lat = rec["mean_ms"]
    vram = rec["peak_vram_mb"] / 1024.0
    ax.scatter(lat, vram, s=145 if mk == "*" else 55, color=col, marker=mk, edgecolor="#0f172a", lw=0.8, zorder=zord)
    ax.annotate(lbl, xy=(lat, vram), xytext=(tx, ty),
                fontsize=6.7, fontweight="bold" if "Bridge" in lbl or "Qwen" in lbl else "normal",
                color="#065f46" if "Bridge" in lbl else "#1e293b", va="center", linespacing=1.12,
                arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.75))

ax.annotate("", xy=(395, 2.7), xytext=(2330, 17.5),
            arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.4, ls="--", connectionstyle="arc3,rad=0.20"))
ax.text(1620, 12.6, "6.82× Faster (b3)\n8.72× Less VRAM",
        ha="center", va="center", fontsize=6.9, fontweight="bold", color="#0f766e",
        bbox=dict(boxstyle="round,pad=0.22", fc="#ecfdf5", ec="#10b981", lw=0.8))
ax.set_xlim(120, 2700)
ax.set_ylim(0, 21.2)
ax.set_xlabel("Mean Latency per Query (ms, L4)", fontweight="bold")
ax.set_ylabel("Peak GPU VRAM (GB)", fontweight="bold")
ax.set_title("(d) Single-GPU NVIDIA L4 Efficiency", fontweight="bold", pad=5)
ax.grid(True, ls=":", alpha=0.45)

out = FIG_DIR / "fig8_track_b_mechanistic_audit"
fig.savefig(f"{out}.png", dpi=450, bbox_inches="tight", pad_inches=0.03)
fig.savefig(f"{out}.pdf", bbox_inches="tight", pad_inches=0.03)
plt.close(fig)
print("Saved", out)
