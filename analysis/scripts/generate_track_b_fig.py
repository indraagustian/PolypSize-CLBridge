"""Generate Fig 8: Track B Integrated Mechanistic, Frame-Disjoint, Calibration & L4 Efficiency Audit."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 9.5,
    "axes.titlesize": 11.0,
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT.parent / "experiments"
FIG_DIR = ROOT / "Paper_Q1_PolypSize_RINENG" / "Fig"
REPORT = EXP / "TrackB_Inference_Audit" / "track_b_master_report.json"

tb = json.loads(REPORT.read_text(encoding="utf-8"))

# Pull exact unrounded Test accuracies for Panel (a) pairing (A0 from 263/715 exact=263/742=35.44? No, 273/742)
b3_te_map = {r["model"]: r["bart_text_acc"] * 100.0 for r in tb["track_b3_head_calibration"] if r["split"] == "Test_Present"}
test_acc_map = {
    "A0": 36.79245283018868,
    "B_CE": b3_te_map["B_CE"],
    "C_CORAL": b3_te_map["C_CORAL"],
    "D_SACORN_r2": b3_te_map["D_SACORN_r2"],
    "E_CLBRIDGE": b3_te_map["E_CLBRIDGE"],
}

fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.4))
plt.subplots_adjust(wspace=0.25, hspace=0.35, top=0.90, bottom=0.07)
fig.suptitle(
    "Post-Hoc Mechanistic Audits: Frame-Disjoint Generalization, Causal Bridge Gating, Readout Agreement, and L4 Efficiency",
    fontsize=12.6, fontweight="bold", y=0.965,
)

# --- Panel (a): Frame-Disjoint Internal Val (n=772) vs Test (n=742) ---
ax = axes[0, 0]
b1 = tb["track_b1_internal_val"]
mods = [r["model"] for r in b1]
disp = ["A0", "B (CE)", "C (CORAL)", "D (SA-CORN)", "E (CL-Bridge)"]
iv_vals = [r["present_exact_acc"] * 100.0 for r in b1]
iv_lo = [(r["present_exact_acc"] - r["present_ci95_lo"]) * 100.0 for r in b1]
iv_hi = [(r["present_ci95_hi"] - r["present_exact_acc"]) * 100.0 for r in b1]
te_vals = [test_acc_map[m] for m in mods]

x = np.arange(len(mods))
w = 0.36
bars1 = ax.bar(x - w / 2, te_vals, width=w, color="#94a3b8", edgecolor="#1e293b", lw=0.8, label="Official Test (N=742)")
bars2 = ax.bar(
    x + w / 2, iv_vals, width=w, color="#0f766e", edgecolor="#0f172a", lw=0.8,
    yerr=[iv_lo, iv_hi], capsize=3.5, error_kw=dict(lw=1.1, ecolor="#0f172a"),
    label="Frame-Disjoint Int. Val (N=772, 622 Unseen Frames)",
)
for b, v in zip(bars1, te_vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, color="#334155")
for b, v, hi in zip(bars2, iv_vals, iv_hi):
    ax.text(b.get_x() + b.get_width() / 2, v + hi + 1.1, f"{v:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#065f46")

ax.annotate("+5.18 pp vs D\n($p_{\\mathrm{McN}}$ = 0.0027; $p_{\\mathrm{clust}}$ = 0.086)", xy=(4 + w / 2, 70.0), xytext=(2.25, 81.5),
            fontsize=8.0, fontweight="bold", color="#065f46",
            bbox=dict(boxstyle="round,pad=0.22", fc="#ecfdf5", ec="#10b981", lw=0.9),
            arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.4, connectionstyle="arc3,rad=-0.18"))
ax.set_xticks(x); ax.set_xticklabels(disp)
ax.set_ylim(0, 106)
ax.set_ylabel("Present-Polyp Exact Accuracy (%)")
ax.set_title("(a) Frame-Disjoint Internal Val vs Official Test", fontweight="bold")
ax.legend(loc="upper left", fontsize=7.8, frameon=True)
ax.grid(axis="y", ls=":", alpha=0.5)

# --- Panel (b): Causal Ablations on E_CLBRIDGE (Test PS & Unseen) ---
ax = axes[0, 1]
b2_map = {r["condition"]: r for r in tb["track_b2_causal_ablation"]}
cond_keys = ["E_CLBRIDGE_Normal", "E_BridgeShuffle", "E_GateZero"]
cond_lbls = ["Normal Bridge", "Bridge-Shuffle", "Gate-Zeroing\n(g_g=g_s=0)"]
x2 = np.arange(3)
w2 = 0.25
pres_v = [b2_map[k]["present_exact_acc"] * 100.0 for k in cond_keys]
gt20_v = [b2_map[k]["acc_>20"] * 100.0 for k in cond_keys]
spec_v = [b2_map[k]["specificity"] * 100.0 for k in cond_keys]

r1 = ax.bar(x2 - w2, pres_v, width=w2, color="#0f766e", edgecolor="#0f172a", lw=0.8, label="Present Exact (N=742)")
r2 = ax.bar(x2, gt20_v, width=w2, color="#f59e0b", edgecolor="#0f172a", lw=0.8, label="Large >20 mm Recall")
r3 = ax.bar(x2 + w2, spec_v, width=w2, color="#3b82f6", edgecolor="#0f172a", lw=0.8, label="none Specificity (N=1,183)")
for bars in (r1, r2, r3):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold")

ax.text(2, 68.5, "-13.88 pp Exact\n(p = 1.81e-13)", ha="center", va="center", fontsize=8.2, fontweight="bold",
        color="#991b1b", bbox=dict(boxstyle="round,pad=0.22", fc="#fef2f2", ec="#ef4444", lw=0.9))
ax.set_xticks(x2); ax.set_xticklabels(cond_lbls)
ax.set_ylim(0, 112)
ax.set_ylabel("Accuracy / Specificity (%)")
ax.set_title("(b) Causal Test-Time Bridge Ablation (E_CLBRIDGE)", fontweight="bold")
ax.legend(loc="upper right", fontsize=7.8, frameon=True)
ax.grid(axis="y", ls=":", alpha=0.5)

# --- Panel (c): Standalone Head vs BART-Text Readout Agreement ---
ax = axes[1, 0]
b3_te = {r["model"]: r for r in tb["track_b3_head_calibration"] if r["split"] == "Test_Present"}
b3_iv = {r["model"]: r for r in tb["track_b3_head_calibration"] if r["split"] == "InternalVal_Present"}
m_ord = ["B_CE", "C_CORAL", "D_SACORN_r2", "E_CLBRIDGE"]
m_lbl = ["B (CE)", "C (CORAL)", "D (SA-CORN)", "E (CL-Bridge)"]
x3 = np.arange(4)
h_te = [b3_te[m]["head_acc"] * 100.0 for m in m_ord]
b_te = [b3_te[m]["bart_text_acc"] * 100.0 for m in m_ord]
ag_te = [b3_te[m]["head_vs_bart_agree"] * 100.0 for m in m_ord]
ag_iv = [b3_iv[m]["head_vs_bart_agree"] * 100.0 for m in m_ord]

w3 = 0.25
ba1 = ax.bar(x3 - w3, h_te, width=w3, color="#6366f1", edgecolor="#0f172a", lw=0.8, label="Head Alone (Test, N=742)")
ba2 = ax.bar(x3, b_te, width=w3, color="#14b8a6", edgecolor="#0f172a", lw=0.8, label="BART Text (Test, N=742)")
ba3 = ax.bar(x3 + w3, ag_te, width=w3, color="#1e293b", edgecolor="#0f172a", lw=0.8, label="Head-vs-BART Agree (%, n_valid)")
for bars in (ba1, ba2, ba3):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.7, fontweight="bold")

ax.text(3 + w3, ag_te[-1] + 7.5, f"Int. Val:\n{ag_iv[-1]:.1f}%\n(k=0.798)", ha="center", va="bottom", fontsize=7.6,
        fontweight="bold", color="#065f46", bbox=dict(boxstyle="round,pad=0.18", fc="#ecfdf5", ec="#10b981", lw=0.8))
ax.set_xticks(x3); ax.set_xticklabels(m_lbl)
ax.set_ylim(0, 102)
ax.set_ylabel("Accuracy / Agreement (%)")
ax.set_title("(c) Closing Encoder-to-Decoder Readout Leakage", fontweight="bold")
ax.legend(loc="upper left", fontsize=7.8, frameon=True)
ax.grid(axis="y", ls=":", alpha=0.5)

# --- Panel (d): Unified NVIDIA L4 Latency vs Peak VRAM & Exact Acc ---
ax = axes[1, 1]
b4 = tb["track_b4_l4_efficiency"]
pts = [
    ("E_CLBRIDGE (beam=3)", next(r for r in b4 if r["model"] == "E_CLBRIDGE" and r["num_beams"] == 3), "#0f766e", "*", (860, 1.3)),
    ("A0 (beam=3)", next(r for r in b4 if r["model"] == "A0" and r["num_beams"] == 3), "#64748b", "s", (860, 3.0)),
    ("D (beam=3)", next(r for r in b4 if r["model"] == "D_SACORN_r2" and r["num_beams"] == 3), "#ea580c", "v", (860, 4.7)),
    ("E_CLBRIDGE (beam=1)", next(r for r in b4 if r["model"] == "E_CLBRIDGE" and r["num_beams"] == 1), "#10b981", "o", (860, 6.4)),
    ("Gautam 7B (48t)", next(r for r in b4 if r["model"] == "Gautam_Qwen2.5VL_7B_ft" and r["max_new_tokens"] == 48), "#f59e0b", "D", (1280, 19.3)),
]
for lbl, rec, col, mk, (tx, ty) in pts:
    lat = rec["mean_ms"]
    vram = rec["peak_vram_mb"] / 1024.0
    ax.scatter(lat, vram, s=260 if mk == "*" else 115, color=col, marker=mk, edgecolor="#0f172a", lw=1.0, zorder=4)
    ax.annotate(f"{lbl} ({lat:.0f} ms, {vram:.2f} GB)", xy=(lat, vram), xytext=(tx, ty),
                fontsize=7.9, fontweight="bold" if "E_CLBRIDGE" in lbl or "Gautam" in lbl else "normal",
                color="#065f46" if "E_CLBRIDGE" in lbl else "#1e293b", va="center",
                arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.75))

ax.annotate("", xy=(385, 2.55), xytext=(2345, 17.55),
            arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.8, ls="--", connectionstyle="arc3,rad=0.22"))
ax.text(1780, 10.6, "6.82x Faster (beam=3) / 7.72x (beam=1)\n8.72x Less Peak VRAM on NVIDIA L4",
        ha="center", va="center", fontsize=8.3, fontweight="bold", color="#0f766e",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ecfdf5", ec="#10b981", lw=0.9))
ax.set_xlim(150, 2680)
ax.set_ylim(0, 21)
ax.set_xlabel("Mean End-to-End Latency per Query (ms, NVIDIA L4)")
ax.set_ylabel("Peak GPU VRAM (GB)")
ax.set_title("(d) Single-GPU NVIDIA L4 Hardware Efficiency Frontier", fontweight="bold")
ax.grid(True, ls=":", alpha=0.45)

out = FIG_DIR / "fig8_track_b_mechanistic_audit"
fig.savefig(f"{out}.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{out}.pdf", bbox_inches="tight")
plt.close(fig)
print("Saved", out)
