"""Generate clean, exact-verified architectural diagrams Fig 1 and Fig 2."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "Paper_Q1_PolypSize_RINENG" / "Fig"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def box(ax, x, y, w, h, title="", body="", fc="#ffffff", ec="#334155", lw=1.4, tc="#0f172a", bc="#1e293b", tsize=9.0, bsize=7.8, rad=0.014, pad=0.003):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad={pad},rounding_size={rad}", fc=fc, ec=ec, lw=lw, zorder=2)
    ax.add_patch(p)
    if title and body:
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center", fontsize=tsize, fontweight="bold", color=tc, zorder=3)
        ax.text(x + w / 2, y + h * 0.34, body, ha="center", va="center", fontsize=bsize, color=bc, linespacing=1.30, zorder=3)
    elif title:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tsize, fontweight="bold", color=tc, linespacing=1.30, zorder=3)
    elif body:
        ax.text(x + w / 2, y + h / 2, body, ha="center", va="center", fontsize=bsize, color=bc, linespacing=1.35, zorder=3)


def arrow(ax, x1, y1, x2, y2, col="#334155", ls="-", lw=1.6, rad=0.0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.42",
                                color=col, lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}"), zorder=4)


# ==============================================================================
# FIGURE 1: Controlled Rank-32 Ablation Paradigm Evolution (Verified N=742 Numbers)
# ==============================================================================
def make_fig1():
    fig, ax = plt.subplots(figsize=(16.0, 9.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.96, "Paradigm Evolution Across Controlled Rank-32 Ablations on Kvasir-VQA-x1 (N=742, ~0.236B Footprint)",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color="#0f172a")

    specs = [
        # Top row (3 cards)
        (0.03, 0.51, 0.29, 0.39, "(a) Baseline A0: VQA-Only", "#475569", "#f8fafc",
         "DaViT + Image Proj (768d) + LoRA r=32\n235.8M Total | 4.40M Trainable (1.87%)",
         "Autoregressive Text Decoder Only\nCross-Entropy Loss (Ordinal-Blind)\nNo Auxiliary Sizing Head",
         "Exact: 36.79% | MAE: 0.7161\nQWK: 0.2425 | Ext>=2: 70 (pen 97)", "#e2e8f0"),
        (0.355, 0.51, 0.29, 0.39, "(b) Variant B: Multi-Task CE Head", "#2563eb", "#eff6ff",
         "Mean Spatial Pool (h_mean, 768d)\n4 Independent Logits (No Order Prior)",
         "Text Decoder (L_VQA) + Aux CE Head\nHead DISCARDED at Inference [Open-Loop]",
         "Exact: 51.08% | MAE: 0.5028\nQWK: 0.5852 | Ext>=2: 23 (pen 51)", "#dbeafe"),
        (0.68, 0.51, 0.29, 0.39, "(c) Variant C: Multi-Task CORAL Head", "#7c3aed", "#f5f3ff",
         "Mean Spatial Pool + Shared Weight w^T h\n3 Rank Logits (Weight-Sharing Bound)",
         "Text Decoder (L_VQA) + CORAL (alpha=0.05)\nHead DISCARDED at Inference [Open-Loop]",
         "Exact: 52.02% | MAE: 0.4784\nQWK: 0.6394 | Ext>=2: 12 (pen 37)", "#ede9fe"),
        # Bottom row (2 wider cards): swapped clockwise -> (e) on left, (d) on right below (c)
        (0.08, 0.04, 0.39, 0.41, "(e) Proposed E_CLBRIDGE: Closed-Loop Token Bridge", "#0f766e", "#ecfdf5",
         "SACornHead + CLBridgeHead (16,916 params, 11D -> 768d)\n+ Unfrozen image_projection & norm (787,968 params) [2.21%]\nDual-Gate Modulation of Token 0 & 576 Spatial Tokens",
         "Ordinal Signals RETAINED at Test inside BART Encoder Input\nCluster-p vs SA-CORN: 2.22e-03 | vs 8.3B Ext>=2_pen: 7.53e-04",
         "Exact: 67.12% | MAE: 0.3219 | QWK: 0.8005 | Ext>=2: 3 (pen 15)", "#d1fae5"),
        (0.53, 0.04, 0.39, 0.41, "(d) Variant D: Open-Loop SA-CORN (Val-Selected r2)", "#ea580c", "#fff7ed",
         "1D Spatial Attention over 576 DaViT Patches\n+ 4D Area Stats + Monotonic CORN Chain (6,161 params)\n3-Term Loss: L_cond + 0.5 L_bce_uncond + 1.0 L_emd",
         "Text Decoder (L_VQA) + SA-CORN (alpha=0.05)\nOrdinal Head STILL DISCARDED at Inference [Open-Loop]",
         "Exact: 61.05% | MAE: 0.3814 | QWK: 0.7518 | Ext>=2: 7 (pen 28)", "#ffedd5"),
    ]

    for x, y, w, h, hdr, ec, fc, b1, b2, res_txt, rfc in specs:
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.018", fc=fc, ec=ec, lw=2.0, zorder=1)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.026, hdr, ha="center", va="center", fontsize=10.0, fontweight="bold", color=ec, zorder=3)
        b1_y = y + h - 0.145
        b1_h = 0.092
        b2_y = y + h - 0.270
        b2_h = 0.090
        r_y = y + 0.016
        r_h = 0.062
        box(ax, x + 0.018, b1_y, w - 0.036, b1_h, "", b1, fc="#ffffff", ec=ec, lw=1.0, bsize=7.4, pad=0.002)
        box(ax, x + 0.018, b2_y, w - 0.036, b2_h, "", b2, fc="#ffffff", ec="#b91c1c" if "DISCARDED" in b2 else ec, lw=1.0, bsize=7.3, pad=0.002)
        box(ax, x + 0.018, r_y, w - 0.036, r_h, res_txt, "", fc=rfc, ec=ec, lw=1.2, tc="#0f172a", tsize=7.7, pad=0.002)
        arrow(ax, x + w / 2, b1_y - 0.004, x + w / 2, b2_y + b2_h + 0.004, col=ec, lw=1.4)
        arrow(ax, x + w / 2, b2_y - 0.004, x + w / 2, r_y + r_h + 0.004, col=ec, lw=1.4)

    # Clockwise flow: (a) -> (b) -> (c) -> straight down -> (d) -> straight left -> (e)
    arrow(ax, 0.328, 0.705, 0.347, 0.705, col="#64748b", lw=2.0)
    arrow(ax, 0.653, 0.705, 0.672, 0.705, col="#64748b", lw=2.0)
    arrow(ax, 0.785, 0.502, 0.785, 0.458, col="#ea580c", lw=2.0)
    arrow(ax, 0.522, 0.245, 0.478, 0.245, col="#0f766e", lw=2.4)

    p_f = FIG_DIR / "fig1_paradigm_taxonomy"
    fig.savefig(f"{p_f}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{p_f}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig1_paradigm_taxonomy")


# ==============================================================================
# FIGURE 2: Clean Non-Overlapping Closed-Loop CL-Bridge Architecture Diagram
# ==============================================================================
def make_fig2():
    fig, ax = plt.subplots(figsize=(17.4, 9.8))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.96, "Closed-Loop Ordinal Visual Token Modulation Architecture (E_CLBRIDGE, ~0.236B Total / 5.21M Trainable)",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color="#0f172a")

    # 1. Input + Vision Backbone (left column)
    box(ax, 0.02, 0.56, 0.21, 0.34, "", "", fc="#f8fafc", ec="#1d4ed8", lw=1.6)
    ax.text(0.125, 0.885, "1. Inputs & Vision Backbone", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#1d4ed8")
    box(ax, 0.032, 0.780, 0.186, 0.080, "Endoscopy Frame I", "DaViT Encoder (Frozen Base)", fc="#eff6ff", ec="#3b82f6", lw=1.0, tsize=8.3, bsize=7.4)
    box(ax, 0.032, 0.675, 0.186, 0.085, "image_projection + image_proj_norm", "787,968 params (Unfrozen in E_CLBRIDGE)\nh_CLS (1x768) + F_patches (576x768)", fc="#fef3c7", ec="#d97706", lw=1.2, tsize=7.1, bsize=6.7)
    box(ax, 0.032, 0.580, 0.186, 0.060, "Clinical Prompt Tokens E_text(Q)", "Max new tokens=48, beams=3", fc="#f1f5f9", ec="#64748b", lw=0.9, tsize=7.8, bsize=7.0)
    arrow(ax, 0.125, 0.778, 0.125, 0.762, col="#2563eb", lw=1.5)

    # 2. Spatial-Attentive Ordinal Head (top center)
    box(ax, 0.26, 0.52, 0.385, 0.38, "", "", fc="#fffbeb", ec="#d97706", lw=1.7)
    ax.text(0.4525, 0.875, "2. Spatial-Attentive Ordinal Head (SACornHead: 6,161 params)", ha="center", va="center", fontsize=9.3, fontweight="bold", color="#b45309")
    box(ax, 0.275, 0.745, 0.355, 0.10, "Localization-Free 1D Spatial Attention & Foreground Fusion",
        "s_i = attn_q(LN(f_i)) / sqrt(768),   a = softmax(s) in R^{576}\nh_vis = LN((1 - sigmoid(fg_mix)) * h_CLS + sigmoid(fg_mix) * sum(a_i f_i))",
        fc="#ffffff", ec="#f59e0b", lw=1.0, tsize=8.2, bsize=7.3)
    box(ax, 0.275, 0.635, 0.170, 0.09, "4D Area Stats s_area", "mu_gate (mean sig), std,\nmax_s (tanh), entropy H(a)", fc="#ffffff", ec="#f59e0b", lw=1.0, tsize=8.0, bsize=7.1)
    box(ax, 0.460, 0.635, 0.170, 0.09, "CORN Rank Layer (K=4)", "fc_ord: [h_vis || s_area]\n(772 -> 3 logits z_1..z_3 = z_{i,0..2})", fc="#ffffff", ec="#f59e0b", lw=1.0, tsize=8.0, bsize=6.7)
    box(ax, 0.275, 0.535, 0.355, 0.08, "Monotonic Exceedance & Class Probabilities",
        "P_cum: P_k = P(y>=k | x) = prod_{j<=k} sigmoid(z_j) [k=1..3]\nP_cls [4D] = [1-P_1, P_1-P_2, P_2-P_3, P_3]",
        fc="#fef3c7", ec="#d97706", lw=1.1, tsize=8.0, bsize=7.0)
    arrow(ax, 0.36, 0.743, 0.36, 0.727, col="#d97706")
    arrow(ax, 0.545, 0.743, 0.545, 0.727, col="#d97706")
    arrow(ax, 0.447, 0.68, 0.458, 0.68, col="#d97706")
    arrow(ax, 0.545, 0.633, 0.545, 0.617, col="#d97706")

    # Straight horizontal arrow: Backbone (1) -> SA-CORN (2)
    arrow(ax, 0.232, 0.718, 0.258, 0.718, col="#2563eb", lw=2.0)

    # 3. Closed-Loop Metric Token Bridge (bottom center)
    box(ax, 0.26, 0.07, 0.385, 0.38, "", "", fc="#ecfdf5", ec="#0f766e", lw=1.9)
    ax.text(0.4525, 0.425, "3. Closed-Loop Metric Token Bridge (CLBridgeHead: 16,916 params)", ha="center", va="center", fontsize=9.1, fontweight="bold", color="#0f766e")
    box(ax, 0.275, 0.315, 0.355, 0.085, "11D Dense Metric State Descriptor",
        "d_metric = [ P_cls (4)  ||  P_cum (3)  ||  s_area (4) ]  in  R^{11}",
        fc="#ffffff", ec="#10b981", lw=1.0, tsize=8.1, bsize=7.5)
    box(ax, 0.275, 0.215, 0.355, 0.080, "Metric Projection into Visual Token Space",
        "m_vec = LayerNorm(Linear(11 -> 768)(d_metric))  in  R^{768}",
        fc="#ffffff", ec="#10b981", lw=1.0, tsize=8.1, bsize=7.5)
    box(ax, 0.275, 0.085, 0.355, 0.110, "Zero-Init Dual-Gated Visual Token Modulation (Retained at Test)",
        "Token 0:    t_0' = t_0 + tanh(gate_global) * [ m_vec + sigmoid(fg_scale) * (h_FG - t_0) ]\nPatches i:  t_i' = t_i + tanh(gate_spatial) * (576 * a_i) * m_vec   (i = 1..576)",
        fc="#d1fae5", ec="#0f766e", lw=1.2, tsize=8.0, bsize=7.1)
    arrow(ax, 0.4525, 0.518, 0.4525, 0.455, col="#0f766e", lw=2.2)
    arrow(ax, 0.4525, 0.313, 0.4525, 0.297, col="#0f766e")
    arrow(ax, 0.4525, 0.213, 0.4525, 0.197, col="#0f766e")

    # 4. Florence-2 BART Encoder-Decoder (top right)
    box(ax, 0.742, 0.47, 0.244, 0.43, "", "", fc="#fff1f2", ec="#be123c", lw=1.7)
    ax.text(0.864, 0.875, "4. Florence-2 BART LM (LoRA r=32)", ha="center", va="center", fontsize=8.9, fontweight="bold", color="#be123c")
    box(ax, 0.753, 0.745, 0.222, 0.10, "BART Encoder-Decoder Stream",
        "X = [ t_0', t_1', ..., t_576'  ||  E_text(Q) ]\nEncodes Visual + Prompt Tokens",
        fc="#ffffff", ec="#e11d48", lw=1.0, tsize=7.9, bsize=7.0)
    box(ax, 0.753, 0.615, 0.222, 0.105, "LoRA r=32 Transformer Blocks",
        "4,403,808 LoRA params (alpha=64)\nTargets: q_proj, qkv, proj, v_proj\nBackbone Base Frozen (231.4M)",
        fc="#ffffff", ec="#e11d48", lw=1.0, tsize=7.9, bsize=6.9)
    box(ax, 0.753, 0.490, 0.222, 0.100, "Clinical Text Output & Parsed Bin",
        "\"polyp measuring 5 to 10 millimeters\"\nN=742 Exact: 67.12% | MAE: 0.3219\nQWK: 0.8005 | Ext>=2: 3 (pen 15)",
        fc="#ffe4e6", ec="#be123c", lw=1.1, tsize=7.9, bsize=6.9)
    arrow(ax, 0.864, 0.743, 0.864, 0.722, col="#be123c")
    arrow(ax, 0.864, 0.613, 0.864, 0.592, col="#be123c")

    # 5. Three-Term Masked Multitask Loss (bottom right)
    box(ax, 0.742, 0.07, 0.244, 0.33, "", "", fc="#f8fafc", ec="#334155", lw=1.6)
    ax.text(0.864, 0.377, "5. Masked Multi-Task Training Loss", ha="center", va="center", fontsize=8.9, fontweight="bold", color="#0f172a")
    box(ax, 0.753, 0.255, 0.222, 0.095, "Three-Term Ordinal Objective",
        "L_ord = L_cond + 0.5 * L_bce_uncond\n        + 1.0 * L_emd   (masked if none)",
        fc="#ffffff", ec="#64748b", lw=1.0, tsize=7.9, bsize=7.0)
    box(ax, 0.753, 0.088, 0.222, 0.140, "Stabilized End-to-End Gradient Step",
        "L_step = (L_VQA + 0.05 * mean(L_ord)) / K_acc\nA100-40GB: 20,160 steps (6.69h)\nlr_lora=1e-5, lr_head=1e-3, linear warmup",
        fc="#e2e8f0", ec="#334155", lw=1.1, tsize=7.7, bsize=6.9)
    arrow(ax, 0.864, 0.253, 0.864, 0.230, col="#334155")

    # Clean orthogonal routing arrows (three non-overlapping vertical channels x=0.656, 0.679, 0.716)
    # Prompt Tokens E_text(Q) -> BART (4)
    ax.plot([0.125, 0.125, 0.656, 0.656], [0.578, 0.485, 0.485, 0.805], color="#475569", lw=1.5, ls="--", zorder=2)
    arrow(ax, 0.656, 0.805, 0.751, 0.805, col="#475569", lw=1.5)
    ax.text(0.20, 0.497, "Prompt Tokens E_text(Q)", fontsize=7.4, color="#475569", fontweight="bold")

    # Closed-loop Bridged Tokens (3) -> BART (4)
    ax.plot([0.648, 0.679, 0.679], [0.14, 0.14, 0.768], color="#0f766e", lw=2.3, zorder=3)
    arrow(ax, 0.679, 0.768, 0.751, 0.768, col="#0f766e", lw=2.3)
    ax.text(0.679, 0.23, "Bridged\nTokens\n(Retained\nat Test)", ha="center", va="center", fontsize=6.2, fontweight="bold",
            color="#0f766e", bbox=dict(boxstyle="round,pad=0.12", fc="#ecfdf5", ec="#10b981", lw=0.8), zorder=5)

    # Input 1 to Block 5: SACornHead (2) logits/probs -> Three-Term Ordinal Objective L_ord (Train Only)
    ax.plot([0.648, 0.716, 0.716], [0.575, 0.575, 0.305], color="#b45309", lw=1.6, ls="--", zorder=3)
    arrow(ax, 0.716, 0.305, 0.751, 0.305, col="#b45309", lw=1.6, ls="--")
    ax.text(0.716, 0.435, "z_k, P_cum,\nP_cls -> L_ord\n(Train Only)", ha="center", va="center", fontsize=6.0, fontweight="bold",
            color="#b45309", bbox=dict(boxstyle="round,pad=0.11", fc="#fffbeb", ec="#d97706", lw=0.8), zorder=5)

    # Input 2 to Block 5: BART LM (4) -> Training Loss Block (5) for L_VQA
    arrow(ax, 0.864, 0.468, 0.864, 0.405, col="#be123c", lw=1.8, ls="--")
    ax.text(0.864, 0.436, "L_VQA (Train Only)", ha="center", va="center", fontsize=6.5, fontweight="bold",
            color="#be123c", bbox=dict(boxstyle="round,pad=0.12", fc="#fff1f2", ec="#be123c", lw=0.8), zorder=5)

    p_f = FIG_DIR / "fig2_cl_bridge_architecture"
    fig.savefig(f"{p_f}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{p_f}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig2_cl_bridge_architecture")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
