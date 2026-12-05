"""Generate RINENG print-scale architectural diagrams Fig 1 and Fig 2 (7-8 pt typography)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

PKG_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = PKG_ROOT / "01_Main_Manuscript" / "TeX_Source" / "Fig"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def box(ax, x, y, w, h, title="", body="", fc="#ffffff", ec="#334155", lw=1.1,
        tc="#0f172a", bc="#1e293b", tsize=8.2, bsize=7.4, rad=0.012, pad=0.003):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad={pad},rounding_size={rad}",
                       fc=fc, ec=ec, lw=lw, zorder=2)
    ax.add_patch(p)
    if title and body:
        ax.text(x + w / 2, y + h * 0.76, title, ha="center", va="center",
                fontsize=tsize, fontweight="bold", color=tc, zorder=3)
        ax.text(x + w / 2, y + h * 0.34, body, ha="center", va="center",
                fontsize=bsize, color=bc, linespacing=1.24, zorder=3)
    elif title:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=tsize, fontweight="bold", color=tc, linespacing=1.24, zorder=3)
    elif body:
        ax.text(x + w / 2, y + h / 2, body, ha="center", va="center",
                fontsize=bsize, color=bc, linespacing=1.24, zorder=3)


def arrow(ax, x1, y1, x2, y2, col="#334155", ls="-", lw=1.4, rad=0.0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>,head_width=0.24,head_length=0.38",
                                color=col, lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}"), zorder=4)


# ==============================================================================
# FIGURE 1: Controlled Rank-32 Ablation Paradigm Evolution (~9.4 in -> 6.4-7.6 pt)
# ==============================================================================
def make_fig1():
    fig, ax = plt.subplots(figsize=(9.4, 5.7))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    specs = [
        # Top row (3 cards)
        (0.008, 0.525, 0.306, 0.46, "(a) Baseline A0: VQA-Only", "#475569", "#f8fafc",
         "DaViT + Proj (768d) + LoRA r=32\n235.8M Total | 4.40M Trainable",
         "Autoregressive Decoder Only\nNominal Cross-Entropy Loss",
         "Exact: 36.79% | Ext≥2: 70 (pen 97)\nMAE: 0.775/0.716 | QWK: 0.148/0.243", "#e2e8f0"),
        (0.347, 0.525, 0.306, 0.46, "(b) Variant B: Multi-Task CE", "#2563eb", "#eff6ff",
         "Mean Spatial Pool (768d)\n4 Nominal Class Logits",
         "L_VQA + Aux CE (α = 0.05)\nHead DISCARDED at Test",
         "Exact: 51.08% | Ext≥2: 23 (pen 51)\nMAE: 0.573/0.503 | QWK: 0.469/0.585", "#dbeafe"),
        (0.686, 0.525, 0.306, 0.46, "(c) Variant C: CORAL Head", "#7c3aed", "#f5f3ff",
         "Mean Pool + Shared Weight w^T h\n3 Cumulative Rank Logits",
         "L_VQA + CORAL (α = 0.05)\nHead DISCARDED at Test",
         "Exact: 52.02% | Ext≥2: 12 (pen 37)\nMAE: 0.542/0.478 | QWK: 0.534/0.639", "#ede9fe"),
        # Bottom row (2 wider cards): clockwise (c) -> (d) on right -> (e) on left
        (0.035, 0.015, 0.435, 0.455, "(e) Proposed E_CLBRIDGE (Closed-Loop)", "#0f766e", "#ecfdf5",
         "SA-CORN + CL-Bridge (16,916 params, 11D → 768d)\n+ Unfrozen Projector & Norm (788K; 2.21% trainable)",
         "Dual Gates Retained inside BART Encoder Input\np_Holm vs D: 0.0067 | TOST ±6.0 pp vs 8.3B: p=0.0242",
         "Exact: 67.12% | Ext≥2: 3 (pen 15)\nMAE pen/val: 0.3531/0.3219 | QWK: 0.7556/0.8005", "#d1fae5"),
        (0.530, 0.015, 0.435, 0.455, "(d) Variant D: Open-Loop SA-CORN (r2)", "#ea580c", "#fff7ed",
         "1D Patch Attention (576 tokens) + 4D Area Stats\nMonotonic CORN + Squared EMD (6,161 params)",
         "L_VQA + 3-Term Ordinal Loss (α = 0.05)\nHead STILL DISCARDED at Inference",
         "Exact: 61.05% | Ext≥2: 7 (pen 28)\nMAE pen/val: 0.4340/0.3814 | QWK: 0.6757/0.7518", "#ffedd5"),
    ]

    for x, y, w, h, hdr, ec, fc, b1, b2, res_txt, rfc in specs:
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.005,rounding_size=0.016",
                           fc=fc, ec=ec, lw=1.6, zorder=1)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.032, hdr, ha="center", va="center",
                fontsize=9.0, fontweight="bold", color=ec, zorder=3)
        b1_y = y + h - 0.175
        b1_h = 0.108
        b2_y = y + h - 0.315
        b2_h = 0.105
        r_y = y + 0.016
        r_h = 0.095
        box(ax, x + 0.014, b1_y, w - 0.028, b1_h, "", b1, fc="#ffffff", ec=ec, lw=0.9, bsize=7.6, pad=0.002)
        box(ax, x + 0.014, b2_y, w - 0.028, b2_h, "", b2, fc="#ffffff",
            ec="#b91c1c" if "DISCARDED" in b2 else ec, lw=0.9, bsize=7.6, pad=0.002)
        box(ax, x + 0.014, r_y, w - 0.028, r_h, res_txt, "", fc=rfc, ec=ec, lw=1.1,
            tc="#0f172a", tsize=6.85 if w < 0.35 else 7.4, pad=0.002)
        arrow(ax, x + w / 2, b1_y - 0.004, x + w / 2, b2_y + b2_h + 0.004, col=ec, lw=1.2)
        arrow(ax, x + w / 2, b2_y - 0.004, x + w / 2, r_y + r_h + 0.004, col=ec, lw=1.2)

    # Clockwise flow: (a) -> (b) -> (c) -> (d) -> (e)
    arrow(ax, 0.318, 0.755, 0.342, 0.755, col="#64748b", lw=1.7)
    arrow(ax, 0.657, 0.755, 0.681, 0.755, col="#64748b", lw=1.7)
    arrow(ax, 0.815, 0.518, 0.815, 0.476, col="#ea580c", lw=1.8)
    arrow(ax, 0.523, 0.242, 0.477, 0.242, col="#0f766e", lw=2.0)

    p_f = FIG_DIR / "fig1_paradigm_taxonomy"
    fig.savefig(f"{p_f}.png", dpi=450, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(f"{p_f}.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("Saved fig1_paradigm_taxonomy")


# ==============================================================================
# FIGURE 2: Closed-Loop CL-Bridge Architecture Diagram (~9.5 in -> 6.4-7.6 pt)
# ==============================================================================
def make_fig2():
    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # 1. Inputs & Vision Backbone (left column)
    box(ax, 0.008, 0.53, 0.228, 0.45, "", "", fc="#f8fafc", ec="#1d4ed8", lw=1.4)
    ax.text(0.122, 0.950, "1. Inputs & Backbone", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color="#1d4ed8")
    box(ax, 0.018, 0.805, 0.208, 0.105, "Endoscopy Frame I",
        "DaViT Encoder (Frozen)", fc="#eff6ff", ec="#3b82f6", lw=0.9, tsize=8.1, bsize=7.5)
    box(ax, 0.018, 0.662, 0.208, 0.115, "Unfrozen Projector",
        "787,968 params\n[CLS] + 576 patches (768d)", fc="#fef3c7", ec="#d97706", lw=1.0, tsize=8.0, bsize=7.3)
    box(ax, 0.018, 0.545, 0.208, 0.092, "Prompt Tokens",
        "$\\mathbf{E}_{\\mathrm{text}}(Q)$ (beams=3)", fc="#f1f5f9", ec="#64748b", lw=0.9, tsize=8.0, bsize=7.4)
    arrow(ax, 0.122, 0.802, 0.122, 0.781, col="#2563eb", lw=1.3)

    # 2. Spatial-Attentive Ordinal Head (top center)
    box(ax, 0.264, 0.52, 0.398, 0.46, "", "", fc="#fffbeb", ec="#d97706", lw=1.5)
    ax.text(0.463, 0.950, "2. SA-CORN Head (6,161 params)", ha="center", va="center",
            fontsize=8.9, fontweight="bold", color="#b45309")
    box(ax, 0.278, 0.788, 0.370, 0.126, "1D Patch Attention & Foreground Pool",
        "$a_i = \\mathrm{softmax}(s_i),\\; \\mathbf{h}_{\\mathrm{FG}} = \\Sigma_i\\, a_i \\mathbf{f}_i$\n"
        "$\\mathbf{h}_{\\mathrm{vis}} = \\mathrm{LN}((1-\\sigma(\\beta))\\mathbf{t}_0 + \\sigma(\\beta)\\mathbf{h}_{\\mathrm{FG}})$",
        fc="#ffffff", ec="#f59e0b", lw=0.9, tsize=8.0, bsize=7.3)
    box(ax, 0.278, 0.652, 0.178, 0.112, "4D Area Stats",
        "$\\mathbf{s}_{\\mathrm{area}}$: $\\mu_{\\mathrm{gate}}, \\sigma_{\\mathrm{gate}}$,\n$\\mathrm{max}_s, H(\\mathbf{a})$",
        fc="#ffffff", ec="#f59e0b", lw=0.9, tsize=8.0, bsize=7.3)
    box(ax, 0.470, 0.652, 0.178, 0.112, "CORN Layer",
        "$[\\mathbf{h}_{\\mathrm{vis}} \\Vert \\mathbf{s}_{\\mathrm{area}}]$\n$772 \\to 3$ logits $z_{1..3}$",
        fc="#ffffff", ec="#f59e0b", lw=0.9, tsize=8.0, bsize=7.3)
    box(ax, 0.278, 0.532, 0.370, 0.096, "Monotonic Rank Probabilities",
        "$P_k = \\prod_{j\\leq k}\\sigma(z_j),\\; \\mathbf{p}_{\\mathrm{cls}} \\in \\Delta^3$",
        fc="#fef3c7", ec="#d97706", lw=1.0, tsize=8.0, bsize=7.4)
    arrow(ax, 0.367, 0.788, 0.367, 0.768, col="#d97706")
    arrow(ax, 0.559, 0.788, 0.559, 0.768, col="#d97706")
    arrow(ax, 0.458, 0.708, 0.468, 0.708, col="#d97706")
    arrow(ax, 0.559, 0.650, 0.559, 0.631, col="#d97706")

    # Backbone (1) -> SA-CORN (2)
    arrow(ax, 0.238, 0.720, 0.262, 0.720, col="#2563eb", lw=1.8)

    # 3. Closed-Loop Metric Token Bridge (bottom center)
    box(ax, 0.264, 0.02, 0.398, 0.44, "", "", fc="#ecfdf5", ec="#0f766e", lw=1.6)
    ax.text(0.463, 0.430, "3. CL-Bridge (+10,755; 16,916 joint)", ha="center", va="center",
            fontsize=8.9, fontweight="bold", color="#0f766e")
    box(ax, 0.278, 0.305, 0.370, 0.094, "11D Metric State Vector",
        "$\\mathbf{d}_{\\mathrm{metric}} = [\\mathbf{p}_{\\mathrm{cls}}(4) \\Vert \\mathbf{p}_{\\mathrm{cum}}(3) \\Vert \\mathbf{s}_{\\mathrm{area}}(4)]$",
        fc="#ffffff", ec="#10b981", lw=0.9, tsize=8.0, bsize=7.4)
    box(ax, 0.278, 0.188, 0.370, 0.094, "Metric Embedding Projection",
        "$\\mathbf{m}_{\\mathrm{vec}} = \\mathrm{LN}(\\mathbf{W}_{\\mathrm{bridge}}\\mathbf{d}_{\\mathrm{metric}} + \\mathbf{b}) \\in \\mathbb{R}^{768}$",
        fc="#ffffff", ec="#10b981", lw=0.9, tsize=8.0, bsize=7.4)
    box(ax, 0.278, 0.035, 0.370, 0.130, "Dual-Gated Token Modulation (Test)",
        "$\\mathbf{t}_0' = \\mathbf{t}_0 + \\tanh(g_g)[\\mathbf{m}_{\\mathrm{vec}} + \\sigma(\\gamma)(\\mathbf{h}_{\\mathrm{FG}}-\\mathbf{t}_0)]$\n"
        "$\\mathbf{t}_i' = \\mathbf{t}_i + \\tanh(g_s)(576\\,a_i)\\mathbf{m}_{\\mathrm{vec}}$",
        fc="#d1fae5", ec="#0f766e", lw=1.1, tsize=8.0, bsize=7.2)
    arrow(ax, 0.463, 0.518, 0.463, 0.463, col="#0f766e", lw=1.9)
    arrow(ax, 0.463, 0.303, 0.463, 0.285, col="#0f766e")
    arrow(ax, 0.463, 0.186, 0.463, 0.168, col="#0f766e")

    # 4. Florence-2 BART Encoder-Decoder (top right)
    box(ax, 0.742, 0.48, 0.250, 0.50, "", "", fc="#fff1f2", ec="#be123c", lw=1.5)
    ax.text(0.867, 0.950, "4. BART LM (LoRA r=32)", ha="center", va="center",
            fontsize=8.7, fontweight="bold", color="#be123c")
    box(ax, 0.754, 0.792, 0.226, 0.120, "Conditioned Input",
        "$[\\mathbf{t}_0', \\mathbf{t}_{1..576}' \\Vert \\mathbf{E}_{\\mathrm{text}}(Q)]$\nEncoder-Decoder Stream",
        fc="#ffffff", ec="#e11d48", lw=0.9, tsize=8.0, bsize=7.3)
    box(ax, 0.754, 0.642, 0.226, 0.124, "LoRA r=32 Adapters",
        "4.40M LoRA (α=64)\nq_proj, qkv, proj, v_proj\nBase Frozen (231.4M)",
        fc="#ffffff", ec="#e11d48", lw=0.9, tsize=8.0, bsize=7.2)
    box(ax, 0.754, 0.495, 0.226, 0.120, "Parsed Size Output",
        "Exact: 67.12% | Ext≥2: 3 [15]\nMAE: 0.353 / 0.322\nQWK: 0.756 / 0.801",
        fc="#ffe4e6", ec="#be123c", lw=1.0, tsize=8.0, bsize=7.2)
    arrow(ax, 0.867, 0.790, 0.867, 0.769, col="#be123c")
    arrow(ax, 0.867, 0.640, 0.867, 0.618, col="#be123c")

    # 5. Masked Multi-Task Loss (bottom right)
    box(ax, 0.742, 0.02, 0.250, 0.38, "", "", fc="#f8fafc", ec="#334155", lw=1.4)
    ax.text(0.867, 0.370, "5. Multi-Task Loss", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color="#0f172a")
    box(ax, 0.754, 0.226, 0.226, 0.112, "3-Term Ordinal Loss",
        "$\\mathcal{L}_{\\mathrm{ord}} = \\mathcal{L}_{\\mathrm{cond}} + 0.5\\mathcal{L}_{\\mathrm{bce}}$\n"
        "$+ 1.0\\mathcal{L}_{\\mathrm{emd}}$ (masked)",
        fc="#ffffff", ec="#64748b", lw=0.9, tsize=8.0, bsize=7.3)
    box(ax, 0.754, 0.036, 0.226, 0.162, "Stabilized Step",
        "$\\mathcal{L}_{\\mathrm{VQA}} + 0.05\\,\\overline{\\mathcal{L}}_{\\mathrm{ord}}$\n"
        "20,160 steps (6.69 h A100)\nlr: 1e−5 LoRA / 1e−3 head",
        fc="#e2e8f0", ec="#334155", lw=1.0, tsize=8.0, bsize=7.2)
    arrow(ax, 0.867, 0.224, 0.867, 0.201, col="#334155")

    # Orthogonal routing lines & clean >= 6.5 pt badges
    ax.plot([0.122, 0.122, 0.680, 0.680], [0.543, 0.488, 0.488, 0.865],
            color="#475569", lw=1.3, ls="--", zorder=2)
    arrow(ax, 0.680, 0.865, 0.752, 0.865, col="#475569", lw=1.3)
    ax.text(0.125, 0.445, "Prompt $\\mathbf{E}_{\\mathrm{text}}(Q)$\n(to Encoder)",
            ha="center", va="center", fontsize=7.5, fontweight="bold", color="#334155",
            bbox=dict(boxstyle="round,pad=0.20", fc="#f1f5f9", ec="#94a3b8", lw=0.8))

    ax.plot([0.664, 0.698, 0.698], [0.100, 0.100, 0.825], color="#0f766e", lw=2.0, zorder=3)
    arrow(ax, 0.698, 0.825, 0.752, 0.825, col="#0f766e", lw=2.0)
    ax.text(0.125, 0.165, "Closed-Loop Signal:\nModulated Visual\nTokens $\\mathbf{t}_0', \\mathbf{t}_{1..576}'$\nRetained at Inference",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0f766e",
            bbox=dict(boxstyle="round,pad=0.28", fc="#ecfdf5", ec="#10b981", lw=1.0), zorder=5)
    arrow(ax, 0.224, 0.165, 0.275, 0.120, col="#0f766e", lw=1.3, ls=":")

    ax.plot([0.664, 0.720, 0.720], [0.580, 0.580, 0.280], color="#b45309", lw=1.4, ls="--", zorder=3)
    arrow(ax, 0.720, 0.280, 0.752, 0.280, col="#b45309", lw=1.4, ls="--")

    arrow(ax, 0.805, 0.478, 0.805, 0.404, col="#be123c", lw=1.6, ls="--")
    ax.text(0.902, 0.441, "$\\mathcal{L}_{\\mathrm{VQA}}$ (Train)", ha="center", va="center",
            fontsize=7.5, fontweight="bold", color="#be123c",
            bbox=dict(boxstyle="round,pad=0.18", fc="#fff1f2", ec="#be123c", lw=0.8), zorder=5)

    p_f = FIG_DIR / "fig2_cl_bridge_architecture"
    fig.savefig(f"{p_f}.png", dpi=450, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(f"{p_f}.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("Saved fig2_cl_bridge_architecture")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
