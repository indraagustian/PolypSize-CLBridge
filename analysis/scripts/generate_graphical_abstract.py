"""Generate Results in Engineering landscape Graphical Abstract (>= 1328 x 531 px)."""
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


def rbox(ax, x, y, w, h, title, body, fc="#ffffff", ec="#334155", lw=1.4, tc="#0f172a", bc="#1e293b", tsize=10.0, bsize=8.6, rad=0.015):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.008,rounding_size={rad}", fc=fc, ec=ec, lw=lw, zorder=2)
    ax.add_patch(p)
    if title and body:
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center", fontsize=tsize, fontweight="bold", color=tc, zorder=3)
        ax.text(x + w / 2, y + h * 0.34, body, ha="center", va="center", fontsize=bsize, color=bc, linespacing=1.35, zorder=3)
    elif title:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tsize, fontweight="bold", color=tc, linespacing=1.35, zorder=3)


def arrow(ax, x1, y1, x2, y2, col="#334155", lw=2.0, ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color=col, lw=lw, ls=ls), zorder=4)


def make_ga():
    # 13.33 x 5.33 in @ 150 dpi = 2000 x 800 px (strictly >= 1328 x 531 px, ratio 2.5:1)
    fig, ax = plt.subplots(figsize=(13.33, 5.33))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    ax.text(0.5, 0.94, "Closed-Loop Ordinal Visual Token Modulation for Compact Endoscopic Polyp Sizing",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color="#0f172a")

    # Left panel: The Engineering Gap
    rbox(ax, 0.02, 0.06, 0.27, 0.80, "", "", fc="#fef2f2", ec="#b91c1c", lw=1.8)
    ax.text(0.155, 0.81, "1. Open-Loop Bottleneck", ha="center", va="center", fontsize=11.0, fontweight="bold", color="#991b1b")
    rbox(ax, 0.038, 0.57, 0.234, 0.18, "Nominal Token Loss (A0)",
         "Treats <5..>20 mm as flat words\nExact: 36.79% | Ext>=2: 70/742", fc="#ffffff", ec="#ef4444", lw=1.1, tsize=9.5, bsize=8.4)
    rbox(ax, 0.038, 0.34, 0.234, 0.18, "Open-Loop Aux Head (D)",
         "SA-CORN discarded at test time\nExact: 61.05% | Entropy H(a)=0.925", fc="#ffffff", ec="#f97316", lw=1.1, tsize=9.5, bsize=8.4)
    rbox(ax, 0.038, 0.10, 0.234, 0.19, "Diagnostic & Fix (alpha=0.05)",
         "Pure VQA erodes size AUC (+0.0355 drop)\nalpha=0.05 cuts shift total_ss -49.2%", fc="#fff7ed", ec="#ea580c", lw=1.1, tsize=9.5, bsize=8.1)

    # Center panel: Closed-Loop Architecture
    rbox(ax, 0.32, 0.06, 0.36, 0.80, "", "", fc="#ecfdf5", ec="#0f766e", lw=2.0)
    ax.text(0.50, 0.81, "2. E_CLBRIDGE (~0.236B VLM)", ha="center", va="center", fontsize=11.0, fontweight="bold", color="#0f766e")
    rbox(ax, 0.34, 0.60, 0.32, 0.15, "DaViT + Unfrozen image_projection",
         "576 spatial patches + [CLS] (787,968 unfrozen)", fc="#ffffff", ec="#0d9488", lw=1.1, tsize=9.5, bsize=8.4)
    rbox(ax, 0.34, 0.37, 0.32, 0.18, "1D Spatial Attn + CORN + CLBridgeHead",
         "s_area (4D) + P_cum (3D) + P_cls (4D) -> R^768\nDual scalar gates: gate_global, gate_spatial", fc="#ffffff", ec="#0f766e", lw=1.2, tsize=8.6, bsize=8.0)
    rbox(ax, 0.34, 0.10, 0.32, 0.22, "Conditioned BART Encoder-Decoder (LoRA r=32)",
         "X = [t_0', t_1', ..., t_576' || E_text(Q)]\nRetained at Test | 5.21M Trainable (2.21%)\nTrained in 6.69 h on 1x A100-40GB GPU", fc="#d1fae5", ec="#0f766e", lw=1.3, tsize=8.4, bsize=8.0)
    arrow(ax, 0.50, 0.598, 0.50, 0.555, col="#0f766e", lw=2.0)
    arrow(ax, 0.50, 0.368, 0.50, 0.325, col="#0f766e", lw=2.0)

    # Right panel: Verified Empirical Gains
    rbox(ax, 0.71, 0.06, 0.27, 0.80, "", "", fc="#eff6ff", ec="#1d4ed8", lw=1.8)
    ax.text(0.845, 0.81, "3. Quantitative Outcomes", ha="center", va="center", fontsize=11.0, fontweight="bold", color="#1e40af")
    rbox(ax, 0.724, 0.56, 0.242, 0.19, "Protocol A Sizing (N=742)",
         "Exact: 67.12% (+6.06% vs D, clust p=2.22e-3)\nMAE: 0.3219 | QWK: 0.8005 | Adj742: 97.98%", fc="#ffffff", ec="#2563eb", lw=1.1, tsize=9.2, bsize=7.0)
    rbox(ax, 0.724, 0.33, 0.242, 0.19, "~35.2x Smaller vs 8.3B SoTA",
         "Parity: 67.12% vs 65.36% (p=0.416 clust)\nExt>=2 pen: 15 vs 36 (p=7.5e-4, N=742)", fc="#ffffff", ec="#2563eb", lw=1.1, tsize=9.1, bsize=7.1)
    rbox(ax, 0.724, 0.09, 0.242, 0.20, "Entropy Collapse & Multi-Aspect",
         "H(a): 0.925 -> 0.610 (Wilcoxon p=5.99e-20)\nL2+L3 Parity vs 8.3B (26,100 Aspects)", fc="#dbeafe", ec="#1d4ed8", lw=1.2, tsize=9.0, bsize=7.1)

    arrow(ax, 0.295, 0.46, 0.317, 0.46, col="#475569", lw=2.2)
    arrow(ax, 0.685, 0.46, 0.707, 0.46, col="#0f766e", lw=2.4)

    out_png = FIG_DIR / "graphical_abstract.png"
    out_pdf = FIG_DIR / "graphical_abstract.pdf"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png} & {out_pdf}")


if __name__ == "__main__":
    make_ga()
