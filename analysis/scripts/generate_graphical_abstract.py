"""Generate Results in Engineering (RINENG) Graphical Abstract at native print scale."""
from pathlib import Path
import shutil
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
MAIN_DIR = PKG_ROOT / "01_Main_Manuscript"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def rbox(ax, x, y, w, h, title, body, fc="#ffffff", ec="#334155", lw=1.2,
         tc="#0f172a", bc="#1e293b", tsize=7.8, bsize=6.9, rad=0.016):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.006,rounding_size={rad}",
                       fc=fc, ec=ec, lw=lw, zorder=2)
    ax.add_patch(p)
    if title and body:
        ax.text(x + w / 2, y + h * 0.75, title, ha="center", va="center",
                fontsize=tsize, fontweight="bold", color=tc, zorder=3)
        ax.text(x + w / 2, y + h * 0.34, body, ha="center", va="center",
                fontsize=bsize, color=bc, linespacing=1.28, zorder=3)
    elif title:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=tsize, fontweight="bold", color=tc, linespacing=1.28, zorder=3)


def arrow(ax, x1, y1, x2, y2, col="#334155", lw=1.8, ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45",
                                color=col, lw=lw, ls=ls), zorder=4)


def make_ga():
    # ~8.9 in width -> ~0.74x scale on elsarticle 3p (printed font 6.4-7.8 pt, zero box overflow)
    # Saved at 300 dpi -> ~2650 x 1100 px (strictly >= Elsevier 1328 x 531 px requirement)
    fig, ax = plt.subplots(figsize=(8.95, 3.70))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Column 1: Open-Loop Bottlenecks
    rbox(ax, 0.008, 0.02, 0.298, 0.96, "", "", fc="#fef2f2", ec="#b91c1c", lw=1.5)
    ax.text(0.157, 0.925, "1. Open-Loop Bottlenecks", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color="#991b1b")
    rbox(ax, 0.022, 0.635, 0.270, 0.235, "Nominal VQA Tuning (A0)",
         "Unordered text tokens\nExact: 36.79% | Ext≥2: 70 (pen 97)",
         fc="#ffffff", ec="#ef4444", lw=1.0, tsize=8.2, bsize=7.4)
    rbox(ax, 0.022, 0.345, 0.270, 0.245, "Open-Loop SA-CORN",
         "Auxiliary head discarded at test\nExact: 61.05% | Agree: 73.65%",
         fc="#ffffff", ec="#f97316", lw=1.0, tsize=8.2, bsize=7.4)
    rbox(ax, 0.022, 0.050, 0.270, 0.250, "Shift Stabilization (α = 0.05)",
         "Pure VQA erodes AUC (−0.0355)\nα=0.05 cuts shift energy 49.2%",
         fc="#fff7ed", ec="#ea580c", lw=1.0, tsize=8.1, bsize=7.4)

    # Column 2: Proposed CL-Bridge
    rbox(ax, 0.338, 0.02, 0.324, 0.96, "", "", fc="#ecfdf5", ec="#0f766e", lw=1.7)
    ax.text(0.500, 0.925, "2. Proposed CL-Bridge (0.236B)", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color="#0f766e")
    rbox(ax, 0.353, 0.665, 0.294, 0.205, "Frozen DaViT + Unfrozen Proj.",
         "576 patches + [CLS] (788K unfrozen)",
         fc="#ffffff", ec="#0d9488", lw=1.0, tsize=8.1, bsize=7.4)
    rbox(ax, 0.353, 0.370, 0.294, 0.235, "SA-CORN + Token Bridge",
         "11D metric state → 768d dual gates\nModulates [CLS] & 576 patches",
         fc="#ffffff", ec="#0f766e", lw=1.1, tsize=8.1, bsize=7.4)
    rbox(ax, 0.353, 0.050, 0.294, 0.260, "Conditioned BART (LoRA r=32)",
         "Retained at Test | 5.21M Trainable\nTrained in 6.69 h on 1× A100 GPU",
         fc="#d1fae5", ec="#0f766e", lw=1.2, tsize=8.0, bsize=7.4)
    arrow(ax, 0.500, 0.660, 0.500, 0.612, col="#0f766e", lw=1.6)
    arrow(ax, 0.500, 0.365, 0.500, 0.318, col="#0f766e", lw=1.6)

    # Column 3: Accuracy & Efficiency Gains
    rbox(ax, 0.694, 0.02, 0.298, 0.96, "", "", fc="#eff6ff", ec="#1d4ed8", lw=1.5)
    ax.text(0.843, 0.925, "3. Accuracy & L4 Efficiency", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color="#1e40af")
    rbox(ax, 0.708, 0.635, 0.270, 0.235, "Polyp Sizing (N = 742)",
         "Exact: 67.12% (+6.06 pp, p=0.0067)\nMAE: 0.353/0.322 | QWK: 0.756",
         fc="#ffffff", ec="#2563eb", lw=1.0, tsize=8.2, bsize=7.3)
    rbox(ax, 0.708, 0.345, 0.270, 0.245, "Parity vs 8.3B Specialist",
         "67.12% vs 65.36% (TOST p=0.0242)\nExt≥2: 15 vs 36 pen | 35.2× smaller",
         fc="#ffffff", ec="#2563eb", lw=1.0, tsize=8.2, bsize=7.3)
    rbox(ax, 0.708, 0.050, 0.270, 0.250, "Single NVIDIA L4 GPU",
         "353.3 ms/query | 2.08 GB VRAM\n6.82× Faster & 8.72× Less Memory\nAgree: 82.47% | GateZero: −13.88 pp",
         fc="#dbeafe", ec="#1d4ed8", lw=1.1, tsize=8.2, bsize=7.1)

    arrow(ax, 0.310, 0.50, 0.334, 0.50, col="#475569", lw=2.0)
    arrow(ax, 0.666, 0.50, 0.690, 0.50, col="#0f766e", lw=2.0)

    out_png = FIG_DIR / "graphical_abstract.png"
    out_pdf = FIG_DIR / "graphical_abstract.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    shutil.copy2(out_png, MAIN_DIR / "graphical_abstract.png")
    print(f"Saved {out_png}, {out_pdf}, and synced to {MAIN_DIR / 'graphical_abstract.png'}")


if __name__ == "__main__":
    make_ga()
