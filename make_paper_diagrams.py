from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path("paper_diagrams")
OUT.mkdir(parents=True, exist_ok=True)

def box(ax, xy, w, h, text):
    p = FancyBboxPatch(
        xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.5
    )
    ax.add_patch(p)
    ax.text(xy[0] + w/2, xy[1] + h/2, text, ha="center", va="center", fontsize=10)
    return p

def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="->", mutation_scale=14, linewidth=1.4))

def architecture():
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7)
    ax.axis("off")
    box(ax, (0.4, 2.8), 1.4, 1.0, "OCT\nB-scan")
    box(ax, (2.2, 2.6), 2.0, 1.4, "Retinal Encoder\nConvNeXtV2 / MIRAGE")
    box(ax, (4.8, 3.9), 2.0, 1.2, "Normal-Anatomy\nResidualizer (NAR)")
    box(ax, (4.8, 1.2), 2.0, 1.2, "Style Statistics\nEncoder")
    box(ax, (7.4, 3.9), 2.0, 1.2, "Bi-directional\nRetinal Evidence Mixer")
    box(ax, (7.4, 1.2), 2.0, 1.2, "Counterfactual\nStyle Intervention")
    box(ax, (10.0, 2.7), 2.0, 1.4, "Heterogeneous\nPrototype Bridge")
    box(ax, (12.5, 4.2), 1.1, 0.9, "Kermany\n4-class")
    box(ax, (12.5, 1.7), 1.1, 0.9, "OCT-C8\n8-class")
    arrow(ax, (1.8,3.3), (2.2,3.3))
    arrow(ax, (4.2,3.5), (4.8,4.5))
    arrow(ax, (4.2,3.0), (4.8,1.8))
    arrow(ax, (6.8,4.5), (7.4,4.5))
    arrow(ax, (6.8,1.8), (7.4,1.8))
    arrow(ax, (9.4,4.5), (10.0,3.7))
    arrow(ax, (9.4,1.8), (10.0,3.0))
    arrow(ax, (12.0,3.5), (12.5,4.6))
    arrow(ax, (12.0,3.2), (12.5,2.1))
    ax.text(7.0, 6.3, "OCT-Bridge Architecture", ha="center", fontsize=18, fontweight="bold")
    ax.text(
        7.0, 5.8,
        "Pathology = deviation from normal anatomy; disease semantics are aligned across datasets while style is intervened.",
        ha="center", fontsize=10
    )
    fig.tight_layout()
    fig.savefig(OUT/"octbridge_architecture.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT/"octbridge_architecture.pdf", bbox_inches="tight")
    plt.close(fig)

def label_bridge():
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 12); ax.set_ylim(0, 6); ax.axis("off")
    box(ax, (0.5, 2.1), 2.3, 1.8, "OCT2017\nCNV\nDME\nDRUSEN\nNORMAL")
    box(ax, (4.5, 1.7), 3.0, 2.6, "Shared semantic prototypes\nCNV\nDME\nDRUSEN\nNORMAL")
    box(ax, (9.2, 1.2), 2.3, 3.6, "OCT-C8\nAMD\nCNV\nCSR\nDME\nDR\nDRUSEN\nMH\nNORMAL")
    arrow(ax, (2.8,3.0), (4.5,3.0))
    arrow(ax, (7.5,3.0), (9.2,3.0))
    ax.text(6.0, 5.4, "Heterogeneous Label-Space Prototype Bridge", ha="center", fontsize=17, fontweight="bold")
    ax.text(6.0, 0.5, "Shared diseases are aligned; OCT-C8-only diseases remain private to its label space.", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT/"heterogeneous_label_bridge.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT/"heterogeneous_label_bridge.pdf", bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    architecture()
    label_bridge()
    print("Saved diagrams to", OUT)
