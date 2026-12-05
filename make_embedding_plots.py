import argparse
from pathlib import Path
import numpy as np
from src.plots import plot_umap, plot_tsne

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="Saved *_predictions.npz file")
    ap.add_argument("--classes", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tsne", action="store_true")
    args = ap.parse_args()

    data = np.load(args.npz)
    emb = data["embeddings"]
    y = data["y_true"]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    plot_umap(emb, y, args.classes, out.with_name(out.stem + "_umap.png"), args.seed)

    if args.tsne:
        n = min(len(emb), 3000)
        plot_tsne(
            emb[:n], y[:n], args.classes,
            out.with_name(out.stem + "_tsne.png"), args.seed
        )

if __name__ == "__main__":
    main()
