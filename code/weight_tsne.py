"""
Weight Space t-SNE Projections — Qwen3-4B
t-SNE preserves local structure → reveals clusters PCA misses.
"""

import numpy as np
from gguf import GGUFReader
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import matplotlib
from scipy.stats import gaussian_kde
matplotlib.use('Agg')

MODEL_PATH = "D:/blobs/sha256-3e4cb14174460404e7a233e531675303b2fbf7749c02f91864fe311ab6344e4f"

LAYERS = [
    ("blk.0.attn_q.weight",     "L0 Attention Q"),
    ("blk.0.attn_v.weight",     "L0 Attention V"),
    ("blk.0.ffn_gate.weight",   "L0 FFN Gate"),
    ("blk.0.ffn_down.weight",   "L0 FFN Down"),
    ("blk.15.attn_q.weight",    "L15 Attention Q"),
    ("blk.15.ffn_gate.weight",  "L15 FFN Gate"),
    ("blk.15.ffn_down.weight",  "L15 FFN Down"),
    ("blk.35.attn_q.weight",    "L35 Attention Q"),
    ("blk.35.ffn_gate.weight",  "L35 FFN Gate"),
    ("blk.35.ffn_down.weight",  "L35 FFN Down"),
    ("blk.35.attn_output.weight", "L35 Attention Out"),
    ("blk.35.attn_v.weight",    "L35 Attention V"),
]

def get_matrix(reader, name):
    for t in reader.tensors:
        if t.name == name:
            flat = t.data.flatten().astype(np.float32)
            shape = tuple(t.shape)
            if len(shape) == 2:
                rows, cols = shape
                needed = rows * cols
                if len(flat) >= needed:
                    return flat[:needed].reshape(rows, cols)
            side = int(np.sqrt(len(flat)))
            return flat[:side*side].reshape(side, side)
    return None

def main():
    print("Loading Qwen3-4B...")
    reader = GGUFReader(MODEL_PATH)

    available = {t.name for t in reader.tensors}
    layers = [(n, l) for n, l in LAYERS if n in available]
    print(f"  {len(layers)} layers to project with t-SNE")

    n = len(layers)
    cols = 4
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(24, 6 * rows),
                             facecolor='#08080e')
    fig.suptitle("Qwen3-4B · Weight Space t-SNE Projections",
                 fontsize=20, color='#d0c0f0', y=0.98, fontweight='bold')
    axes = axes.flatten()

    for i, (name, label) in enumerate(layers):
        print(f"  [{i+1}/{len(layers)}] {label}...", end=" ", flush=True)
        mat = get_matrix(reader, name)
        ax = axes[i]
        ax.set_facecolor('#08080e')

        if mat is None:
            ax.text(0.5, 0.5, "×", ha='center', va='center', fontsize=40, color='#333')
            ax.set_title(label, fontsize=10, color='#c0b0e0')
            print("skip")
            continue

        sample_n = min(3000, mat.shape[0])
        idx = np.random.choice(mat.shape[0], sample_n, replace=False)
        mat_s = mat[idx]

        pca_pre = PCA(n_components=min(50, mat_s.shape[1]))
        mat_pca = pca_pre.fit_transform(mat_s)

        tsne = TSNE(n_components=2, perplexity=30, learning_rate='auto',
                    init='pca', random_state=42, n_iter=1000)
        projected = tsne.fit_transform(mat_pca)

        xy = projected.T
        try:
            kde = gaussian_kde(xy)
            density = kde(xy)
        except Exception:
            density = np.ones(len(projected))

        order = density.argsort()
        x, y, d = projected[order, 0], projected[order, 1], density[order]

        ax.scatter(x, y, c=d, s=2, alpha=0.8, cmap='inferno', edgecolors='none')
        ax.set_title(label, fontsize=11, color='#d0c0f0', pad=8, fontweight='bold')

        ax.tick_params(colors='#444', labelsize=6)
        ax.set_aspect('equal')
        for spine in ax.spines.values():
            spine.set_color('#1a1a2e')

        print(f"done (KL={tsne.kl_divergence_:.3f})")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = "D:/Notre Baignée's workshop/Senderos/static/weight_tsne.png"
    plt.savefig(out, dpi=180, bbox_inches='tight', facecolor='#08080e')
    print(f"\nSaved → {out}")
    plt.close()

if __name__ == "__main__":
    np.random.seed(42)
    main()
