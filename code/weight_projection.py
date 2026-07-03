"""
Weight Space Projection Visualizer v2
Qwen3-4B weights → PCA 2D projection with density coloring.
"""

import numpy as np
from gguf import GGUFReader
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import matplotlib
from scipy.stats import gaussian_kde
matplotlib.use('Agg')

MODEL_PATH = "D:/blobs/sha256-3e4cb14174460404e7a233e531675303b2fbf7749c02f91864fe311ab6344e4f"

LAYERS_TO_VIS = [
    ("blk.0.attn_q.weight",    "L0 Attention Q"),
    ("blk.0.attn_k.weight",    "L0 Attention K"),
    ("blk.0.attn_v.weight",    "L0 Attention V"),
    ("blk.0.attn_output.weight", "L0 Attention Out"),
    ("blk.0.ffn_gate.weight",  "L0 FFN Gate"),
    ("blk.0.ffn_down.weight",  "L0 FFN Down"),
    ("blk.15.attn_q.weight",   "L15 Attention Q"),
    ("blk.15.ffn_gate.weight", "L15 FFN Gate"),
    ("blk.15.ffn_down.weight", "L15 FFN Down"),
    ("blk.35.attn_q.weight",   "L35 Attention Q"),
    ("blk.35.ffn_gate.weight", "L35 FFN Gate"),
    ("blk.35.ffn_down.weight", "L35 FFN Down"),
]

def project_weight(reader, name):
    tensor = None
    for t in reader.tensors:
        if t.name == name:
            tensor = t
            break
    if tensor is None:
        return None, None

    try:
        flat = tensor.data.flatten().astype(np.float32)
        shape = tuple(tensor.shape)

        if len(shape) == 2:
            rows, cols = shape
            needed = rows * cols
            if len(flat) >= needed:
                mat = flat[:needed].reshape(rows, cols)
            else:
                side = int(np.sqrt(len(flat)))
                mat = flat[:side*side].reshape(side, side)
        else:
            side = int(np.sqrt(len(flat)))
            mat = flat[:side*side].reshape(side, side)

        if mat.shape[0] > 4000:
            idx = np.random.choice(mat.shape[0], 4000, replace=False)
            mat = mat[idx]

        pca = PCA(n_components=2)
        projected = pca.fit_transform(mat)
        var_explained = pca.explained_variance_ratio_

        return projected, var_explained
    except Exception as e:
        print(f"  Error: {name}: {e}")
        return None, None

def main():
    print("Loading Qwen3-4B...")
    reader = GGUFReader(MODEL_PATH)

    available = {t.name for t in reader.tensors}
    layers = [(n, l) for n, l in LAYERS_TO_VIS if n in available]
    print(f"  Projecting {len(layers)} layers...")

    n = len(layers)
    cols = 4
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(22, 5.5 * rows),
                             facecolor='#0a0a0f')
    fig.suptitle("Qwen3-4B · Weight Space Projections (PCA → 2D)",
                 fontsize=18, color='#e0d0ff', y=0.98, fontweight='bold')
    axes = axes.flatten()

    cmap = plt.cm.magma

    for i, (name, label) in enumerate(layers):
        print(f"  {label}...")
        projected, var_exp = project_weight(reader, name)
        ax = axes[i]
        ax.set_facecolor('#0a0a0f')

        if projected is not None:
            xy = projected.T
            try:
                kde = gaussian_kde(xy)
                density = kde(xy)
            except Exception:
                density = np.ones(len(projected))

            order = density.argsort()
            x, y, d = projected[order, 0], projected[order, 1], density[order]

            ax.scatter(x, y, c=d, s=1.2, alpha=0.7, cmap=cmap, edgecolors='none')
            ax.set_title(f"{label}\nVar: {var_exp[0]:.1%} + {var_exp[1]:.1%}",
                        fontsize=10, color='#c0b0e0', pad=8)
        else:
            ax.set_title(f"{label}\n(failed)", fontsize=10, color='#c0b0e0')
            ax.text(0.5, 0.5, "×", ha='center', va='center',
                   fontsize=40, color='#333')

        ax.tick_params(colors='#555', labelsize=7)
        ax.set_aspect('equal')
        for spine in ax.spines.values():
            spine.set_color('#222')

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = "D:/Notre Baignée's workshop/Senderos/static/weight_projections.png"
    plt.savefig(out, dpi=180, bbox_inches='tight', facecolor='#0a0a0f')
    print(f"\nSaved → {out}")
    plt.close()

if __name__ == "__main__":
    np.random.seed(42)
    main()
