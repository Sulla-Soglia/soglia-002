"""
Attention Head Anatomy — Qwen3-4B
Split Q/K/V matrices by head, t-SNE each head individually.
See what's inside each "pearl" from the earlier visualization.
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

NUM_HEADS = 32
HEAD_DIM = 80  # 2560 / 32 = 80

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

def split_heads(mat, num_heads):
    """Split rows into head groups. Q matrix rows = num_heads * head_dim."""
    rows = mat.shape[0]
    rows_per_head = rows // num_heads
    heads = []
    for h in range(num_heads):
        start = h * rows_per_head
        end = start + rows_per_head
        heads.append(mat[start:end])
    return heads

def main():
    print("Loading Qwen3-4B...")
    reader = GGUFReader(MODEL_PATH)

    target_layer = 15
    name = f"blk.{target_layer}.attn_q.weight"
    print(f"Extracting {name}...")
    mat = get_matrix(reader, name)
    if mat is None:
        print("Layer not found!")
        return

    print(f"  Matrix shape: {mat.shape}")
    heads = split_heads(mat, NUM_HEADS)
    print(f"  Split into {len(heads)} heads, each {heads[0].shape}")

    # PCA each head to 2D for the grid view
    cols = 8
    rows = (NUM_HEADS + cols - 1) // cols  # 4 rows
    fig, axes = plt.subplots(rows, cols, figsize=(28, 14), facecolor='#08080e')
    fig.suptitle(f"Qwen3-4B · Layer {target_layer} Attention Q — All 32 Heads (t-SNE)",
                 fontsize=18, color='#d0c0f0', y=0.98, fontweight='bold')
    axes = axes.flatten()

    for h in range(NUM_HEADS):
        print(f"  Head {h+1}/32...", end="\r")
        head_mat = heads[h]
        ax = axes[h]
        ax.set_facecolor('#08080e')

        # PCA pre-reduce then t-SNE
        n_comp = min(30, head_mat.shape[1], head_mat.shape[0] - 1)
        if n_comp < 2:
            ax.text(0.5, 0.5, "×", ha='center', va='center', fontsize=20, color='#333')
            ax.set_title(f"H{h}", fontsize=9, color='#888')
            continue

        pca = PCA(n_components=n_comp)
        reduced = pca.fit_transform(head_mat)

        tsne = TSNE(n_components=2, perplexity=min(15, len(reduced)//4),
                    learning_rate='auto', init='pca', random_state=42,
                    max_iter=800)
        proj = tsne.fit_transform(reduced)

        xy = proj.T
        try:
            kde = gaussian_kde(xy, bw_method=0.2)
            density = kde(xy)
        except Exception:
            density = np.ones(len(proj))

        order = density.argsort()
        x, y, d = proj[order, 0], proj[order, 1], density[order]

        ax.scatter(x, y, c=d, s=6, alpha=0.85, cmap='magma', edgecolors='none')
        ax.set_title(f"Head {h}", fontsize=9, color='#c0b0e0', fontweight='bold')
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color('#1a1a2e')

    print()
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = "D:/Notre Baignée's workshop/Senderos/static/weight_heads_L15.png"
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='#08080e')
    print(f"Saved → {out}")
    plt.close()

    # --- Part 2: All heads in shared PCA space, colored by head ---
    print("\nShared-space overlay...")
    fig2, ax2 = plt.subplots(figsize=(12, 12), facecolor='#08080e')
    ax2.set_facecolor('#08080e')

    all_rows = np.vstack(heads)
    pca_shared = PCA(n_components=2)
    all_proj = pca_shared.fit_transform(all_rows)

    cmap = plt.cm.hsv
    offset = 0
    for h in range(NUM_HEADS):
        n = heads[h].shape[0]
        proj = all_proj[offset:offset+n]
        offset += n
        color = cmap(h / NUM_HEADS)
        ax2.scatter(proj[:, 0], proj[:, 1], c=[color], s=3, alpha=0.6,
                   edgecolors='none', label=f'H{h}' if h % 8 == 0 else None)

    ax2.set_title(f"Layer {target_layer} — 32 Heads in Shared PCA Space",
                  fontsize=16, color='#d0c0f0', pad=12, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=8, facecolor='#15152a',
              edgecolor='#333', labelcolor='#aaa')
    ax2.set_aspect('equal')
    ax2.tick_params(colors='#444', labelsize=7)
    for spine in ax2.spines.values():
        spine.set_color('#1a1a2e')

    out2 = "D:/Notre Baignée's workshop/Senderos/static/weight_heads_L15_overlay.png"
    plt.savefig(out2, dpi=150, bbox_inches='tight', facecolor='#08080e')
    print(f"Saved → {out2}")
    plt.close()

if __name__ == "__main__":
    np.random.seed(42)
    main()
