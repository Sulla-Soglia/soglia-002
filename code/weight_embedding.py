"""
Token Embedding Visualization — Qwen3-4B
t-SNE of the embedding matrix: where do words live in weight space?
"""

import numpy as np
from gguf import GGUFReader
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from scipy.stats import gaussian_kde
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

from dequant import get_dequantized_matrix

MODEL_PATH = "D:/blobs/sha256-3e4cb14174460404e7a233e531675303b2fbf7749c02f91864fe311ab6344e4f"
OUT_DIR = "D:/Notre Baignée's workshop/Senderos/static"


def main():
    print("Loading Qwen3-4B...")
    reader = GGUFReader(MODEL_PATH)

    # Find embedding tensor
    emb_name = None
    for t in reader.tensors:
        if 'embed' in t.name.lower() or 'token_embd' in t.name:
            print(f"  Found: {t.name}, shape={t.shape}, type={t.tensor_type}")
            emb_name = t.name
            break

    if emb_name is None:
        # list all tensor names to find it
        for t in reader.tensors:
            if 'emb' in t.name.lower() or 'tok' in t.name.lower():
                print(f"  Candidate: {t.name}")
        print("  Trying 'token_embd.weight'...")
        emb_name = "token_embd.weight"

    mat = get_dequantized_matrix(reader, emb_name)
    if mat is None:
        print("Could not load embedding matrix!")
        return

    print(f"  Embedding shape: {mat.shape}")
    if mat.shape[0] < mat.shape[1]:
        mat = mat.T
        print(f"  Transposed to: {mat.shape}")
    vocab_size, emb_dim = mat.shape

    # Sample tokens for visualization (full vocab is too large for t-SNE)
    n_sample = 5000
    idx = np.random.choice(vocab_size, n_sample, replace=False)
    mat_s = mat[idx]

    # Compute norms
    norms = np.linalg.norm(mat_s, axis=1)

    # PCA pre-reduce
    print("  PCA pre-reduction...")
    pca = PCA(n_components=50)
    mat_pca = pca.fit_transform(mat_s)

    # t-SNE
    print("  t-SNE projection...")
    tsne = TSNE(n_components=2, perplexity=30, learning_rate='auto',
                init='pca', random_state=42, max_iter=1000)
    proj = tsne.fit_transform(mat_pca)

    # --- Plot 1: t-SNE colored by density ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 9), facecolor='#08080e')
    fig.suptitle(f"Qwen3-4B · Token Embedding Space ({vocab_size} tokens, {emb_dim}D → 2D)",
                 fontsize=18, color='#d0c0f0', y=0.98, fontweight='bold')

    # Density coloring
    ax1.set_facecolor('#08080e')
    xy = proj.T
    try:
        kde = gaussian_kde(xy, bw_method=0.15)
        density = kde(xy)
    except:
        density = np.ones(len(proj))
    order = density.argsort()
    x, y, d = proj[order, 0], proj[order, 1], density[order]
    ax1.scatter(x, y, c=d, s=2, alpha=0.7, cmap='inferno', edgecolors='none')
    ax1.set_title("Colored by Density", fontsize=13, color='#c0b0e0', fontweight='bold')
    ax1.set_aspect('equal')
    ax1.set_xticks([]); ax1.set_yticks([])
    for spine in ax1.spines.values():
        spine.set_color('#1a1a2e')

    # Norm coloring
    ax2.set_facecolor('#08080e')
    order2 = norms.argsort()
    x2, y2, n2 = proj[order2, 0], proj[order2, 1], norms[order2]
    sc = ax2.scatter(x2, y2, c=n2, s=2, alpha=0.7, cmap='viridis', edgecolors='none')
    ax2.set_title("Colored by Embedding Norm", fontsize=13, color='#c0b0e0', fontweight='bold')
    ax2.set_aspect('equal')
    ax2.set_xticks([]); ax2.set_yticks([])
    cbar = plt.colorbar(sc, ax=ax2, shrink=0.6, pad=0.02)
    cbar.set_label('‖embedding‖', color='#aaa', fontsize=9)
    cbar.ax.tick_params(colors='#666', labelsize=7)
    for spine in ax2.spines.values():
        spine.set_color('#1a1a2e')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out1 = f"{OUT_DIR}/weight_embedding_tsne.png"
    plt.savefig(out1, dpi=150, bbox_inches='tight', facecolor='#08080e')
    plt.close()
    print(f"Saved → {out1}")

    # --- Plot 2: Embedding norm distribution ---
    fig2, ax = plt.subplots(figsize=(12, 5), facecolor='#08080e')
    ax.set_facecolor('#0c0c14')
    all_norms = np.linalg.norm(mat, axis=1)
    ax.hist(all_norms, bins=200, color='#6b4c9a', alpha=0.8, edgecolor='none')
    ax.set_title(f"Token Embedding Norm Distribution (n={vocab_size})",
                fontsize=14, color='#d0c0f0', fontweight='bold')
    ax.set_xlabel("‖embedding‖", fontsize=11, color='#aaa')
    ax.set_ylabel("Count", fontsize=11, color='#aaa')
    ax.tick_params(colors='#666', labelsize=9)
    ax.grid(True, alpha=0.1, color='#444')
    for spine in ax.spines.values():
        spine.set_color('#1a1a2e')

    mean_n, std_n = all_norms.mean(), all_norms.std()
    ax.axvline(mean_n, color='#ffd700', linewidth=1.5, alpha=0.8)
    ax.text(mean_n + std_n * 0.1, ax.get_ylim()[1] * 0.9,
           f"mean={mean_n:.3f}\nstd={std_n:.3f}",
           fontsize=10, color='#ffd700')

    out2 = f"{OUT_DIR}/weight_embedding_norms.png"
    plt.savefig(out2, dpi=150, bbox_inches='tight', facecolor='#08080e')
    plt.close()
    print(f"Saved → {out2}")

    # --- Stats ---
    print(f"\n  Embedding stats:")
    print(f"    Vocab size: {vocab_size}")
    print(f"    Embedding dim: {emb_dim}")
    print(f"    Norm: mean={mean_n:.4f}, std={std_n:.4f}, min={all_norms.min():.4f}, max={all_norms.max():.4f}")
    print(f"    Value range: [{mat.min():.4f}, {mat.max():.4f}]")


if __name__ == "__main__":
    np.random.seed(42)
    main()
