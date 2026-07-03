"""
Real Weight Visualizations — Qwen3-4B (properly dequantized)
1. t-SNE projections
2. SVD spectra
3. Q vs K vs V overlay
"""

import numpy as np
from gguf import GGUFReader
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA, TruncatedSVD
import matplotlib.pyplot as plt
import matplotlib
from scipy.stats import gaussian_kde
matplotlib.use('Agg')

from dequant import get_dequantized_matrix

MODEL_PATH = "D:/blobs/sha256-3e4cb14174460404e7a233e531675303b2fbf7749c02f91864fe311ab6344e4f"
OUT_DIR = "D:/Notre Baignée's workshop/Senderos/static"
SAMPLE_N = 2500


def sample_rows(mat, n=SAMPLE_N):
    if mat.shape[0] > n:
        idx = np.random.choice(mat.shape[0], n, replace=False)
        return mat[idx]
    return mat


def density_scatter(ax, proj, cmap='inferno', s=2, alpha=0.8):
    xy = proj.T
    try:
        kde = gaussian_kde(xy, bw_method=0.15)
        density = kde(xy)
    except Exception:
        density = np.ones(len(proj))
    order = density.argsort()
    x, y, d = proj[order, 0], proj[order, 1], density[order]
    ax.scatter(x, y, c=d, s=s, alpha=alpha, cmap=cmap, edgecolors='none')


def part1_tsne(reader):
    """t-SNE with real dequantized weights."""
    print("\n=== Part 1: t-SNE (Real Weights) ===")
    layers = [
        ("blk.0.attn_q.weight",    "L0 Attention Q"),
        ("blk.0.attn_v.weight",    "L0 Attention V"),
        ("blk.0.ffn_gate.weight",  "L0 FFN Gate"),
        ("blk.0.ffn_down.weight",  "L0 FFN Down"),
        ("blk.15.attn_q.weight",   "L15 Attention Q"),
        ("blk.15.ffn_gate.weight", "L15 FFN Gate"),
        ("blk.15.ffn_down.weight", "L15 FFN Down"),
        ("blk.35.attn_q.weight",   "L35 Attention Q"),
        ("blk.35.ffn_gate.weight", "L35 FFN Gate"),
        ("blk.35.ffn_down.weight", "L35 FFN Down"),
        ("blk.35.attn_output.weight", "L35 Attn Out"),
        ("blk.35.attn_v.weight",   "L35 Attention V"),
    ]

    n = len(layers)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(24, 6 * rows), facecolor='#08080e')
    fig.suptitle("Qwen3-4B · Real Weight t-SNE (Dequantized)",
                 fontsize=20, color='#d0c0f0', y=0.98, fontweight='bold')
    axes = axes.flatten()

    for i, (name, label) in enumerate(layers):
        print(f"  [{i+1}/{n}] {label}...", end=" ", flush=True)
        mat = get_dequantized_matrix(reader, name)
        ax = axes[i]
        ax.set_facecolor('#08080e')

        if mat is None or len(mat.shape) < 2:
            ax.text(0.5, 0.5, "×", ha='center', va='center', fontsize=30, color='#333')
            ax.set_title(label, fontsize=10, color='#888')
            print("skip")
            continue

        mat_s = sample_rows(mat)
        pca_pre = PCA(n_components=min(50, *mat_s.shape))
        mat_pca = pca_pre.fit_transform(mat_s)

        tsne = TSNE(n_components=2, perplexity=30, learning_rate='auto',
                    init='pca', random_state=42, max_iter=1000)
        proj = tsne.fit_transform(mat_pca)

        density_scatter(ax, proj)
        ax.set_title(label, fontsize=11, color='#d0c0f0', pad=8, fontweight='bold')
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color('#1a1a2e')
        print(f"KL={tsne.kl_divergence_:.3f}")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = f"{OUT_DIR}/weight_real_tsne.png"
    plt.savefig(out, dpi=180, bbox_inches='tight', facecolor='#08080e')
    plt.close()
    print(f"  Saved → {out}")


def part2_svd(reader):
    """SVD spectra with real weights."""
    print("\n=== Part 2: SVD Spectra (Real Weights) ===")

    layer_types = [
        ("attn_q", "Attention Q", "#ff6b6b"),
        ("attn_k", "Attention K", "#ffa07a"),
        ("attn_v", "Attention V", "#ffd700"),
        ("attn_output", "Attention Out", "#98fb98"),
        ("ffn_gate", "FFN Gate", "#87ceeb"),
        ("ffn_up", "FFN Up", "#9370db"),
        ("ffn_down", "FFN Down", "#ff69b4"),
    ]

    sample_layers = [0, 5, 10, 15, 20, 25, 30, 35]
    fig, axes = plt.subplots(2, 4, figsize=(24, 10), facecolor='#08080e')
    fig.suptitle("Qwen3-4B · Singular Value Spectra (Dequantized)",
                 fontsize=18, color='#d0c0f0', y=0.98, fontweight='bold')

    for idx, layer_id in enumerate(sample_layers):
        ax = axes.flatten()[idx]
        ax.set_facecolor('#0c0c14')

        for type_name, label, color in layer_types:
            name = f"blk.{layer_id}.{type_name}.weight"
            mat = get_dequantized_matrix(reader, name)
            if mat is None or len(mat.shape) < 2:
                continue

            n_comp = min(100, mat.shape[0] - 1, mat.shape[1] - 1)
            if n_comp < 2:
                continue

            svd = TruncatedSVD(n_components=n_comp, random_state=42)
            svd.fit(mat)
            sv = svd.singular_values_
            sv_norm = sv / sv[0]
            ax.plot(sv_norm, color=color, alpha=0.8, linewidth=1.5, label=label)

        ax.set_title(f"Layer {layer_id}", fontsize=12, color='#c0b0e0', fontweight='bold')
        ax.set_xlabel("Component", fontsize=8, color='#888')
        ax.set_ylabel("σ / σ₀", fontsize=8, color='#888')
        ax.set_ylim(0, 1.05)
        ax.tick_params(colors='#555', labelsize=7)
        ax.grid(True, alpha=0.1, color='#444')
        for spine in ax.spines.values():
            spine.set_color('#1a1a2e')
        if idx == 0:
            ax.legend(fontsize=7, facecolor='#15152a', edgecolor='#333',
                     labelcolor='#ccc', loc='upper right')
        print(f"  Layer {layer_id} done")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out1 = f"{OUT_DIR}/weight_real_svd_spectrum.png"
    plt.savefig(out1, dpi=150, bbox_inches='tight', facecolor='#08080e')
    plt.close()
    print(f"  Saved → {out1}")

    # Effective rank across layers
    print("  Computing effective rank...")
    num_layers = 36
    fig2, ax2 = plt.subplots(figsize=(14, 7), facecolor='#08080e')
    ax2.set_facecolor('#0c0c14')

    for type_name, label, color in layer_types:
        eff_ranks = []
        layers_x = []
        for layer_id in range(num_layers):
            name = f"blk.{layer_id}.{type_name}.weight"
            mat = get_dequantized_matrix(reader, name)
            if mat is None or len(mat.shape) < 2:
                continue
            n_comp = min(50, mat.shape[0] - 1, mat.shape[1] - 1)
            if n_comp < 2:
                continue
            svd = TruncatedSVD(n_components=n_comp, random_state=42)
            svd.fit(mat)
            sv = svd.singular_values_
            cumulative = np.cumsum(sv**2) / np.sum(sv**2)
            eff_rank = np.searchsorted(cumulative, 0.90) + 1
            eff_ranks.append(eff_rank)
            layers_x.append(layer_id)

        if eff_ranks:
            ax2.plot(layers_x, eff_ranks, color=color, marker='o', markersize=4,
                    linewidth=2, alpha=0.85, label=label)
        print(f"    {label}: {eff_ranks[:3]}...{eff_ranks[-3:] if len(eff_ranks) > 3 else ''}")

    ax2.set_title("Effective Rank (90% variance) Across Layers — Dequantized",
                  fontsize=16, color='#d0c0f0', fontweight='bold', pad=12)
    ax2.set_xlabel("Layer", fontsize=11, color='#aaa')
    ax2.set_ylabel("Effective Rank", fontsize=11, color='#aaa')
    ax2.legend(fontsize=9, facecolor='#15152a', edgecolor='#333', labelcolor='#ccc')
    ax2.tick_params(colors='#666', labelsize=9)
    ax2.grid(True, alpha=0.15, color='#444')
    for spine in ax2.spines.values():
        spine.set_color('#1a1a2e')

    out2 = f"{OUT_DIR}/weight_real_svd_rank.png"
    plt.savefig(out2, dpi=150, bbox_inches='tight', facecolor='#08080e')
    plt.close()
    print(f"  Saved → {out2}")


def part3_qkv(reader):
    """Q vs K vs V overlay in shared PCA space."""
    print("\n=== Part 3: Q vs K vs V Overlay ===")

    target_layers = [0, 15, 35]
    fig, axes = plt.subplots(1, 3, figsize=(21, 7), facecolor='#08080e')
    fig.suptitle("Qwen3-4B · Q vs K vs V in Shared PCA Space",
                 fontsize=18, color='#d0c0f0', y=0.98, fontweight='bold')

    colors = {'Q': '#ff6b6b', 'K': '#87ceeb', 'V': '#ffd700'}

    for idx, layer_id in enumerate(target_layers):
        ax = axes[idx]
        ax.set_facecolor('#08080e')

        mats = {}
        for qkv, key in [('attn_q', 'Q'), ('attn_k', 'K'), ('attn_v', 'V')]:
            name = f"blk.{layer_id}.{qkv}.weight"
            mat = get_dequantized_matrix(reader, name)
            if mat is not None and len(mat.shape) == 2:
                mats[key] = sample_rows(mat, 1500)

        if not mats:
            ax.text(0.5, 0.5, "×", ha='center', va='center', fontsize=30, color='#333')
            continue

        # Pad shorter matrices to match longest (Q has 4096 cols, K/V have 1024)
        max_cols = max(m.shape[1] for m in mats.values())
        for key in mats:
            if mats[key].shape[1] < max_cols:
                pad_width = max_cols - mats[key].shape[1]
                mats[key] = np.pad(mats[key], ((0, 0), (0, pad_width)), mode='constant')

        all_rows = np.vstack(list(mats.values()))
        pca = PCA(n_components=2)
        all_proj = pca.fit_transform(all_rows)

        offset = 0
        for key in ['Q', 'K', 'V']:
            if key not in mats:
                continue
            n = mats[key].shape[0]
            proj = all_proj[offset:offset+n]
            offset += n
            ax.scatter(proj[:, 0], proj[:, 1], c=colors[key], s=1.5, alpha=0.5,
                      edgecolors='none', label=key)

        ax.set_title(f"Layer {layer_id}", fontsize=14, color='#d0c0f0', fontweight='bold')
        ax.legend(fontsize=11, facecolor='#15152a', edgecolor='#333',
                 labelcolor='#ccc', markerscale=5)
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color('#1a1a2e')

        var = pca.explained_variance_ratio_
        ax.text(0.02, 0.02, f"Var: {var[0]:.1%}+{var[1]:.1%}",
               transform=ax.transAxes, fontsize=8, color='#666')
        print(f"  Layer {layer_id} done")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = f"{OUT_DIR}/weight_real_qkv.png"
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='#08080e')
    plt.close()
    print(f"  Saved → {out}")


if __name__ == "__main__":
    np.random.seed(42)
    print("Loading Qwen3-4B...")
    reader = GGUFReader(MODEL_PATH)
    part1_tsne(reader)
    part2_svd(reader)
    part3_qkv(reader)
    print("\nAll done!")
