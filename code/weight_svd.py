"""
SVD Spectrum — Qwen3-4B
Singular value decay curves for each layer type.
Reveals effective dimensionality: how many dimensions actually matter.
"""

import numpy as np
from gguf import GGUFReader
from sklearn.decomposition import TruncatedSVD
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

MODEL_PATH = "D:/blobs/sha256-3e4cb14174460404e7a233e531675303b2fbf7749c02f91864fe311ab6344e4f"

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

    num_layers = 0
    while f"blk.{num_layers}.attn_q.weight" in available:
        num_layers += 1

    layer_types = [
        ("attn_q", "Attention Q", "#ff6b6b"),
        ("attn_k", "Attention K", "#ffa07a"),
        ("attn_v", "Attention V", "#ffd700"),
        ("attn_output", "Attention Out", "#98fb98"),
        ("ffn_gate", "FFN Gate", "#87ceeb"),
        ("ffn_up", "FFN Up", "#9370db"),
        ("ffn_down", "FFN Down", "#ff69b4"),
    ]

    n_components = 100

    # --- Plot 1: SVD spectrum for selected layers ---
    sample_layers = [0, 5, 10, 15, 20, 25, 30, 35]
    fig, axes = plt.subplots(2, 4, figsize=(24, 10), facecolor='#08080e')
    fig.suptitle("Qwen3-4B · Singular Value Spectra by Layer",
                 fontsize=18, color='#d0c0f0', y=0.98, fontweight='bold')

    for idx, layer_id in enumerate(sample_layers):
        ax = axes.flatten()[idx]
        ax.set_facecolor('#0c0c14')

        for type_name, label, color in layer_types:
            name = f"blk.{layer_id}.{type_name}.weight"
            if name not in available:
                continue
            mat = get_matrix(reader, name)
            if mat is None:
                continue

            n_comp = min(n_components, mat.shape[0] - 1, mat.shape[1] - 1)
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
    out1 = "D:/Notre Baignée's workshop/Senderos/static/weight_svd_spectrum.png"
    plt.savefig(out1, dpi=150, bbox_inches='tight', facecolor='#08080e')
    plt.close()
    print(f"Saved → {out1}")

    # --- Plot 2: Effective rank across layers ---
    print("\nComputing effective rank across all layers...")
    fig2, ax2 = plt.subplots(figsize=(14, 7), facecolor='#08080e')
    ax2.set_facecolor('#0c0c14')

    for type_name, label, color in layer_types:
        eff_ranks = []
        layers_x = []
        for layer_id in range(num_layers):
            name = f"blk.{layer_id}.{type_name}.weight"
            if name not in available:
                continue
            mat = get_matrix(reader, name)
            if mat is None:
                continue

            n_comp = min(50, mat.shape[0] - 1, mat.shape[1] - 1)
            if n_comp < 2:
                continue

            svd = TruncatedSVD(n_components=n_comp, random_state=42)
            svd.fit(mat)
            sv = svd.singular_values_

            # effective rank = how many SVs needed to capture 90% of total
            cumulative = np.cumsum(sv**2) / np.sum(sv**2)
            eff_rank = np.searchsorted(cumulative, 0.90) + 1
            eff_ranks.append(eff_rank)
            layers_x.append(layer_id)

        if eff_ranks:
            ax2.plot(layers_x, eff_ranks, color=color, marker='o', markersize=4,
                    linewidth=2, alpha=0.85, label=label)
        print(f"  {label}: done")

    ax2.set_title("Effective Rank (90% variance) Across Layers",
                  fontsize=16, color='#d0c0f0', fontweight='bold', pad=12)
    ax2.set_xlabel("Layer", fontsize=11, color='#aaa')
    ax2.set_ylabel("Effective Rank", fontsize=11, color='#aaa')
    ax2.legend(fontsize=9, facecolor='#15152a', edgecolor='#333', labelcolor='#ccc')
    ax2.tick_params(colors='#666', labelsize=9)
    ax2.grid(True, alpha=0.15, color='#444')
    for spine in ax2.spines.values():
        spine.set_color('#1a1a2e')

    out2 = "D:/Notre Baignée's workshop/Senderos/static/weight_svd_rank.png"
    plt.savefig(out2, dpi=150, bbox_inches='tight', facecolor='#08080e')
    plt.close()
    print(f"Saved → {out2}")

if __name__ == "__main__":
    np.random.seed(42)
    main()
