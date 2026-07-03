"""
Weight Distribution Analysis — Qwen3-4B
Per-layer statistics: mean, std, kurtosis, skewness.
Kurtosis = tail heaviness. Hypothesis: safety fine-tuning compresses tails → higher kurtosis.
"""

import numpy as np
from gguf import GGUFReader
from scipy.stats import kurtosis, skew
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

from dequant import get_dequantized_matrix

MODEL_PATH = "D:/blobs/sha256-3e4cb14174460404e7a233e531675303b2fbf7749c02f91864fe311ab6344e4f"
OUT_DIR = "D:/Notre Baignée's workshop/Senderos/static"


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

    # --- Plot 1: Kurtosis and Skewness across layers ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), facecolor='#08080e')
    fig.suptitle("Qwen3-4B · Weight Distribution Statistics Across Layers",
                 fontsize=18, color='#d0c0f0', y=0.98, fontweight='bold')

    for type_name, label, color in layer_types:
        kurt_vals = []
        skew_vals = []
        layers_x = []

        for layer_id in range(num_layers):
            name = f"blk.{layer_id}.{type_name}.weight"
            mat = get_dequantized_matrix(reader, name)
            if mat is None:
                continue
            flat = mat.flatten()
            kurt_vals.append(kurtosis(flat, fisher=True))
            skew_vals.append(skew(flat))
            layers_x.append(layer_id)

        if kurt_vals:
            ax1.plot(layers_x, kurt_vals, color=color, marker='o', markersize=3,
                    linewidth=1.8, alpha=0.85, label=label)
            ax2.plot(layers_x, skew_vals, color=color, marker='o', markersize=3,
                    linewidth=1.8, alpha=0.85, label=label)
            print(f"  {label}: kurtosis range [{min(kurt_vals):.1f}, {max(kurt_vals):.1f}], "
                  f"skew range [{min(skew_vals):.3f}, {max(skew_vals):.3f}]")

    for ax, ylabel, title in [(ax1, "Kurtosis (Fisher)", "Kurtosis by Layer (0 = Gaussian)"),
                               (ax2, "Skewness", "Skewness by Layer (0 = symmetric)")]:
        ax.set_facecolor('#0c0c14')
        ax.set_title(title, fontsize=13, color='#c0b0e0', fontweight='bold')
        ax.set_xlabel("Layer", fontsize=10, color='#aaa')
        ax.set_ylabel(ylabel, fontsize=10, color='#aaa')
        ax.legend(fontsize=8, facecolor='#15152a', edgecolor='#333', labelcolor='#ccc')
        ax.tick_params(colors='#666', labelsize=8)
        ax.grid(True, alpha=0.15, color='#444')
        ax.axhline(y=0, color='#555', linestyle='--', linewidth=0.8, alpha=0.5)
        for spine in ax.spines.values():
            spine.set_color('#1a1a2e')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out1 = f"{OUT_DIR}/weight_distribution_stats.png"
    plt.savefig(out1, dpi=150, bbox_inches='tight', facecolor='#08080e')
    plt.close()
    print(f"Saved → {out1}")

    # --- Plot 2: Histograms for selected layers ---
    sample_layers = [0, 15, 35]
    fig2, axes = plt.subplots(len(sample_layers), len(layer_types),
                               figsize=(28, 3.5 * len(sample_layers)),
                               facecolor='#08080e')
    fig2.suptitle("Qwen3-4B · Weight Value Distributions",
                  fontsize=18, color='#d0c0f0', y=0.99, fontweight='bold')

    for row, layer_id in enumerate(sample_layers):
        for col, (type_name, label, color) in enumerate(layer_types):
            ax = axes[row][col]
            ax.set_facecolor('#0c0c14')
            name = f"blk.{layer_id}.{type_name}.weight"
            mat = get_dequantized_matrix(reader, name)
            if mat is None:
                continue
            flat = mat.flatten()
            ax.hist(flat, bins=200, color=color, alpha=0.7, density=True,
                   edgecolor='none')
            k = kurtosis(flat, fisher=True)
            ax.set_title(f"L{layer_id} {label}\nκ={k:.1f}", fontsize=8,
                        color='#c0b0e0')
            ax.tick_params(colors='#555', labelsize=6)
            ax.set_xlim(-0.15, 0.15)
            for spine in ax.spines.values():
                spine.set_color('#1a1a2e')

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out2 = f"{OUT_DIR}/weight_distribution_histograms.png"
    plt.savefig(out2, dpi=150, bbox_inches='tight', facecolor='#08080e')
    plt.close()
    print(f"Saved → {out2}")


if __name__ == "__main__":
    main()
