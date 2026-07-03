"""
Weight Evolution Animation — Qwen3-4B
Attention Q from L0→L35 in a shared PCA space, saved as GIF.
"""

import numpy as np
from gguf import GGUFReader
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import matplotlib
from scipy.stats import gaussian_kde
import imageio.v2 as imageio
import os, tempfile
matplotlib.use('Agg')

MODEL_PATH = "D:/blobs/sha256-3e4cb14174460404e7a233e531675303b2fbf7749c02f91864fe311ab6344e4f"
OUT_PATH = "D:/Notre Baignée's workshop/Senderos/static/weight_evolution_attn_q.gif"
SAMPLE_N = 1500

def get_matrix(reader, name, sample_n=SAMPLE_N):
    for t in reader.tensors:
        if t.name == name:
            flat = t.data.flatten().astype(np.float32)
            shape = tuple(t.shape)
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

            if mat.shape[0] > sample_n:
                idx = np.random.choice(mat.shape[0], sample_n, replace=False)
                mat = mat[idx]
            return mat
    return None

def main():
    print("Loading Qwen3-4B...")
    reader = GGUFReader(MODEL_PATH)

    available = {t.name for t in reader.tensors}
    num_layers = 0
    while f"blk.{num_layers}.attn_q.weight" in available:
        num_layers += 1
    print(f"  {num_layers} layers found")

    print("Extracting Attention Q from all layers...")
    matrices = []
    layer_ids = []
    for i in range(num_layers):
        name = f"blk.{i}.attn_q.weight"
        mat = get_matrix(reader, name)
        if mat is not None:
            matrices.append(mat)
            layer_ids.append(i)
            print(f"  L{i}: {mat.shape}")

    print("Building shared PCA space...")
    all_rows = np.vstack(matrices)
    print(f"  Total rows: {all_rows.shape}")
    pca = PCA(n_components=2)
    all_projected = pca.fit_transform(all_rows)
    var_exp = pca.explained_variance_ratio_
    print(f"  Variance explained: {var_exp[0]:.1%} + {var_exp[1]:.1%}")

    x_min, x_max = all_projected[:, 0].min(), all_projected[:, 0].max()
    y_min, y_max = all_projected[:, 1].min(), all_projected[:, 1].max()
    pad_x = (x_max - x_min) * 0.08
    pad_y = (y_max - y_min) * 0.08

    offset = 0
    layer_projections = []
    for mat in matrices:
        n = mat.shape[0]
        proj = all_projected[offset:offset+n]
        layer_projections.append(proj)
        offset += n

    print("Rendering frames...")
    tmpdir = tempfile.mkdtemp()
    frames = []

    for idx, (layer_id, proj) in enumerate(zip(layer_ids, layer_projections)):
        fig, ax = plt.subplots(figsize=(8, 8), facecolor='#08080e')
        ax.set_facecolor('#08080e')

        xy = proj.T
        try:
            kde = gaussian_kde(xy, bw_method=0.15)
            density = kde(xy)
        except Exception:
            density = np.ones(len(proj))

        order = density.argsort()
        x, y, d = proj[order, 0], proj[order, 1], density[order]

        ax.scatter(x, y, c=d, s=4, alpha=0.85, cmap='inferno', edgecolors='none')

        ax.set_xlim(x_min - pad_x, x_max + pad_x)
        ax.set_ylim(y_min - pad_y, y_max + pad_y)
        ax.set_aspect('equal')

        ax.set_title(f"Attention Q — Layer {layer_id}/{num_layers-1}",
                     fontsize=16, color='#d0c0f0', pad=12, fontweight='bold')

        progress = layer_id / (num_layers - 1)
        bar_y = y_min - pad_y * 0.3
        bar_w = (x_max - x_min + 2 * pad_x) * progress
        ax.barh(bar_y, bar_w, height=(y_max-y_min)*0.008,
                left=x_min - pad_x, color='#6b4c9a', alpha=0.6)

        ax.tick_params(colors='#333', labelsize=7)
        for spine in ax.spines.values():
            spine.set_color('#1a1a2e')

        fpath = os.path.join(tmpdir, f"frame_{idx:03d}.png")
        plt.savefig(fpath, dpi=120, bbox_inches='tight', facecolor='#08080e')
        plt.close()
        frames.append(fpath)
        print(f"  Frame {idx+1}/{len(layer_ids)}", end="\r")

    print("\nAssembling GIF...")
    images = [imageio.imread(f) for f in frames]
    last = images[-1]
    for _ in range(8):
        images.append(last)

    imageio.mimsave(OUT_PATH, images, duration=0.3, loop=0)
    print(f"Saved → {OUT_PATH}")

    for f in frames:
        os.remove(f)
    os.rmdir(tmpdir)

if __name__ == "__main__":
    np.random.seed(42)
    main()
