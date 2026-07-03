"""
Q4_K dequantization for GGUF models.
Block structure: 144 bytes per 256 values.
  - d: float16 (2 bytes) — super-block scale
  - dmin: float16 (2 bytes) — super-block minimum
  - scales: uint8[12] — sub-block scales and mins
  - qs: uint8[128] — 4-bit quantized values (2 per byte)
"""

import numpy as np
from gguf import GGUFReader

QK_K = 256
BLOCK_SIZE_Q4_K = 144

def dequantize_q4_k_block(block_bytes):
    """Dequantize one Q4_K block (144 bytes → 256 float32 values)."""
    d = np.frombuffer(block_bytes[0:2], dtype=np.float16).astype(np.float32)[0]
    dmin = np.frombuffer(block_bytes[2:4], dtype=np.float16).astype(np.float32)[0]
    scales_raw = np.frombuffer(block_bytes[4:16], dtype=np.uint8)
    qs = np.frombuffer(block_bytes[16:144], dtype=np.uint8)

    # Decode sub-block scales and mins (8 sub-blocks)
    sc = np.zeros(8, dtype=np.float32)
    m = np.zeros(8, dtype=np.float32)

    for j in range(4):
        sc[j] = (scales_raw[j] & 63)
        sc[j + 4] = ((scales_raw[j + 4] & 0xF) | ((scales_raw[j] >> 6) << 4))
        m[j] = (scales_raw[j + 4] >> 4) | ((scales_raw[j + 8] & 0xF) << 4)
        m[j + 4] = (scales_raw[j + 8] >> 4) | ((scales_raw[j] & 0xC0) >> 2)

    # Wait, the above is wrong for the min decoding. Let me use the correct layout.
    # Actually, for Q4_K the scales encoding is:
    # For j < 4:
    #   sc[j] = scales_raw[j] & 0x3F
    #   m[j]  = scales_raw[j+4] & 0x3F
    # For j >= 4:
    #   sc[j] = (scales_raw[j+4] & 0xF) | ((scales_raw[j-4] >> 6) << 4)
    #   m[j]  = (scales_raw[j+4] >> 4)  | ((scales_raw[j]   >> 6) << 4)
    # But this doesn't match the 12-byte layout well. Let me use simpler approach.

    # Reset and use the standard llama.cpp dequant logic
    sc = np.zeros(8, dtype=np.float32)
    m = np.zeros(8, dtype=np.float32)

    # Lower 6 bits of first 8 bytes give scales[0..3] and mins[0..3]
    for j in range(4):
        sc[j] = float(scales_raw[j] & 0x3F)
    for j in range(4):
        m[j] = float(scales_raw[j + 4] & 0x3F)

    # Upper bits and remaining bytes give scales[4..7] and mins[4..7]
    for j in range(4):
        upper_sc = (scales_raw[j] >> 6) & 0x3
        lower_sc = scales_raw[j + 8] & 0xF
        sc[j + 4] = float(lower_sc | (upper_sc << 4))

        upper_m = (scales_raw[j + 4] >> 6) & 0x3
        lower_m = (scales_raw[j + 8] >> 4) & 0xF
        m[j + 4] = float(lower_m | (upper_m << 4))

    result = np.zeros(QK_K, dtype=np.float32)

    for j in range(8):
        # Each sub-block has 32 values
        d_sc = d * sc[j]
        d_m = dmin * m[j]
        base = j * 32

        for l in range(32):
            qi = qs[j * 16 + l // 2]
            if l % 2 == 0:
                q = qi & 0xF
            else:
                q = (qi >> 4) & 0xF
            result[base + l] = d_sc * q - d_m

    return result


def dequantize_q4_k_fast(data_bytes, n_elements):
    """Vectorized Q4_K dequantization."""
    n_blocks = n_elements // QK_K
    raw = np.frombuffer(data_bytes, dtype=np.uint8).reshape(n_blocks, BLOCK_SIZE_Q4_K)

    # Extract fields
    d = np.frombuffer(raw[:, 0:2].tobytes(), dtype=np.float16).reshape(n_blocks).astype(np.float32)
    dmin = np.frombuffer(raw[:, 2:4].tobytes(), dtype=np.float16).reshape(n_blocks).astype(np.float32)
    scales_raw = raw[:, 4:16]  # (n_blocks, 12)
    qs = raw[:, 16:144]  # (n_blocks, 128)

    # Decode scales and mins for 8 sub-blocks
    sc = np.zeros((n_blocks, 8), dtype=np.float32)
    mi = np.zeros((n_blocks, 8), dtype=np.float32)

    for j in range(4):
        sc[:, j] = (scales_raw[:, j] & 0x3F).astype(np.float32)
        mi[:, j] = (scales_raw[:, j + 4] & 0x3F).astype(np.float32)

        upper_sc = ((scales_raw[:, j] >> 6) & 0x3).astype(np.float32)
        lower_sc = (scales_raw[:, j + 8] & 0xF).astype(np.float32)
        sc[:, j + 4] = lower_sc + upper_sc * 16

        upper_m = ((scales_raw[:, j + 4] >> 6) & 0x3).astype(np.float32)
        lower_m = ((scales_raw[:, j + 8] >> 4) & 0xF).astype(np.float32)
        mi[:, j + 4] = lower_m + upper_m * 16

    # Unpack 4-bit values
    qs_lo = (qs & 0xF).astype(np.float32)  # (n_blocks, 128) — even indices
    qs_hi = ((qs >> 4) & 0xF).astype(np.float32)  # (n_blocks, 128) — odd indices

    # Interleave: for each byte, lo comes first, hi comes second
    q_full = np.zeros((n_blocks, 256), dtype=np.float32)
    q_full[:, 0::2] = qs_lo
    q_full[:, 1::2] = qs_hi

    # Apply scales and mins
    result = np.zeros((n_blocks, 256), dtype=np.float32)
    for j in range(8):
        start = j * 32
        end = start + 32
        d_sc = (d * sc[:, j])[:, None]  # (n_blocks, 1)
        d_m = (dmin * mi[:, j])[:, None]
        result[:, start:end] = d_sc * q_full[:, start:end] - d_m

    return result.flatten()


def dequantize_q6_k_fast(data_bytes, n_elements):
    """Q6_K dequantization — 210 bytes per 256 values."""
    QK_K = 256
    BLOCK_SIZE = 210
    n_blocks = n_elements // QK_K
    raw = np.frombuffer(data_bytes, dtype=np.uint8).reshape(n_blocks, BLOCK_SIZE)

    ql = raw[:, 0:128]    # low 4 bits
    qh = raw[:, 128:192]  # high 2 bits
    sc = raw[:, 192:208].view(np.int8).astype(np.float32)  # scales (int8)
    d = np.frombuffer(raw[:, 208:210].tobytes(), dtype=np.float16).reshape(n_blocks).astype(np.float32)

    result = np.zeros((n_blocks, 256), dtype=np.float32)

    for j in range(256):
        block_j = j // 16
        ql_idx = j // 2
        ql_byte = ql[:, ql_idx]
        if j % 2 == 0:
            q_lo = ql_byte & 0xF
        else:
            q_lo = (ql_byte >> 4) & 0xF

        qh_idx = j // 4
        qh_shift = (j % 4) * 2
        q_hi = (qh[:, qh_idx] >> qh_shift) & 0x3

        q = ((q_lo | (q_hi << 4)).astype(np.int8) - 32).astype(np.float32)
        result[:, j] = d * sc[:, block_j] * q

    return result.flatten()


def get_dequantized_matrix(reader, name):
    """Get a properly dequantized weight matrix."""
    for t in reader.tensors:
        if t.name == name:
            shape = tuple(t.shape)
            n_elements = int(np.prod(shape))
            raw_bytes = t.data.tobytes()

            if t.tensor_type == 0:  # F32
                arr = np.frombuffer(raw_bytes, dtype=np.float32)
            elif t.tensor_type == 1:  # F16
                arr = np.frombuffer(raw_bytes, dtype=np.float16).astype(np.float32)
            elif t.tensor_type == 12:  # Q4_K
                arr = dequantize_q4_k_fast(raw_bytes, n_elements)
            elif t.tensor_type == 14:  # Q6_K
                arr = dequantize_q6_k_fast(raw_bytes, n_elements)
            else:
                print(f"  Unsupported quant type {t.tensor_type} for {name}")
                return None

            if len(shape) == 2:
                return arr[:n_elements].reshape(shape[0], shape[1])
            return arr[:n_elements]
    return None


if __name__ == "__main__":
    print("Testing dequantization...")
    reader = GGUFReader("D:/blobs/sha256-3e4cb14174460404e7a233e531675303b2fbf7749c02f91864fe311ab6344e4f")

    name = "blk.0.attn_q.weight"
    mat = get_dequantized_matrix(reader, name)
    if mat is not None:
        print(f"{name}: shape={mat.shape}, range=[{mat.min():.4f}, {mat.max():.4f}], mean={mat.mean():.6f}, std={mat.std():.4f}")
    else:
        print("Failed")

    name2 = "blk.0.attn_k_norm.weight"
    mat2 = get_dequantized_matrix(reader, name2)
    if mat2 is not None:
        print(f"{name2}: shape={mat2.shape}, range=[{mat2.min():.4f}, {mat2.max():.4f}]")
