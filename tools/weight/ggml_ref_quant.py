#!/usr/bin/env python3
"""ggml reference quantizers (no importance matrix) in numpy float32, for the Python model converters.

  quant_q5_1(x)  x float32 [rows, K], K % 32 == 0  -> bytes   (ggml quantize_row_q5_1_ref)
  quant_q4_k(x)  x float32 [rows, K], K % 256 == 0 -> bytes   (ggml quantize_row_q4_K_ref, make_qkx2_quants)
  dequant_q5_1 / dequant_q4_k                                    (ggml dequantize_row_*)

The algorithms are ggml's reference ones, vectorised over blocks. Rounding is RNE like ggml's nearest_int for the
scale search and truncation of (x + 0.5) for Q5_1, as in ggml. Sums are numpy reductions, so a block whose choice sits
on a float tie may pick another (equally valid) encoding than the C code: the bytes are a valid Q4_K / Q5_1 stream,
they are not claimed byte-identical to ggml. Stdlib + numpy.
"""
import numpy as np

QK_K = 256


def _rint(x):
    return np.rint(x.astype(np.float32)).astype(np.int32)


# ----------------------------------------------------------------------------- Q5_1
def quant_q5_1(x):
    rows, k = x.shape
    b = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 32)
    mn, mx = b.min(1), b.max(1)
    d = (mx - mn) / np.float32(31)
    with np.errstate(divide="ignore"):
        idv = np.where(d != 0, np.float32(1) / d, np.float32(0)).astype(np.float32)
    q = ((b - mn[:, None]) * idv[:, None] + np.float32(0.5)).astype(np.uint8)  # (uint8_t)(x + 0.5f)
    lo, hi = q[:, :16], q[:, 16:]
    qs = (lo & 0x0F) | ((hi & 0x0F) << 4)
    bits = np.concatenate([(lo >> 4) & 1, (hi >> 4) & 1], axis=1).astype(np.uint32)
    qh = (bits << np.arange(32, dtype=np.uint32)[None, :]).sum(1).astype(np.uint32)
    out = np.empty((b.shape[0], 24), dtype=np.uint8)
    out[:, 0:2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:4] = mn.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 4:8] = qh.view(np.uint8).reshape(-1, 4)
    out[:, 8:] = qs
    return out.tobytes()


def dequant_q5_1(raw, rows, k):
    b = np.frombuffer(raw, np.uint8).reshape(-1, 24)
    d = b[:, 0:2].copy().view(np.float16).astype(np.float32)
    m = b[:, 2:4].copy().view(np.float16).astype(np.float32)
    qh = b[:, 4:8].copy().view(np.uint32)
    qs = b[:, 8:]
    hb = ((qh >> np.arange(32, dtype=np.uint32)[None, :]) & 1).astype(np.uint8)
    q = np.concatenate([(qs & 0x0F) | (hb[:, :16] << 4), (qs >> 4) | (hb[:, 16:] << 4)], axis=1)
    return (q.astype(np.float32) * d + m).reshape(rows, k)


# ----------------------------------------------------------------------------- Q4_K
def _make_qkx2(X, W, nmax=15, rmin=-1.0, rdelta=0.1, nstep=20):
    """ggml make_qkx2_quants over rows of X [B, 32] with weights W: returns (scale, the_min, L)."""
    f = np.float32
    mn = np.minimum(X.min(1), f(0))
    mx = X.max(1)
    flat = mx == mn
    sum_w = W.sum(1)
    sum_x = (W * X).sum(1)
    rng = np.where(flat, f(1), mx - mn).astype(f)
    iscale = f(nmax) / rng
    scale = (f(1) / iscale).astype(f)
    L = np.clip(_rint(iscale[:, None] * (X - mn[:, None])), 0, nmax)
    best = (W * (scale[:, None] * L + mn[:, None] - X) ** 2).sum(1)
    for step in range(nstep + 1):
        isc = (f(rmin) + f(rdelta) * f(step) + f(nmax)) / rng
        La = np.clip(_rint(isc[:, None] * (X - mn[:, None])), 0, nmax).astype(f)
        sl, sl2, sxl = (W * La).sum(1), (W * La * La).sum(1), (W * La * X).sum(1)
        D = sum_w * sl2 - sl * sl
        ok = D > 0
        Ds = np.where(ok, D, f(1))
        ts = (sum_w * sxl - sum_x * sl) / Ds
        tm = (sl2 * sum_x - sl * sxl) / Ds
        pos = tm > 0
        tm = np.where(pos, f(0), tm)
        ts = np.where(pos, sxl / np.where(sl2 > 0, sl2, f(1)), ts)
        mad = (W * (ts[:, None] * La + tm[:, None] - X) ** 2).sum(1)
        upd = ok & (mad < best)
        L = np.where(upd[:, None], La.astype(np.int32), L)
        best = np.where(upd, mad, best)
        scale = np.where(upd, ts, scale).astype(f)
        mn = np.where(upd, tm, mn).astype(f)
    scale = np.where(flat, f(0), scale)
    L = np.where(flat[:, None], 0, L)
    return scale, -mn, L


def quant_q4_k(x):
    rows, k = x.shape
    if k % QK_K:
        raise ValueError("Q4_K needs K % 256 == 0")
    xb = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 8, 32)  # [blocks, sub, 32]
    nb = xb.shape[0]
    X = xb.reshape(-1, 32)
    av = np.sqrt((X * X).sum(1) / np.float32(32))
    W = av[:, None] + np.abs(X)
    sc, mins, _ = _make_qkx2(X, W)
    sc, mins = sc.reshape(nb, 8), mins.reshape(nb, 8)
    max_scale, max_min = sc.max(1), mins.max(1)
    with np.errstate(divide="ignore"):
        inv_s = np.where(max_scale > 0, np.float32(63) / max_scale, 0).astype(np.float32)
        inv_m = np.where(max_min > 0, np.float32(63) / max_min, 0).astype(np.float32)
    ls = np.minimum(63, _rint(inv_s[:, None] * sc)).astype(np.uint8)
    lm = np.minimum(63, _rint(inv_m[:, None] * mins)).astype(np.uint8)
    scales = np.zeros((nb, 12), dtype=np.uint8)
    scales[:, 0:4] = ls[:, 0:4]
    scales[:, 4:8] = lm[:, 0:4]
    scales[:, 8:12] = (ls[:, 4:8] & 0x0F) | ((lm[:, 4:8] & 0x0F) << 4)
    scales[:, 0:4] |= (ls[:, 4:8] >> 4) << 6
    scales[:, 4:8] |= (lm[:, 4:8] >> 4) << 6
    d16 = (max_scale / np.float32(63)).astype(np.float16)
    m16 = (max_min / np.float32(63)).astype(np.float16)
    d_sub = d16.astype(np.float32)[:, None] * ls.astype(np.float32)
    m_sub = m16.astype(np.float32)[:, None] * lm.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        Lq = _rint((xb + m_sub[:, :, None]) / np.where(d_sub == 0, 1, d_sub)[:, :, None])
    Lq = np.where((d_sub == 0)[:, :, None], 0, np.clip(Lq, 0, 15)).astype(np.uint8)
    Lq = Lq.reshape(nb, 4, 2, 32)  # 64-value groups: low nibble = first 32, high = second 32
    qs = (Lq[:, :, 0, :] | (Lq[:, :, 1, :] << 4)).reshape(nb, 128)
    out = np.empty((nb, 144), dtype=np.uint8)
    out[:, 0:2] = d16.view(np.uint8).reshape(-1, 2)
    out[:, 2:4] = m16.view(np.uint8).reshape(-1, 2)
    out[:, 4:16] = scales
    out[:, 16:] = qs
    return out.tobytes()


def dequant_q4_k(raw, rows, k):
    b = np.frombuffer(raw, np.uint8).reshape(-1, 144)
    nb = b.shape[0]
    d = b[:, 0:2].copy().view(np.float16).astype(np.float32)
    m = b[:, 2:4].copy().view(np.float16).astype(np.float32)
    s = b[:, 4:16].astype(np.uint16)
    sc = np.empty((nb, 8), np.float32)
    mn = np.empty((nb, 8), np.float32)
    sc[:, 0:4], mn[:, 0:4] = s[:, 0:4] & 63, s[:, 4:8] & 63
    sc[:, 4:8] = (s[:, 8:12] & 0x0F) | ((s[:, 0:4] >> 6) << 4)
    mn[:, 4:8] = (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)
    qs = b[:, 16:].reshape(nb, 4, 32)
    q = np.stack([qs & 0x0F, qs >> 4], axis=2).reshape(nb, 8, 32).astype(np.float32)
    return (q * (d * sc)[:, :, None] - (m * mn)[:, :, None]).reshape(rows, k)
