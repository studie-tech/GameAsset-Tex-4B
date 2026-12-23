"""Supporting Triton kernels for fused QKV RMSNorm+RoPE, gated residual adds, and INT8-QK SageSLA."""
import torch
import triton
import triton.language as tl


@triton.jit
def _gated_add2_kernel(X, A, B, Gate, N, D: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_d = tl.program_id(1)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rd = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (rn[:, None] < N) & (rd[None, :] < D)
    off = rn[:, None] * D + rd[None, :]
    x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(A + off, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B + off, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(Gate + rd[None, :], mask=rd[None, :] < D, other=0.0).to(tl.float32)
    tl.store(X + off, (x + g * (a + b)).to(tl.bfloat16), mask=mask)


def fused_gated_add2_(x, a, b, gate):
    n, d = x.shape[1], x.shape[2]
    _gated_add2_kernel[(triton.cdiv(n, 32), triton.cdiv(d, 128))](
        x, a, b, gate.reshape(-1), n, D=d, BLOCK_N=32, BLOCK_D=128, num_warps=4,
    )


@triton.jit
def _gated_add1_kernel(X, A, Gate, N, D: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_d = tl.program_id(1)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rd = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (rn[:, None] < N) & (rd[None, :] < D)
    off = rn[:, None] * D + rd[None, :]
    x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(A + off, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(Gate + rd[None, :], mask=rd[None, :] < D, other=0.0).to(tl.float32)
    tl.store(X + off, (x + g * a).to(tl.bfloat16), mask=mask)


def fused_gated_add1_(x, a, gate):
    n, d = x.shape[1], x.shape[2]
    _gated_add1_kernel[(triton.cdiv(n, 32), triton.cdiv(d, 128))](
        x, a, gate.reshape(-1), n, D=d, BLOCK_N=32, BLOCK_D=128, num_warps=4,
    )


@triton.jit
def _quant_pool_int8_blk(X, XQ, XS, XM, L: tl.constexpr, D: tl.constexpr, BLK: tl.constexpr):
    idx_l = tl.program_id(0).to(tl.int64)
    idx_bh = tl.program_id(1).to(tl.int64)
    offs_l = idx_l * BLK + tl.arange(0, BLK)
    offs_d = tl.arange(0, D)
    mask = offs_l[:, None] < L
    base = idx_bh * L * D
    x = tl.load(X + base + offs_l[:, None] * D + offs_d[None, :], mask=mask, other=0.0).to(tl.float32)
    nx = tl.minimum(BLK, L - idx_l * BLK)
    xm = tl.sum(x, axis=0) / nx
    n_blks = (L + BLK - 1) // BLK
    tl.store(XM + (idx_bh * n_blks + idx_l) * D + offs_d, xm.to(XM.dtype.element_ty))
    amax = tl.max(tl.abs(x))
    scale = tl.maximum(amax / 127.0, 1e-8)
    xq = tl.extra.cuda.libdevice.rint(x / scale).to(tl.int8)
    tl.store(XQ + base + offs_l[:, None] * D + offs_d[None, :], xq, mask=mask)
    tl.store(XS + idx_bh * n_blks + idx_l, scale)


@triton.jit
def _quant_pool_k_smooth_blk(K, KQ, KS, KM, KMEAN, L: tl.constexpr, D: tl.constexpr, BLK: tl.constexpr):
    idx_l = tl.program_id(0).to(tl.int64)
    idx_bh = tl.program_id(1).to(tl.int64)
    offs_l = idx_l * BLK + tl.arange(0, BLK)
    offs_d = tl.arange(0, D)
    mask = offs_l[:, None] < L
    base = idx_bh * L * D
    k = tl.load(K + base + offs_l[:, None] * D + offs_d[None, :], mask=mask, other=0.0).to(tl.float32)
    mean = tl.load(KMEAN + idx_bh * D + offs_d).to(tl.float32)
    kc = tl.where(mask, k - mean[None, :], 0.0)
    nx = tl.minimum(BLK, L - idx_l * BLK)
    km = tl.sum(kc, axis=0) / nx
    n_blks = (L + BLK - 1) // BLK
    tl.store(KM + (idx_bh * n_blks + idx_l) * D + offs_d, km.to(KM.dtype.element_ty))
    amax = tl.max(tl.abs(kc))
    scale = tl.maximum(amax / 127.0, 1e-8)
    kq = tl.extra.cuda.libdevice.rint(kc / scale).to(tl.int8)
    tl.store(KQ + base + offs_l[:, None] * D + offs_d[None, :], kq, mask=mask)
    tl.store(KS + idx_bh * n_blks + idx_l, scale)


@triton.jit
def _sagesla_int8_bf16_fwd(
    Q, K, V, QS, KS, qk_scale: tl.constexpr, topk: tl.constexpr, LUT, OS,
    L: tl.constexpr, M_BLOCKS: tl.constexpr, N_BLOCKS: tl.constexpr, D: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    idx_m = tl.program_id(0).to(tl.int64)
    idx_bh = tl.program_id(1).to(tl.int64)
    qkv_offset = idx_bh * L * D
    lut_offset = (idx_bh * M_BLOCKS + idx_m) * topk
    offs_m = idx_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    Q_ptrs = Q + qkv_offset + offs_m[:, None] * D + offs_d[None, :]
    K_ptrs = K + qkv_offset + offs_n[None, :] * D + offs_d[:, None]
    V_ptrs = V + qkv_offset + offs_n[:, None] * D + offs_d[None, :]
    OS_ptrs = OS + qkv_offset + offs_m[:, None] * D + offs_d[None, :]
    LUT_ptr = LUT + lut_offset
    KS_ptr = KS + idx_bh * N_BLOCKS
    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    o_s = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    q = tl.load(Q_ptrs, mask=offs_m[:, None] < L, other=0)
    qs = tl.load(QS + idx_bh * M_BLOCKS + idx_m) * (qk_scale * 1.4426950408889634)
    for block_idx in tl.range(topk):
        idx_n = tl.load(LUT_ptr + block_idx).to(tl.int64)
        n_mask = offs_n < L - idx_n * BLOCK_N
        k = tl.load(K_ptrs + idx_n * BLOCK_N * D, mask=n_mask[None, :], other=0)
        ks = tl.load(KS_ptr + idx_n)
        qk = tl.dot(q, k).to(tl.float32) * (qs * ks)
        qk = tl.where(n_mask[None, :], qk, float("-inf"))
        v = tl.load(V_ptrs + idx_n * BLOCK_N * D, mask=n_mask[:, None], other=0.0)
        local_m = tl.max(qk, 1)
        new_m = tl.maximum(m_i, local_m)
        p = tl.math.exp2(qk - new_m[:, None])
        l_ij = tl.sum(p, 1)
        alpha = tl.math.exp2(m_i - new_m)
        o_s = o_s * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + l_ij
        m_i = new_m
    o_s = o_s / l_i[:, None]
    tl.store(OS_ptrs, o_s.to(OS.type.element_ty), mask=offs_m[:, None] < L)


@triton.jit
def _fused_qkv_rms_rope_chunk_kernel(
    OUT_L1, PE, QS, KS, Q, K, V,
    N_CHUNK, N_OUT, OUT_OFF, PE_OFF, STRIDE_L1,
    H: tl.constexpr, D: tl.constexpr, eps: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = rn < N_CHUNK
    half: tl.constexpr = D // 2
    rh = tl.arange(0, half)
    d_even = 2 * rh
    d_odd = 2 * rh + 1
    HS: tl.constexpr = H * D

    pe_idx = PE_OFF + rn[:, None]
    pe_base = pe_idx * (half * 4) + rh[None, :] * 4
    cos_v = tl.load(PE + pe_base + 0, mask=mask_n[:, None], other=1.0).to(tl.float32)
    msin_v = tl.load(PE + pe_base + 1, mask=mask_n[:, None], other=0.0).to(tl.float32)
    sin_v = tl.load(PE + pe_base + 2, mask=mask_n[:, None], other=0.0).to(tl.float32)
    cos2_v = tl.load(PE + pe_base + 3, mask=mask_n[:, None], other=1.0).to(tl.float32)

    in_row = rn[:, None] * STRIDE_L1 + pid_h * D
    out_row = (pid_h * N_OUT + (OUT_OFF + rn[:, None])) * D

    qe = tl.load(OUT_L1 + in_row + d_even[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
    qo = tl.load(OUT_L1 + in_row + d_odd[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
    qrstd = tl.rsqrt((tl.sum(qe * qe + qo * qo, axis=1)) / D + eps)
    qse = tl.load(QS + d_even).to(tl.float32)
    qso = tl.load(QS + d_odd).to(tl.float32)
    qe = qe * qrstd[:, None] * qse[None, :]
    qo = qo * qrstd[:, None] * qso[None, :]
    tl.store(Q + out_row + d_even[None, :], (qe * cos_v + qo * msin_v).to(tl.bfloat16), mask=mask_n[:, None])
    tl.store(Q + out_row + d_odd[None, :], (qe * sin_v + qo * cos2_v).to(tl.bfloat16), mask=mask_n[:, None])

    ke = tl.load(OUT_L1 + in_row + HS + d_even[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
    ko = tl.load(OUT_L1 + in_row + HS + d_odd[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
    krstd = tl.rsqrt((tl.sum(ke * ke + ko * ko, axis=1)) / D + eps)
    kse = tl.load(KS + d_even).to(tl.float32)
    kso = tl.load(KS + d_odd).to(tl.float32)
    ke = ke * krstd[:, None] * kse[None, :]
    ko = ko * krstd[:, None] * kso[None, :]
    tl.store(K + out_row + d_even[None, :], (ke * cos_v + ko * msin_v).to(tl.bfloat16), mask=mask_n[:, None])
    tl.store(K + out_row + d_odd[None, :], (ke * sin_v + ko * cos2_v).to(tl.bfloat16), mask=mask_n[:, None])

    rd = tl.arange(0, D)
    vv = tl.load(OUT_L1 + in_row + 2 * HS + rd[None, :], mask=mask_n[:, None], other=0.0)
    tl.store(V + out_row + rd[None, :], vv, mask=mask_n[:, None])


@triton.jit
def _sagesla_dual_fwd(
    Q, KA, VA, KR, VR, QS, KSA, KSR, sm_scale, topk_cnt, LUT, Out,
    L_Q, L_A, L_R, M_BLKS, N_BLKS_A, N_BLKS_R,
    D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_bh = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)

    q_ptrs = Q + pid_bh * (L_Q * D) + offs_m[:, None] * D + offs_d[None, :]
    q = tl.load(q_ptrs, mask=offs_m[:, None] < L_Q, other=0)
    qs = tl.load(QS + pid_bh * M_BLKS + pid_m) * sm_scale * 1.4426950408889634

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

    lut_base = LUT + (pid_bh * M_BLKS + pid_m) * topk_cnt
    ka_base = KA + pid_bh * (L_A * D)
    va_base = VA + pid_bh * (L_A * D)
    kr_base = KR + pid_bh * (L_R * D)
    vr_base = VR + pid_bh * (L_R * D)
    ksa_base = KSA + pid_bh * N_BLKS_A
    ksr_base = KSR + pid_bh * N_BLKS_R

    for idx in range(0, topk_cnt):
        nb = tl.load(lut_base + idx).to(tl.int64)
        if nb < N_BLKS_A:
            kn = nb * BLOCK_N + offs_n
            k_mask = kn < L_A
            k = tl.load(ka_base + kn[None, :] * D + offs_d[:, None], mask=k_mask[None, :], other=0)
            qk = tl.dot(q, k).to(tl.float32) * (qs * tl.load(ksa_base + nb))
            qk = tl.where(k_mask[None, :], qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(va_base + kn[:, None] * D + offs_d[None, :], mask=k_mask[:, None], other=0)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_ij
        else:
            nr = nb - N_BLKS_A
            kn = nr * BLOCK_N + offs_n
            k_mask = kn < L_R
            k = tl.load(kr_base + kn[None, :] * D + offs_d[:, None], mask=k_mask[None, :], other=0)
            qk = tl.dot(q, k).to(tl.float32) * (qs * tl.load(ksr_base + nr))
            qk = tl.where(k_mask[None, :], qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(vr_base + kn[:, None] * D + offs_d[None, :], mask=k_mask[:, None], other=0)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_ij

    out = (acc / l_i[:, None]).to(tl.bfloat16)
    o_ptrs = Out + pid_bh * (L_Q * D) + offs_m[:, None] * D + offs_d[None, :]
    tl.store(o_ptrs, out, mask=offs_m[:, None] < L_Q)


def _quant_k_for_refkv(k, kmean):
    b, h, lk, d = k.shape
    blkk = 64
    n_blks = (lk + blkk - 1) // blkk
    kq = torch.empty_like(k, dtype=torch.int8)
    ks = torch.empty((b, h, n_blks), device=k.device, dtype=torch.float32)
    km = torch.empty((b, h, n_blks, d), device=k.device, dtype=k.dtype)
    _quant_pool_k_smooth_blk[(n_blks, b * h)](k, kq, ks, km, kmean, lk, d, blkk, num_warps=4)
    return kq, ks, km
