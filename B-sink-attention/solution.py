import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _sink_stats(q, S, g, D: tl.constexpr, SCALE: tl.constexpr):
    r = tl.arange(0, 16)
    x = tl.arange(0, D)
    sk = tl.load(
        S + (g * 8 + r[:, None]) * D + x[None, :],
        r[:, None] < 8, 0,
    )
    scores = tl.dot(q, tl.trans(sk)) * SCALE
    scores = tl.where(r[None, :] < 8, scores, -float("inf"))
    peak = tl.max(scores, 1)
    den = tl.sum(tl.exp2(scores - peak[:, None]), 1)
    return peak, den


@triton.jit
def _kv_loop(q, KD, VD, acc, den, peak, ks, g, end, lo, hi,
             D: tl.constexpr, N: tl.constexpr, SCALE: tl.constexpr,
             MASKED: tl.constexpr, SAFE_EMPTY: tl.constexpr,
             PIPE_STAGES: tl.constexpr):
    col = tl.arange(0, N)
    for j in tl.range(lo, hi, num_stages=PIPE_STAGES):
        k = KD.load([ks + j * N, g * D])
        qk = tl.dot(q, tl.trans(k))
        if MASKED:
            scores = qk * SCALE
            scores = tl.where(
                (j * N + col[None, :]) < end[:, None],
                scores, -float("inf"),
            )
            new_peak = tl.maximum(peak, tl.max(scores, 1))
            if SAFE_EMPTY:
                base = tl.where(new_peak == -float("inf"), 0.0, new_peak)
            else:
                base = new_peak
            weights = tl.exp2(scores - base[:, None])
        else:
            # Positive SCALE lets us scale only the row maximum here.
            new_peak = tl.maximum(peak, tl.max(qk, 1) * SCALE)
            base = new_peak
            weights = tl.exp2(qk * SCALE - base[:, None])
        correction = tl.exp2(peak - base)
        block_den = tl.sum(weights, 1)
        acc = acc * correction[:, None]
        v = VD.load([ks + j * N, g * D])
        acc = tl.dot(weights.to(tl.bfloat16), v, acc)
        den = den * correction + block_den
        peak = new_peak
    return acc, den, peak


@triton.jit
def _attention_fwd(QD, KD, VD, OD, S, CQ, CK, O, L, TQ,
                   H: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                   M: tl.constexpr, N: tl.constexpr, PACK: tl.constexpr,
                   POST_SINK: tl.constexpr, TMA_OUT: tl.constexpr,
                   SCALE: tl.constexpr, PIPE_STAGES: tl.constexpr):
    b = tl.program_id(2)
    qs = tl.load(CQ + b)
    qlen = tl.load(CQ + b + 1) - qs
    first = tl.program_id(0) * (M // PACK)
    if first < qlen:
        ks = tl.load(CK + b)
        klen = tl.load(CK + b + 1) - ks
        h0 = tl.program_id(1) * PACK
        g = h0 // (H // G)
        r = tl.arange(0, M)
        row = first + r // PACK
        h = h0 + r % PACK
        live = row < qlen
        q = QD.load([qs + first, h0 * D]).reshape((M, D))

        if POST_SINK:
            # SAFE_EMPTY below keeps all-masked ordinary rows at (0, 0, -inf).
            peak = tl.full((M,), -float("inf"), tl.float32)
            den = tl.full((M,), 0.0, tl.float32)
        else:
            peak, den = _sink_stats(q, S, g, D, SCALE)
        acc = tl.full((M, D), 0.0, tl.float32)

        shift = klen - qlen
        end = tl.maximum(0, tl.minimum(klen, row + shift + 1))
        full = tl.maximum(0, tl.minimum(klen, first + shift + 1)) // N
        last = tl.maximum(0, tl.minimum(klen, first + M // PACK + shift))
        blocks = tl.cdiv(last, N)

        acc, den, peak = _kv_loop(
            q, KD, VD, acc, den, peak, ks, g, end, 0, full,
            D, N, SCALE, False, False, PIPE_STAGES,
        )
        acc, den, peak = _kv_loop(
            q, KD, VD, acc, den, peak, ks, g, end, full, blocks,
            D, N, SCALE, True, POST_SINK, 1,
        )

        if POST_SINK:
            sink_peak, sink_den = _sink_stats(q, S, g, D, SCALE)
            merged_peak = tl.maximum(peak, sink_peak)
            normal_scale = tl.exp2(peak - merged_peak)
            sink_scale = tl.exp2(sink_peak - merged_peak)
            den = den * normal_scale + sink_den * sink_scale
            acc = acc * normal_scale[:, None]
            peak = merged_peak

        result = (acc / den[:, None]).to(tl.bfloat16)
        if TMA_OUT:
            # Used only for one sequence: global bounds also give sequence bounds.
            OD.store([qs + first, h0 * D], result.reshape((M // PACK, D * PACK)))
        else:
            x = tl.arange(0, D)
            qrow = (qs + row) * H + h
            tl.store(O + qrow[:, None] * D + x[None, :], result, live[:, None])
        logz = (peak + tl.log2(den)) * 0.6931471805599453
        tl.store(L + h * TQ + qs + row, logz, live)


@triton.jit
def _sink_only(Q, S, CQ, O, L, TQ,
               H: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
               M: tl.constexpr, SCALE: tl.constexpr):
    b = tl.program_id(2)
    h = tl.program_id(1)
    qs = tl.load(CQ + b)
    qlen = tl.load(CQ + b + 1) - qs
    first = tl.program_id(0) * M
    if first < qlen:
        row = first + tl.arange(0, M)
        x = tl.arange(0, D)
        offsets = ((qs + row[:, None]) * H + h) * D + x[None, :]
        q = tl.load(Q + offsets, row[:, None] < qlen, 0)
        peak, den = _sink_stats(q, S, h // (H // G), D, SCALE)
        tl.store(O + offsets, 0.0, row[:, None] < qlen)
        tl.store(L + h * TQ + qs + row,
                 (peak + tl.log2(den)) * 0.6931471805599453,
                 row < qlen)


@triton.jit
def _update(q, k, v, acc, den, peak, row, end, n, scale: tl.constexpr,
            masked: tl.constexpr):
    scores = tl.dot(q, tl.trans(k)) * scale
    if masked:
        scores = tl.where(n[None, :] < end[:, None], scores, -float("inf"))
    new_peak = tl.maximum(peak, tl.max(scores, 1))
    correction = tl.exp2(peak - new_peak)
    weights = tl.exp2(scores - new_peak[:, None])
    acc = tl.dot(weights.to(tl.bfloat16), v, acc * correction[:, None])
    den = den * correction + tl.sum(weights, 1)
    return acc, den, new_peak


@triton.jit
def _attention(Q, KD, VD, S, CQ, CK, O, L, TQ, H: tl.constexpr, G: tl.constexpr,
               D: tl.constexpr, M: tl.constexpr, N: tl.constexpr,
               GROUPED: tl.constexpr, SLOTS: tl.constexpr, SCALE: tl.constexpr):
    b = tl.program_id(2)
    qs = tl.load(CQ + b)
    qlen = tl.load(CQ + b + 1) - qs
    first = tl.program_id(0) * (M // SLOTS)
    if first < qlen:
        ks = tl.load(CK + b)
        klen = tl.load(CK + b + 1) - ks
        r = tl.arange(0, M)
        col = tl.arange(0, N)
        chan = tl.arange(0, D)
        s = tl.arange(0, 16)
        if GROUPED:
            g = tl.program_id(1)
            row = first + r // SLOTS
            h = g * (H // G) + r % SLOTS
            live = (row < qlen) & (r % SLOTS < H // G)
        else:
            h = tl.program_id(1)
            g = h // (H // G)
            row = first + r
            live = row < qlen
        qrow = (qs + row) * H + h
        q = tl.load(Q + qrow[:, None] * D + chan[None, :], live[:, None], 0)
        sk = tl.load(S + (g * 8 + s[:, None]) * D + chan[None, :],
                     s[:, None] < 8, 0)
        sink = tl.dot(q, tl.trans(sk)) * SCALE
        sink = tl.where(s[None, :] < 8, sink, -float("inf"))
        peak = tl.max(sink, 1)
        den = tl.sum(tl.exp2(sink - peak[:, None]), 1)
        acc = tl.full((M, D), 0, tl.float32)
        end = tl.maximum(0, tl.minimum(klen, row + klen - qlen + 1))
        full = tl.maximum(0, tl.minimum(klen, first + klen - qlen + 1)) // N
        last = tl.maximum(0, tl.minimum(klen, first + M // SLOTS + klen - qlen))
        blocks = tl.cdiv(last, N)
        for j in range(0, full):
            k = KD.load([ks + j * N, g * D])
            v = VD.load([ks + j * N, g * D])
            acc, den, peak = _update(q, k, v, acc, den, peak, row, end, col,
                                     SCALE, False)
        for j in range(full, blocks):
            n = j * N + col
            k = KD.load([ks + j * N, g * D])
            v = VD.load([ks + j * N, g * D])
            acc, den, peak = _update(q, k, v, acc, den, peak, row, end, n,
                                     SCALE, True)
        tl.store(O + qrow[:, None] * D + chan[None, :],
                 acc / den[:, None], live[:, None])
        tl.store(L + h * TQ + qs + row, (peak + tl.log2(den)) * 0.6931471805599453, live)


def solution(q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse,
             batch: int, total_q: int, total_k: int, hq: int, hkv: int, d: int,
             max_seqlen_q: int, max_seqlen_k: int):
    if total_q == 0:
        return

    scale = 1.4426950408889634 * d ** -0.5

    if total_k == 0:
        _sink_only[(triton.cdiv(max_seqlen_q, 64), hq, batch)](
            q, sink_key, cu_seqlens_q, out, lse,
            total_q, hq, hkv, d, 64, scale,
            num_warps=4, num_stages=1,
        )
        return

    # D64 / D128: restore the user's measured faster implementation.
    if d != 256:
        m, n = (64 if d == 64 else 128), 64
        kd = TensorDescriptor(k, [total_k, hkv * d], [hkv * d, 1], [n, d])
        vd = TensorDescriptor(v, [total_k, hkv * d], [hkv * d, 1], [n, d])

        _attention[(triton.cdiv(max_seqlen_q, m), hq, batch)](
            q, kd, vd, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse,
            total_q, hq, hkv, d, m, n, False, 1, scale,
            num_warps=4 if d == 64 else 8,
            num_stages=2,
        )
        return

    # D256: retain the faster path from the accepted submission.
    m, n, pack, warps, stages = 64, 128, 1, 4, 1
    post_sink = True
    tma_out = batch == 1

    qd = TensorDescriptor(
        q, [total_q, hq * d], [hq * d, 1], [m // pack, d * pack]
    )
    kd = TensorDescriptor(
        k, [total_k, hkv * d], [hkv * d, 1], [n, d]
    )
    vd = TensorDescriptor(
        v, [total_k, hkv * d], [hkv * d, 1], [n, d]
    )
    od = TensorDescriptor(
        out, [total_q, hq * d], [hq * d, 1], [m // pack, d * pack]
    )

    _attention_fwd[
        (triton.cdiv(max_seqlen_q, m // pack), hq // pack, batch)
    ](
        qd, kd, vd, od, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse,
        total_q, hq, hkv, d, m, n, pack, post_sink, tma_out, scale, stages,
        num_warps=warps,
        num_stages=stages,
    )