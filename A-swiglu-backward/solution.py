import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

_DESC_CACHE = {"key": None, "val": None}


@triton.jit
def _swiglu_backward(
    DY, W, P, U, CU, DP, DU,
    H: tl.constexpr, I: tl.constexpr, E: tl.constexpr, NE: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GM: tl.constexpr, I_DIVISIBLE: tl.constexpr, SWAP_AB: tl.constexpr,
):
    pid = tl.program_id(0)
    n_tiles = tl.cdiv(I, BN)

    # 精确紧致打包有效 tile（零空洞、跳过空专家）
    e_ids = tl.arange(0, NE)
    valid_e = e_ids < E
    lo_v = tl.load(CU + e_ids, mask=valid_e, other=0)
    hi_v = tl.load(CU + e_ids + 1, mask=valid_e, other=0)
    tiles_v = tl.where(valid_e, tl.cdiv(hi_v - lo_v, BM), 0)
    cum_tiles = tl.cumsum(tiles_v, axis=0)
    total_row_tiles = tl.sum(tiles_v, axis=0)

    if pid < total_row_tiles * n_tiles:
        num_pid_in_group = GM * n_tiles
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GM
        group_size_m = tl.minimum(total_row_tiles - first_pid_m, GM)
        pid_in_group = pid % num_pid_in_group
        row_tile = first_pid_m + (pid_in_group % group_size_m)
        col_tile = pid_in_group // group_size_m

        expert = tl.sum((valid_e & (cum_tiles <= row_tile)).to(tl.int32), axis=0)
        start_tiles = cum_tiles - tiles_v
        e_start = tl.sum(tl.where(e_ids == expert, start_tiles, 0), axis=0)
        lo = tl.load(CU + expert)
        hi = tl.load(CU + expert + 1)
        first_row = lo + (row_tile - e_start) * BM

        col_start = col_tile * BN
        w_row_start = expert * I + col_start

        if SWAP_AB:
            # W @ DY.T -> [BN, BM]，支持 BM=32 走原生 wgmma.m64n32k16
            acc_t = tl.zeros((BN, BM), dtype=tl.float32)
            for k in range(0, H, BK):
                bv = W.load([w_row_start, k])
                av = DY.load([first_row, k])
                acc_t = tl.dot(bv, tl.trans(av), acc_t)
            acc = tl.trans(acc_t)
        else:
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            for k in range(0, H, BK):
                av = DY.load([first_row, k])
                bv = W.load([w_row_start, k])
                acc = tl.dot(av, tl.trans(bv), acc)

        rows = first_row + tl.arange(0, BM)
        cols = tl.max_contiguous(tl.multiple_of(col_start + tl.arange(0, BN), BN), BN)
        offsets_out = rows[:, None] * I + cols[None, :]
        valid = (rows[:, None] < hi) if I_DIVISIBLE else ((rows[:, None] < hi) & (cols[None, :] < I))

        # 错开 gate 与 up 的寄存器生命周期，evict_first 保护 L2 中的 W
        gate = tl.load(P + offsets_out, mask=valid, other=0.0, eviction_policy="evict_first").to(tl.float32)
        s = tl.sigmoid(gate)
        v = gate * s
        tl.store(DU + offsets_out, (acc * v).to(tl.bfloat16), mask=valid, eviction_policy="evict_first")
        acc = acc * (s + v * (1.0 - s))
        up = tl.load(U + offsets_out, mask=valid, other=0.0, eviction_policy="evict_first").to(tl.float32)
        tl.store(DP + offsets_out, (acc * up).to(tl.bfloat16), mask=valid, eviction_policy="evict_first")


def solution(dy, wd, p, u, cu_seqlens, dp, du, m, h, i, e):
    if m == 0:
        return

    avg_tokens = m // max(e, 1)
    if avg_tokens >= 512:
        # 2 CTAs/SM 完全掩盖 Epilogue，GM=8 提升 W 的 L2 复用
        bm, bn, bk, gm, num_warps, num_stages, swap_ab = 64, 128, 64, 8, 4, 4, False
    else:
        # BM=32 + SWAP_AB 砍半 padding 浪费，同时保持 2 CTAs/SM
        bm, bn, bk, gm, num_warps, num_stages, swap_ab = 32, 128, 64, 8, 4, 4, True

    key = (dy.data_ptr(), wd.data_ptr(), m, h, i, e, bm, bn, bk)
    if _DESC_CACHE["key"] == key:
        dy_desc, w_desc = _DESC_CACHE["val"]
    else:
        dy_desc = TensorDescriptor(dy, [m, h], [h, 1], [bm, bk])
        w_desc = TensorDescriptor(wd, [e * i, h], [h, 1], [bn, bk])
        _DESC_CACHE["key"] = key
        _DESC_CACHE["val"] = (dy_desc, w_desc)

    max_row_tiles = m // bm + e
    grid = (max_row_tiles * triton.cdiv(i, bn),)
    ne = max(2, triton.next_power_of_2(e))

    _swiglu_backward[grid](
        dy_desc, w_desc, p, u, cu_seqlens, dp, du,
        h, i, e, ne, bm, bn, bk, gm, (i % bn) == 0, swap_ab,
        num_warps=num_warps, num_stages=num_stages,
    )