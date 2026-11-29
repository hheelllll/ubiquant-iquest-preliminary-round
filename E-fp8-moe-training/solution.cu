#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <stddef.h>

namespace routed {
using bf = __nv_bfloat16;
using byte = unsigned char;
inline int divup(int n, int b) { return (n + b - 1) / b; }

struct Segment { int start, count, tiles128; };

__global__ void segments(const int *counts, Segment *seg, int *wgrad_order, int experts) {
    if (threadIdx.x == 0) {
        int start = 0, t128 = 0;
        for (int e = 0; e < experts; ++e) {
            int n = counts[e];
            seg[e] = {start, n, t128};
            start += n;
            t128 += (n + 127) / 128;
            wgrad_order[e] = e;
        }
        seg[experts] = {start, 0, t128};
        for (int i = 1; i < experts; ++i) {
            int key = wgrad_order[i];
            int key_c = counts[key];
            int j = i - 1;
            while (j >= 0 && counts[wgrad_order[j]] < key_c) {
                wgrad_order[j + 1] = wgrad_order[j];
                --j;
            }
            wgrad_order[j + 1] = key;
        }
    }
}

__device__ __forceinline__ int expert_for(const Segment *s, int experts, int tile) {
    int a = 0, b = experts;
    while (a < b) {
        int mid = (a + b + 1) / 2;
        if (s[mid].tiles128 <= tile) a = mid; else b = mid - 1;
    }
    return a;
}

__device__ __forceinline__ byte quant(float value, float inv_scale) {
    return __nv_cvt_float_to_fp8(value * inv_scale, __NV_SATFINITE, __NV_E4M3);
}

struct QMat { byte *data; float *scales; };

__device__ __forceinline__ int physical_byte(int row, int k) {
    return k ^ ((row & 7) << 4);
}

__global__ void quant_weights(const bf *src, QMat normal, QMat trans,
                              int rows, int cols) {
    int tid = threadIdx.x, e = blockIdx.z, kb = blockIdx.x, rb = blockIdx.y;
    int nb = (rows + 127) / 128, nk = (cols + 127) / 128;
    const bf *weight = src + (size_t)e * rows * cols;
    __shared__ float warp_max[8];
    __shared__ byte tile[128][129];
    float mx = 1.0e-4f;
    for (int i = tid; i < 16384; i += 256) {
        int r = rb * 128 + i / 128, c = kb * 128 + i % 128;
        if (r < rows && c < cols) mx = fmaxf(mx, fabsf(__bfloat162float(weight[(size_t)r * cols + c])));
    }
    for (int j = 16; j; j /= 2) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, j));
    if (!(tid % 32)) warp_max[tid / 32] = mx;
    __syncthreads();
    if (tid < 32) {
        float v = tid < 8 ? warp_max[tid] : 1.0e-4f;
        for (int j = 16; j; j /= 2) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, j));
        if (tid == 0) warp_max[0] = v;
    }
    __syncthreads();
    mx = warp_max[0];
    float sc = mx * (1.0f / 448.0f);
    float inv = __fdividef(448.0f, mx);
    if (tid < 128) {
        int r = rb * 128 + tid, c = kb * 128 + tid;
        if (r < rows) normal.scales[((size_t)e * nk + kb) * rows + r] = sc;
        if (c < cols) trans.scales[((size_t)e * nb + rb) * cols + c] = sc;
    }
    for (int i = tid; i < 16384; i += 256) {
        int r = rb * 128 + i / 128, c = kb * 128 + i % 128;
        byte v = (r < rows && c < cols) ? quant(__bfloat162float(weight[(size_t)r * cols + c]), inv) : 0;
        tile[i / 128][i % 128] = v;
        if (r < rows) normal.data[(((size_t)e * nk + kb) * rows + r) * 128 + physical_byte(r, i % 128)] = v;
    }
    __syncthreads();
    for (int i = tid; i < 16384; i += 256) {
        int c = kb * 128 + i / 128;
        if (c < cols) trans.data[(((size_t)e * nb + rb) * cols + c) * 128 + physical_byte(c, i % 128)] = tile[i % 128][i / 128];
    }
}

__global__ void quant_full_weights(const bf *src, QMat normal, QMat trans, int rows, int cols) {
    int t = threadIdx.x, e = blockIdx.z, rb = blockIdx.y, kb = blockIdx.x;
    int row0 = 128 * rb, col0 = 128 * kb, nk = cols / 128, nb = rows / 128;
    const bf *base = src + ((size_t)e * rows + row0) * cols + col0;
    uint4 saved[8];
    unsigned maximum = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int r = t / 16 + j * 16, c = (t % 16) * 8;
        uint4 v = *reinterpret_cast<const uint4*>(base + (size_t)r * cols + c);
        saved[j] = v;
        unsigned packed[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            maximum = max(maximum, packed[k] & 0x7fffu);
            maximum = max(maximum, (packed[k] >> 16) & 0x7fffu);
        }
    }
    for (int i = 16; i; i /= 2) maximum = max(maximum, __shfl_xor_sync(0xffffffffu, maximum, i));
    __shared__ unsigned max_warp[8], matrix[128][33];
    if (!(t % 32)) max_warp[t / 32] = maximum;
    __syncthreads();
    if (t < 32) {
        unsigned mx = t < 8 ? max_warp[t] : 0;
        for (int i = 16; i; i /= 2) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, i));
        if (!t) max_warp[0] = mx;
    }
    __syncthreads();
    float amax = fmaxf(1e-4f, __uint_as_float(max_warp[0] << 16));
    float sc = amax * (1.0f / 448.0f);
    float inv = __fdividef(448.0f, amax);
    if (t < 128) {
        normal.scales[((size_t)e * nk + kb) * rows + row0 + t] = sc;
        trans.scales[((size_t)e * nb + rb) * cols + col0 + t] = sc;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int r = t / 16 + j * 16, c = (t % 16) * 8;
        uint4 v = saved[j];
        unsigned packed[4] = {v.x, v.y, v.z, v.w};
        unsigned pair[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float lo = __uint_as_float(packed[k] << 16);
            float hi = __uint_as_float(packed[k] & 0xffff0000u);
            pair[k] = __nv_cvt_float2_to_fp8x2(make_float2(lo * inv, hi * inv), __NV_SATFINITE, __NV_E4M3);
        }
        uint2 data = make_uint2(pair[0] | (pair[1] << 16), pair[2] | (pair[3] << 16));
        matrix[r][c / 4] = data.x;
        matrix[r][c / 4 + 1] = data.y;
        size_t target = (((size_t)e * nk + kb) * rows + row0 + r) * 128;
        *reinterpret_cast<uint2*>(normal.data + target + physical_byte(r, c)) = data;
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int c = t / 32 + j * 8, r = (t % 32) * 4;
        unsigned result = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned word = matrix[r + i][c / 4];
            result |= ((word >> (8 * (c % 4))) & 255u) << (8 * i);
        }
        size_t target = (((size_t)e * nb + rb) * cols + col0 + c) * 128;
        *reinterpret_cast<unsigned*>(trans.data + target + physical_byte(c, r)) = result;
    }
}

void prepare_weights(const bf *input, QMat normal, QMat trans, int experts, int rows, int cols) {
    dim3 grid(divup(cols, 128), divup(rows, 128), experts);
    if ((rows % 128) == 0 && (cols % 128) == 0)
        quant_full_weights<<<grid, 256>>>(input, normal, trans, rows, cols);
    else
        quant_weights<<<grid, 256>>>(input, normal, trans, rows, cols);
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ unsigned long long descriptor(const byte *tile) {
    unsigned addr = (unsigned)__cvta_generic_to_shared(tile);
    return ((addr & 0x3ffffu) >> 4) | (1ull << 16) | (64ull << 32)
         | ((unsigned long long)((addr >> 7) & 7u) << 49) | (1ull << 62);
}

__device__ __forceinline__ void warpgroup_product_n64(const byte *a, const byte *b, float (&tile)[32]) {
    unsigned long long ad = descriptor(a), bd = descriptor(b);
    asm volatile(
        "{\n"
        ".reg .pred p_zero, p_acc;\n"
        "setp.ne.u32 p_zero, 0, 0;\n"
        "setp.eq.u32 p_acc, 0, 0;\n"
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p_zero, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %34, %35, p_acc, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %36, %37, p_acc, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %38, %39, p_acc, 1, 1;\n"
        "wgmma.commit_group.sync.aligned;\n"
        "}"
        : "=f"(tile[0]), "=f"(tile[1]), "=f"(tile[2]), "=f"(tile[3]),
          "=f"(tile[4]), "=f"(tile[5]), "=f"(tile[6]), "=f"(tile[7]),
          "=f"(tile[8]), "=f"(tile[9]), "=f"(tile[10]), "=f"(tile[11]),
          "=f"(tile[12]), "=f"(tile[13]), "=f"(tile[14]), "=f"(tile[15]),
          "=f"(tile[16]), "=f"(tile[17]), "=f"(tile[18]), "=f"(tile[19]),
          "=f"(tile[20]), "=f"(tile[21]), "=f"(tile[22]), "=f"(tile[23]),
          "=f"(tile[24]), "=f"(tile[25]), "=f"(tile[26]), "=f"(tile[27]),
          "=f"(tile[28]), "=f"(tile[29]), "=f"(tile[30]), "=f"(tile[31])
        : "l"(ad), "l"(bd), "l"(ad + 2), "l"(bd + 2),
          "l"(ad + 4), "l"(bd + 4), "l"(ad + 6), "l"(bd + 6)
        : "memory");
}

template<int PENDING>
__device__ __forceinline__ void wait_product_n64(float (&v)[32]) {
    asm volatile("wgmma.wait_group.sync.aligned %32;"
        : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]),
          "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7]),
          "+f"(v[8]), "+f"(v[9]), "+f"(v[10]), "+f"(v[11]),
          "+f"(v[12]), "+f"(v[13]), "+f"(v[14]), "+f"(v[15]),
          "+f"(v[16]), "+f"(v[17]), "+f"(v[18]), "+f"(v[19]),
          "+f"(v[20]), "+f"(v[21]), "+f"(v[22]), "+f"(v[23]),
          "+f"(v[24]), "+f"(v[25]), "+f"(v[26]), "+f"(v[27]),
          "+f"(v[28]), "+f"(v[29]), "+f"(v[30]), "+f"(v[31])
        : "n"(PENDING) : "memory");
}

template<bool WGRAD>
__device__ __forceinline__ void rescale_half(
    const float (&part)[32], float (&acc)[32],
    const float *sc, int rr, int cc, int col_off) {
    float a0 = sc[rr], a1 = sc[rr + 8];
    if constexpr (WGRAD) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 bs = *reinterpret_cast<const float2*>(sc + 128 + col_off + 8 * j + cc);
            int q = 4 * j;
            acc[q + 0] = fmaf(part[q + 0], a0 * bs.x, acc[q + 0]);
            acc[q + 1] = fmaf(part[q + 1], a0 * bs.y, acc[q + 1]);
            acc[q + 2] = fmaf(part[q + 2], a1 * bs.x, acc[q + 2]);
            acc[q + 3] = fmaf(part[q + 3], a1 * bs.y, acc[q + 3]);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = 4 * j;
            acc[q + 0] = fmaf(part[q + 0], a0, acc[q + 0]);
            acc[q + 1] = fmaf(part[q + 1], a0, acc[q + 1]);
            acc[q + 2] = fmaf(part[q + 2], a1, acc[q + 2]);
            acc[q + 3] = fmaf(part[q + 3], a1, acc[q + 3]);
        }
    }
}

__device__ __forceinline__ void issue_copy(byte *dst, const byte *src, int bytes, unsigned barrier) {
    unsigned shared = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(shared), "l"(src), "r"(bytes), "r"(barrier) : "memory");
}

__device__ __forceinline__ void issue_stage(byte *dst, const byte *a, const byte *b,
        int a_bytes, int b_bytes, unsigned bar) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
        :: "r"(bar), "r"(a_bytes + b_bytes) : "memory");
    issue_copy(dst, a, a_bytes, bar);
    issue_copy(dst + 128 * 128, b, b_bytes, bar);
}

__device__ __forceinline__ void wait_ready(unsigned bar, int phase) {
    int complete;
    do {
        asm volatile("{ .reg .pred ok; mbarrier.try_wait.parity.shared::cta.b64 ok, [%1], %2; "
                     "selp.u32 %0, 1, 0, ok; }" : "=r"(complete) : "r"(bar), "r"(phase) : "memory");
    } while (!complete);
}

__device__ __forceinline__ void arrive_free(unsigned bar) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
#endif

struct Tile {
    int expert, first_row, first_col, rows, nk, start;
    size_t a0, b0;
};

template<bool WGRAD>
__device__ __forceinline__ Tile locate(const Segment *seg, const int *wgrad_order,
                                       int experts, int index,
                                       int rows, int cols, int inner) {
    int nt = (cols + 127) / 128;
    int mt_fixed = (rows + 127) / 128;
    int linear = index / nt;
    int e_slot = WGRAD ? (linear / mt_fixed) : expert_for(seg, experts, linear);
    int e = WGRAD ? wgrad_order[e_slot] : e_slot;
    Segment s = seg[e];
    int rm = WGRAD ? rows : s.count;
    int mt = WGRAD ? mt_fixed : ((rm + 127) / 128);
    int nk = ((WGRAD ? s.count : inner) + 127) / 128;
    int pid = index - (WGRAD ? e_slot * mt : s.tiles128) * nt;
    int mfirst = (pid / (4 * nt)) * 4;
    int group = min(4, mt - mfirst);
    int within = pid % (4 * nt);
    Tile t = {
        e,
        (mfirst + within % group) * 128,
        (within / group) * 128,
        rm, nk, s.start,
        WGRAD ? (size_t)s.tiles128 * rows : (size_t)s.start,
        WGRAD ? (size_t)s.tiles128 * cols : (size_t)e * nk * cols
    };
    return t;
}

constexpr int STAGES = 5;
constexpr int BYTES = 32768;

template<bool WGRAD, bool FUSE_FC2 = false>
__global__ __launch_bounds__(384, 1) void multiply(
    QMat A, QMat B, const Segment *seg, const int *wgrad_order, int experts,
    int rows, int cols, int inner,
    bf *out, const float *prev, float *grad,
    const bf *dy_ptr, const float *probs_ptr, float *dprobs_ptr) {

    int nt = (cols + 127) / 128;
    int tiles = (WGRAD ? experts * ((rows + 127) / 128) : seg[experts].tiles128) * nt;
    if ((int)blockIdx.x >= tiles) return;

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    int tid = threadIdx.x, lane = tid & 31;
    extern __shared__ __align__(128) byte storage[];
    __shared__ __align__(8) unsigned long long full[STAGES], free_bar[STAGES];
    __shared__ __align__(16) float scaling[STAGES][256];
    __shared__ __align__(16) float epi[2][32][136];

    unsigned full_addr = (unsigned)__cvta_generic_to_shared(full);
    unsigned free_addr = (unsigned)__cvta_generic_to_shared(free_bar);
    if (tid < STAGES) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 2;" :: "r"(full_addr + 8 * tid) : "memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 8;" :: "r"(free_addr + 8 * tid) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    for (int i = 16 * tid; i < STAGES * BYTES; i += 16 * 384)
        *reinterpret_cast<uint4*>(storage + i) = make_uint4(0, 0, 0, 0);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    if (tid >= 256) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (tid >= 288) return;
        int slot = 0, phase = 0, filled = 0;
        for (int index = blockIdx.x; index < tiles; index += gridDim.x) {
            Tile t = locate<WGRAD>(seg, wgrad_order, experts, index, rows, cols, inner);
            int na = min(128, t.rows - t.first_row), nb = min(128, cols - t.first_col);
            for (int k = 0; k < t.nk; ++k) {
                if (filled >= STAGES) wait_ready(free_addr + 8 * slot, phase ^ 1);
                size_t ax = t.a0 + (size_t)k * rows + t.first_row;
                size_t bx = t.b0 + (size_t)k * cols + t.first_col;
                if (lane == 0)
                    issue_stage(storage + BYTES * slot, A.data + ax * 128, B.data + bx * 128,
                                na * 128, nb * 128, full_addr + 8 * slot);
                float weight = WGRAD ? 1.0f : B.scales[bx];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int row = 32 * j + lane;
                    scaling[slot][row] = (row < na) ? (A.scales[ax + row] * weight) : 0.0f;
                    if constexpr (WGRAD)
                        scaling[slot][128 + row] = (row < nb) ? B.scales[bx + row] : 0.0f;
                }
                __syncwarp();
                if (lane == 0) arrive_free(full_addr + 8 * slot);
                ++filled;
                if (++slot == STAGES) { slot = 0; phase ^= 1; }
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    int warp = tid / 32, wg = warp / 4, lw = warp & 3;
    int rr = wg * 64 + lw * 16 + lane / 4, cc = (lane & 3) * 2;
    int c_slot = 0, c_phase = 0;

    for (int index = blockIdx.x; index < tiles; index += gridDim.x) {
        Tile t = locate<WGRAD>(seg, wgrad_order, experts, index, rows, cols, inner);
        float accL[32] = {}, accR[32] = {};

        if (t.nk > 0) {
            float partL[32], partR[32];
            int prev_slot = c_slot;
            wait_ready(full_addr + 8 * prev_slot, c_phase);
            byte *stg = storage + BYTES * prev_slot;
            warpgroup_product_n64(stg + wg * 8192, stg + 16384, partL);
            warpgroup_product_n64(stg + wg * 8192, stg + 24576, partR);
            wait_product_n64<1>(partL);
            rescale_half<WGRAD>(partL, accL, scaling[prev_slot], rr, cc, 0);
            if (++c_slot == STAGES) { c_slot = 0; c_phase ^= 1; }

            for (int k = 1; k < t.nk; ++k) {
                int cur_slot = c_slot;
                wait_ready(full_addr + 8 * cur_slot, c_phase);
                stg = storage + BYTES * cur_slot;

                warpgroup_product_n64(stg + wg * 8192, stg + 16384, partL);
                wait_product_n64<1>(partR);
                rescale_half<WGRAD>(partR, accR, scaling[prev_slot], rr, cc, 64);
                __syncwarp();
                if (lane == 0) arrive_free(free_addr + 8 * prev_slot);

                warpgroup_product_n64(stg + wg * 8192, stg + 24576, partR);
                wait_product_n64<1>(partL);
                rescale_half<WGRAD>(partL, accL, scaling[cur_slot], rr, cc, 0);

                prev_slot = cur_slot;
                if (++c_slot == STAGES) { c_slot = 0; c_phase ^= 1; }
            }

            wait_product_n64<0>(partR);
            rescale_half<WGRAD>(partR, accR, scaling[prev_slot], rr, cc, 64);
            __syncwarp();
            if (lane == 0) arrive_free(free_addr + 8 * prev_slot);
        }

        int sm_r = lw * 8 + (lane >> 2);
        int col_off = t.first_col + lane * 4;
        bool full4 = (col_off + 4 <= cols) && ((cols & 3) == 0);

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int q = 4 * j + 2 * pass;
                *reinterpret_cast<float2*>(&epi[wg][sm_r][cc + 8 * j])      = make_float2(accL[q], accL[q + 1]);
                *reinterpret_cast<float2*>(&epi[wg][sm_r][64 + cc + 8 * j]) = make_float2(accR[q], accR[q + 1]);
            }
            __syncwarp();

            int base_row = t.first_row + wg * 64 + lw * 16 + pass * 8;
            #pragma unroll
            for (int r_in = 0; r_in < 8; ++r_in) {
                int r = base_row + r_in;
                if (r >= t.rows) break;
                float4 val = *reinterpret_cast<const float4*>(&epi[wg][lw * 8 + r_in][lane * 4]);
                size_t row_idx = WGRAD ? ((size_t)t.expert * rows + r) : ((size_t)t.start + r);
                size_t pos = row_idx * cols + col_off;

                if constexpr (WGRAD) {
                    if (full4) {
                        float4 old = *reinterpret_cast<const float4*>(prev + pos);
                        old.x += val.x; old.y += val.y; old.z += val.z; old.w += val.w;
                        *reinterpret_cast<float4*>(grad + pos) = old;
                    } else {
                        float v[4] = {val.x, val.y, val.z, val.w};
                        for (int k = 0; k < 4; ++k)
                            if (col_off + k < cols) grad[pos + k] = prev[pos + k] + v[k];
                    }
                } else if constexpr (FUSE_FC2) {
                    float pr = probs_ptr[row_idx];
                    float rt = 0.0f;
                    if (full4) {
                        uint2 dy_raw = *reinterpret_cast<const uint2*>(dy_ptr + pos);
                        float2 d0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dy_raw.x));
                        float2 d1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dy_raw.y));
                        rt = fmaf(d0.x, val.x, fmaf(d0.y, val.y, fmaf(d1.x, val.z, d1.y * val.w)));
                        __nv_bfloat162 y0 = __floats2bfloat162_rn(pr * val.x, pr * val.y);
                        __nv_bfloat162 y1 = __floats2bfloat162_rn(pr * val.z, pr * val.w);
                        *reinterpret_cast<uint2*>(out + pos) = make_uint2(
                            *reinterpret_cast<unsigned*>(&y0), *reinterpret_cast<unsigned*>(&y1));
                    } else {
                        float v[4] = {val.x, val.y, val.z, val.w};
                        for (int k = 0; k < 4; ++k) if (col_off + k < cols) {
                            float d = __bfloat162float(dy_ptr[pos + k]);
                            rt = fmaf(d, v[k], rt);
                            out[pos + k] = __float2bfloat16_rn(pr * v[k]);
                        }
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        rt += __shfl_down_sync(0xffffffffu, rt, off);
                    if (lane == 0) atomicAdd(dprobs_ptr + row_idx, rt);
                } else {
                    if (full4) {
                        __nv_bfloat162 y0 = __floats2bfloat162_rn(val.x, val.y);
                        __nv_bfloat162 y1 = __floats2bfloat162_rn(val.z, val.w);
                        *reinterpret_cast<uint2*>(out + pos) = make_uint2(
                            *reinterpret_cast<unsigned*>(&y0), *reinterpret_cast<unsigned*>(&y1));
                    } else {
                        float v[4] = {val.x, val.y, val.z, val.w};
                        for (int k = 0; k < 4; ++k)
                            if (col_off + k < cols) out[pos + k] = __float2bfloat16_rn(v[k]);
                    }
                }
            }
            __syncwarp();
        }
    }
#else
    for (int index = blockIdx.x; index < tiles; index += gridDim.x) {
        Tile t = locate<WGRAD>(seg, wgrad_order, experts, index, rows, cols, inner);
        for (int p = threadIdx.x; p < 16384; p += blockDim.x) {
            int r = t.first_row + p / 128, c = t.first_col + p % 128;
            if (r >= t.rows || c >= cols) continue;
            float sum = 0.0f;
            for (int k = 0; k < t.nk; ++k) {
                size_t ax = t.a0 + (size_t)k * rows + r, bx = t.b0 + (size_t)k * cols + c;
                float partial = 0.0f;
                for (int q = 0; q < 128; ++q) {
                    auto av = __nv_cvt_fp8_to_halfraw(A.data[ax * 128 + physical_byte(r, q)], __NV_E4M3);
                    auto bv = __nv_cvt_fp8_to_halfraw(B.data[bx * 128 + physical_byte(c, q)], __NV_E4M3);
                    partial = fmaf(__half2float(__half(av)), __half2float(__half(bv)), partial);
                }
                sum = fmaf(partial, A.scales[ax] * B.scales[bx], sum);
            }
            if constexpr (WGRAD) {
                size_t pos = ((size_t)t.expert * rows + r) * cols + c;
                grad[pos] = prev[pos] + sum;
            } else if constexpr (FUSE_FC2) {
                size_t row_idx = (size_t)t.start + r;
                size_t pos = row_idx * cols + c;
                out[pos] = __float2bfloat16_rn(probs_ptr[row_idx] * sum);
                atomicAdd(dprobs_ptr + row_idx, __bfloat162float(dy_ptr[pos]) * sum);
            } else {
                out[((size_t)t.start + r) * cols + c] = __float2bfloat16_rn(sum);
            }
        }
    }
#endif
}

enum PackSource { INPUT_X, ACTIVATED, ROUTED_GRAD, ACTIVATION_GRAD };

__device__ __forceinline__ float hyper(float value) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(value));
    return y;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return fmaf(0.5f, hyper(0.5f * x), 0.5f);
}

__device__ __forceinline__ unsigned quant4(float v0, float v1, float v2, float v3, float inv) {
    unsigned p = __nv_cvt_float2_to_fp8x2(make_float2(v0 * inv, v1 * inv), __NV_SATFINITE, __NV_E4M3);
    unsigned q = __nv_cvt_float2_to_fp8x2(make_float2(v2 * inv, v3 * inv), __NV_SATFINITE, __NV_E4M3);
    return p | (q << 16);
}

template<PackSource MODE>
__global__ void pack_both(const bf *src, const bf *extra, const float *prob,
                          QMat forward, QMat transposed,
                          const Segment *seg, int e, int rows, int cols) {
    int tb = blockIdx.y, expert = expert_for(seg, e, tb);
    if (expert == e) return;
    Segment s = seg[expert];
    int base = 128 * (tb - s.tiles128), cbase = 128 * blockIdx.x;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    // 每行 130*2=260 字节（4字节对齐，65 banks，Pass 1 和 Pass 2 均无 bank conflict）
    __shared__ __align__(8) bf tile_rm[128][130];

    int col = cbase + lane * 4;
    bool full4 = (col + 4 <= cols) && ((cols & 3) == 0);

    for (int t = warp; t < 128; t += 8) {
        int row = s.start + base + t;
        bool valid = (base + t) < s.count;
        float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
        uint2 bf4 = make_uint2(0, 0);
        unsigned peak = 0;

        if (valid) {
            if constexpr (MODE == INPUT_X) {
                if (full4) {
                    bf4 = *reinterpret_cast<const uint2*>(src + (size_t)row * cols + col);
                    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf4.x));
                    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf4.y));
                    v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
                    peak = max(bf4.x & 0x7fffu, (bf4.x >> 16) & 0x7fffu);
                    peak = max(peak, max(bf4.y & 0x7fffu, (bf4.y >> 16) & 0x7fffu));
                } else {
                    float v[4] = {};
                    unsigned short u[4] = {};
                    for (int k = 0; k < 4; ++k) {
                        if (col + k < cols) {
                            bf bk = src[(size_t)row * cols + col + k];
                            u[k] = __bfloat16_as_ushort(bk);
                            v[k] = __bfloat162float(bk);
                            peak = max(peak, (unsigned)u[k] & 0x7fffu);
                        }
                    }
                    v0 = v[0]; v1 = v[1]; v2 = v[2]; v3 = v[3];
                    bf4 = make_uint2((unsigned)u[0] | ((unsigned)u[1] << 16),
                                     (unsigned)u[2] | ((unsigned)u[3] << 16));
                }
            } else {
                if constexpr (MODE == ACTIVATED) {
                    if (full4) {
                        uint4 raw = *reinterpret_cast<const uint4*>(src + ((size_t)row * cols + col) * 2);
                        float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                        float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                        float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
                        float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
                        v0 = (10.f * hyper(g0.x * 0.1f) * fast_sigmoid(g0.x)) * (10.f * hyper(g0.y * 0.1f));
                        v1 = (10.f * hyper(g1.x * 0.1f) * fast_sigmoid(g1.x)) * (10.f * hyper(g1.y * 0.1f));
                        v2 = (10.f * hyper(g2.x * 0.1f) * fast_sigmoid(g2.x)) * (10.f * hyper(g2.y * 0.1f));
                        v3 = (10.f * hyper(g3.x * 0.1f) * fast_sigmoid(g3.x)) * (10.f * hyper(g3.y * 0.1f));
                    } else {
                        float v[4] = {};
                        for (int k = 0; k < 4; ++k) if (col + k < cols) {
                            size_t p = (size_t)row * cols + col + k;
                            float2 gu = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + 2 * p));
                            v[k] = (10.f * hyper(gu.x * 0.1f) * fast_sigmoid(gu.x)) * (10.f * hyper(gu.y * 0.1f));
                        }
                        v0 = v[0]; v1 = v[1]; v2 = v[2]; v3 = v[3];
                    }
                } else if constexpr (MODE == ROUTED_GRAD) {
                    float pr = prob[row];
                    if (full4) {
                        uint2 raw = *reinterpret_cast<const uint2*>(src + (size_t)row * cols + col);
                        float2 d0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                        float2 d1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                        v0 = pr * d0.x; v1 = pr * d0.y; v2 = pr * d1.x; v3 = pr * d1.y;
                    } else {
                        float v[4] = {};
                        for (int k = 0; k < 4; ++k) if (col + k < cols)
                            v[k] = pr * __bfloat162float(src[(size_t)row * cols + col + k]);
                        v0 = v[0]; v1 = v[1]; v2 = v[2]; v3 = v[3];
                    }
                } else if constexpr (MODE == ACTIVATION_GRAD) {
                    if (full4) {
                        uint2 raw = *reinterpret_cast<const uint2*>(src + (size_t)row * cols + col);
                        float2 gu0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                        float2 gu1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                        float2 d01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                            extra + (size_t)row * (cols / 2) + (col / 2)));
                        float tg0 = hyper(gu0.x * 0.1f), tu0 = hyper(gu0.y * 0.1f), sg0 = fast_sigmoid(gu0.x);
                        float ga0 = 10.f * tg0 * sg0;
                        v0 = d01.x * (10.f * tu0) * fmaf(1.f - tg0 * tg0, sg0, ga0 * (1.f - sg0));
                        v1 = d01.x * ga0 * (1.f - tu0 * tu0);
                        float tg1 = hyper(gu1.x * 0.1f), tu1 = hyper(gu1.y * 0.1f), sg1 = fast_sigmoid(gu1.x);
                        float ga1 = 10.f * tg1 * sg1;
                        v2 = d01.y * (10.f * tu1) * fmaf(1.f - tg1 * tg1, sg1, ga1 * (1.f - sg1));
                        v3 = d01.y * ga1 * (1.f - tu1 * tu1);
                    } else {
                        float v[4] = {};
                        for (int f_i = 0; f_i < 2; ++f_i) {
                            int ch = col / 2 + f_i;
                            if (ch < cols / 2) {
                                size_t p = (size_t)row * (cols / 2) + ch;
                                float2 gu = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + 2 * p));
                                float d = __bfloat162float(extra[p]);
                                float tg = hyper(gu.x * 0.1f), tu = hyper(gu.y * 0.1f), sg = fast_sigmoid(gu.x);
                                float ga = 10.f * tg * sg;
                                v[2 * f_i]     = d * (10.f * tu) * fmaf(1.f - tg * tg, sg, ga * (1.f - sg));
                                v[2 * f_i + 1] = d * ga * (1.f - tu * tu);
                            }
                        }
                        v0 = v[0]; v1 = v[1]; v2 = v[2]; v3 = v[3];
                    }
                }
                __nv_bfloat162 b0 = __floats2bfloat162_rn(v0, v1);
                __nv_bfloat162 b1 = __floats2bfloat162_rn(v2, v3);
                bf4 = make_uint2(*reinterpret_cast<unsigned*>(&b0), *reinterpret_cast<unsigned*>(&b1));
                float2 f0 = __bfloat1622float2(b0);
                float2 f1 = __bfloat1622float2(b1);
                v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
                peak = max(bf4.x & 0x7fffu, (bf4.x >> 16) & 0x7fffu);
                peak = max(peak, max(bf4.y & 0x7fffu, (bf4.y >> 16) & 0x7fffu));
            }
        }

        // 用两次 32-bit 写替代 64-bit uint2 写，严格满足 4 字节对齐
        unsigned *dst_row = reinterpret_cast<unsigned*>(&tile_rm[t][lane * 4]);
        dst_row[0] = bf4.x;
        dst_row[1] = bf4.y;

        if (valid) {
            float mx = fmaxf(1.e-4f, __uint_as_float(__reduce_max_sync(0xffffffffu, peak) << 16));
            size_t slot = (size_t)blockIdx.x * rows + row;
            if (!lane) forward.scales[slot] = mx * (1.0f / 448.0f);
            unsigned z = quant4(v0, v1, v2, v3, __fdividef(448.0f, mx));
            *reinterpret_cast<unsigned*>(forward.data + slot * 128 + physical_byte(base + t, lane * 4)) = z;
        }
    }
    __syncthreads();

    int shift = (lane >> 3) * 8;
    int base_src = (lane & 7) * 4;
    for (int ch = warp; ch < 128; ch += 8) {
        int c = cbase + ch;
        if (c >= cols) continue;
        bf b0 = tile_rm[lane][ch];
        bf b1 = tile_rm[lane + 32][ch];
        bf b2 = tile_rm[lane + 64][ch];
        bf b3 = tile_rm[lane + 96][ch];
        unsigned p0 = (unsigned)__bfloat16_as_ushort(b0) & 0x7fffu;
        unsigned p1 = (unsigned)__bfloat16_as_ushort(b1) & 0x7fffu;
        unsigned p2 = (unsigned)__bfloat16_as_ushort(b2) & 0x7fffu;
        unsigned p3 = (unsigned)__bfloat16_as_ushort(b3) & 0x7fffu;
        unsigned peak = max(max(p0, p1), max(p2, p3));
        float mx = fmaxf(1.e-4f, __uint_as_float(__reduce_max_sync(0xffffffffu, peak) << 16));
        size_t slot = (size_t)tb * cols + c;
        if (!lane) transposed.scales[slot] = mx * (1.0f / 448.0f);
        float inv = __fdividef(448.0f, mx);
        unsigned qword = quant4(__bfloat162float(b0), __bfloat162float(b1),
                                __bfloat162float(b2), __bfloat162float(b3), inv);
        unsigned q0 = (__shfl_sync(0xffffffffu, qword, base_src + 0) >> shift) & 0xffu;
        unsigned q1 = (__shfl_sync(0xffffffffu, qword, base_src + 1) >> shift) & 0xffu;
        unsigned q2 = (__shfl_sync(0xffffffffu, qword, base_src + 2) >> shift) & 0xffu;
        unsigned q3 = (__shfl_sync(0xffffffffu, qword, base_src + 3) >> shift) & 0xffu;
        unsigned packed = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        *reinterpret_cast<unsigned*>(transposed.data + slot * 128 + physical_byte(c, lane * 4)) = packed;
    }
}

__global__ void zero_tail(const Segment *seg, int experts, bf *y, bf *dx, int r, int h) {
    int valid_r = seg[experts].start;
    if (valid_r >= r) return;
    size_t start = (size_t)valid_r * h;
    size_t total = (size_t)r * h - start;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    if (((start & 7) == 0) && ((total & 7) == 0)) {
        uint4 zero4 = make_uint4(0, 0, 0, 0);
        size_t n4 = total >> 3;
        uint4 *y4 = reinterpret_cast<uint4*>(y + start);
        uint4 *dx4 = reinterpret_cast<uint4*>(dx + start);
        for (size_t i = idx; i < n4; i += stride) {
            y4[i] = zero4;
            dx4[i] = zero4;
        }
    } else {
        bf z = __float2bfloat16_rn(0.0f);
        for (size_t i = idx; i < total; i += stride) {
            y[start + i] = z;
            dx[start + i] = z;
        }
    }
}

struct Arena {
    byte *mem;
    size_t at;
    template<class T> T *take(size_t count) {
        at = (at + 255) & ~(size_t)255;
        T *p = mem ? reinterpret_cast<T*>(mem + at) : nullptr;
        at += count * sizeof(T);
        return p;
    }
    QMat matrix(size_t blocks) { return {take<byte>(blocks * 128), take<float>(blocks)}; }
};

struct Scratch {
    Segment *seg;
    int *wgrad_order;
    bf *pre, *da;
    QMat activ, w1, w1t, w2, w2t, x_t, a_t, dz_t, dpre_t;
    Scratch(Arena &p, int r, int h, int f, int e) {
        seg = p.take<Segment>(e + 1);
        wgrad_order = p.take<int>(e);
        pre = p.take<bf>((size_t)r * 2 * f);
        da = p.take<bf>((size_t)r * f);
        int biggest = h > 2 * f ? h : 2 * f;
        activ = p.matrix((size_t)r * divup(biggest, 128));
        w1 = p.matrix((size_t)e * 2 * f * divup(h, 128));
        w1t = p.matrix((size_t)e * h * divup(2 * f, 128));
        w2 = p.matrix((size_t)e * h * divup(f, 128));
        w2t = p.matrix((size_t)e * f * divup(h, 128));
        size_t ntiles = divup(r, 128) + e;
        x_t = p.matrix(ntiles * h);
        a_t = p.matrix(ntiles * f);
        dz_t = p.matrix(ntiles * h);
        dpre_t = p.matrix(ntiles * 2 * f);
    }
};

int workers() {
    static int count = 0;
    if (!count) {
        int device = 0;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device);
        if (!count) count = 1;
    }
    return count;
}

void forward_mm(QMat weights, bf *output, Scratch &ws, int r, int m, int n, int e) {
    multiply<false, false><<<workers(), 384, STAGES * BYTES>>>
        (ws.activ, weights, ws.seg, ws.wgrad_order, e, r, n, m,
         output, nullptr, nullptr, nullptr, nullptr, nullptr);
}

void forward_fc2_fused(QMat weights, bf *y, const bf *dy, const float *probs, float *dprobs,
                       Scratch &ws, int r, int m, int n, int e) {
    multiply<false, true><<<workers(), 384, STAGES * BYTES>>>
        (ws.activ, weights, ws.seg, ws.wgrad_order, e, r, n, m,
         y, nullptr, nullptr, dy, probs, dprobs);
}

void weight_grad(QMat lhs, QMat rhs, const float *prev, float *out,
                 Scratch &ws, int m, int n, int e) {
    multiply<true, false><<<workers(), 384, STAGES * BYTES>>>
        (lhs, rhs, ws.seg, ws.wgrad_order, e, m, n, 0,
         nullptr, prev, out, nullptr, nullptr, nullptr);
}
} // namespace routed

extern "C" void solution(
    const __nv_bfloat16 *x, const int *indice, const float *probs, const int *tokens_per_expert,
    const __nv_bfloat16 *w1, const __nv_bfloat16 *w2, const __nv_bfloat16 *dy,
    const float *dw1_prev, const float *dw2_prev, __nv_bfloat16 *y, __nv_bfloat16 *dx,
    float *dprobs, float *dw1, float *dw2, int r, int h, int f, int e, int k) {
    using namespace routed;
    if (!r) {
        cudaMemcpyAsync(dw1, dw1_prev, (size_t)e * 2 * f * h * sizeof(float), cudaMemcpyDeviceToDevice);
        cudaMemcpyAsync(dw2, dw2_prev, (size_t)e * h * f * sizeof(float), cudaMemcpyDeviceToDevice);
        return;
    }
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(multiply<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, STAGES * BYTES);
        cudaFuncSetAttribute(multiply<false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, STAGES * BYTES);
        cudaFuncSetAttribute(multiply<true, false>,  cudaFuncAttributeMaxDynamicSharedMemorySize, STAGES * BYTES);
        configured = true;
    }
    Arena layout = {nullptr, 0};
    Scratch plan(layout, r, h, f, e);
    static byte *memory = nullptr;
    static size_t capacity = 0;
    if (layout.at > capacity) {
        if (memory) cudaFree(memory);
        memory = nullptr;
        capacity = 0;
        if (cudaMalloc(&memory, layout.at) != cudaSuccess) return;
        capacity = layout.at;
    }
    Arena arena = {memory, 0};
    Scratch ws(arena, r, h, f, e);

    segments<<<1, 1>>>(tokens_per_expert, ws.seg, ws.wgrad_order, e);
    cudaMemsetAsync(dprobs, 0, (size_t)r * sizeof(float));
    zero_tail<<<workers() * 2, 256>>>(ws.seg, e, y, dx, r, h);

    prepare_weights(w1, ws.w1, ws.w1t, e, 2 * f, h);
    prepare_weights(w2, ws.w2, ws.w2t, e, h, f);

    int tiles = divup(r, 128) + e;
    pack_both<INPUT_X><<<dim3(divup(h, 128), tiles), 256>>>(
        x, nullptr, nullptr, ws.activ, ws.x_t, ws.seg, e, r, h);
    forward_mm(ws.w1, ws.pre, ws, r, h, 2 * f, e);

    pack_both<ACTIVATED><<<dim3(divup(f, 128), tiles), 256>>>(
        ws.pre, nullptr, nullptr, ws.activ, ws.a_t, ws.seg, e, r, f);
    forward_fc2_fused(ws.w2, y, dy, probs, dprobs, ws, r, f, h, e);

    pack_both<ROUTED_GRAD><<<dim3(divup(h, 128), tiles), 256>>>(
        dy, nullptr, probs, ws.activ, ws.dz_t, ws.seg, e, r, h);
    forward_mm(ws.w2t, ws.da, ws, r, h, f, e);

    pack_both<ACTIVATION_GRAD><<<dim3(divup(2 * f, 128), tiles), 256>>>(
        ws.pre, ws.da, nullptr, ws.activ, ws.dpre_t, ws.seg, e, r, 2 * f);
    forward_mm(ws.w1t, dx, ws, r, 2 * f, h, e);

    weight_grad(ws.dz_t, ws.a_t, dw2_prev, dw2, ws, h, f, e);
    weight_grad(ws.dpre_t, ws.x_t, dw1_prev, dw1, ws, 2 * f, h, e);
}