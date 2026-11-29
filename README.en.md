# Ubiquant LLM Performance Optimization Challenge · Preliminary Round

[中文](README.md) | English

This repository archives the five GPU kernel problems from the [IQuest preliminary round](https://competition.iquestlab.com/contests/preliminary-round). Each problem directory contains the original statement in Chinese, the highest-scoring submission, and its per-case benchmark results on the NVIDIA H20.

## Contents

- [Competition overview](#competition-overview)
- [Results](#results)
- [A · Fused Grouped GEMM and SwiGLU Backward](#problem-a)
- [B · Sink Attention](#problem-b)
- [C · ISA Block-Mean Indexer](#problem-c)
- [D · Batch-Invariant GQA](#problem-d)
- [E · FP8 MoE Forward and Backward](#problem-e)
- [Repository layout](#repository-layout)
- [License and benchmark data](#license-and-benchmark-data)

## Competition overview

| | Details |
|---|---|
| Schedule | November 29, 2026, 10:00–18:00 Beijing time (UTC+8), eight hours |
| Problems | Five (A–E), worth 6,000 base points and up to 9,000 points |
| Hardware | One NVIDIA H20 GPU (Hopper, `sm_90a`) with 32 GiB of available device memory |
| Languages | CUDA C++, Triton, and CuTe DSL |
| Submissions | Up to 100 per team. Each evaluation had a five-minute time limit, extended to ten minutes for E. |
| Participation | 379 accounts on the leaderboard. The numbers scoring on A through E were 372, 356, 342, 337, and 331, respectively. |

**Scoring.** For a problem with `N` benchmark cases, each case carries equal weight. The organizers published a fixed baseline time for each case. Matching the baseline on every case earns the base score. Running at least 1.5× as fast on every case earns the maximum.

```text
score = round_half_up((base_score / N) × Σ_i min(1.5, baselineMs_i / runTime_i), 4)
```

`runTime` is the median of 100 GPU timings measured with CUDA events after warm-up.

**Kernel restrictions.** Submissions had to implement their own kernels. The rules prohibited `tl.sort` and `tl.topk` in Triton, and PyTorch, dynamic code execution, file access, and subprocesses in Python kernels. CUDA submissions could not use Thrust, `std::sort`, `std::stable_sort`, or `qsort`. Kernels had to recompute any scheduling metadata derived from device input values on each call. They could reuse workspace and descriptors determined solely by shapes, constants, or addresses. Individual problems had additional requirements, including single-kernel fusion for A and bitwise batch invariance for D.

## Results

| Problem | Task | Difficulty | Language | Score | Base | Maximum | Rank | Submissions |
|:--:|---|:--:|---|---:|---:|---:|---:|---:|
| [A](#problem-a) | Fused Grouped GEMM and SwiGLU Backward | `HARD` | Triton | **939.8037** | 1000 | 1500 | 143 / 379 | 9 |
| [B](#problem-b) | Sink Attention | `EXPERT` | Triton | **649.7664** | 1000 | 1500 | 207 / 379 | 13 |
| [C](#problem-c) | ISA Block-Mean Indexer | `EXPERT` | CUDA C++ | **982.4220** | 1500 | 2250 | 163 / 379 | 25 |
| [D](#problem-d) | Batch-Invariant GQA | `EXPERT` | CUDA C++ | **732.3626** | 1000 | 1500 | 170 / 379 | 7 |
| [E](#problem-e) | FP8 MoE Forward and Backward | `EXPERT` | CUDA C++ | **952.0145** | 1500 | 2250 | 202 / 379 | 21 |
| | **Total** | | | **4256.3692** | 6000 | **9000** | **173 / 379** | 75 |

The final score was **4256.3692 / 9000**, placing **173rd of 379**. First place scored 6916.7114. The adjacent entries scored 4272.1046 (172nd) and 4249.9767 (174th).

Of 75 submissions, 65 passed all correctness checks and earned a score. The table lists the best submission for each problem. The standings and scores were recorded at 18:06 Beijing time on November 29, 2026, six minutes after the contest closed.

<a id="problem-a"></a>

## A · Fused Grouped GEMM and SwiGLU Backward

[`A-swiglu-backward/`](A-swiglu-backward/) · Triton · **939.8037 / 1500** (base 1000) · 143rd of 379 · 9 submissions

**Task.** This stage of a mixture-of-experts (MoE) backward pass takes `dy` grouped by expert, each expert's FC2 weights `wd`, and the SwiGLU inputs `p` and `u`. A single kernel must compute `D_e = dy @ wd[e]ᵀ`, apply the SwiGLU backward pass, and write `dp` and `du`. The intermediate `D` must stay on chip. The eight cases combine two (H, I) shapes, (1536, 1536) and (3072, 2560), with two expert-load distributions (nearly uniform or highly skewed) and two average loads (256 or 2048 tokens per expert).

**Implementation**

- Each Triton program reads `cu_seqlens` and uses `tl.cumsum` to pack the experts' row tiles into a contiguous range of IDs. Empty experts take no tiles. The grid launches at most `M // BM + E` programs, and surplus programs return immediately.
- Groups of eight row tiles (GM = 8) reuse the same column tile of W, improving L2 cache locality.
- TMA `TensorDescriptor` loads feed DY and W into `tl.dot` (WGMMA on Hopper). The FP32 accumulator stays in registers for the epilogue.
- At 512 or more tokens per expert on average, the kernel uses (BM, BN, BK) = (64, 128, 64). For smaller experts it uses BM = 32 and enables `SWAP_AB` to compute W @ DYᵀ. The transposed accumulator preserves the native WGMMA shape and reduces padding.
- The epilogue computes `S = sigmoid(p)` and `V = p·S` in registers, then writes `du = D·V` followed by `dp = D·u·(S + V(1−S))`. Loads of `p` and `u` and the output stores use `eviction_policy="evict_first"` to keep W in L2.
- The only state cached across calls is the TMA descriptors, which depend solely on pointer addresses and shapes.

| Case | Baseline | Measured | Baseline ÷ measured | Points |
|---|---:|---:|---:|---:|
| `shape-a-near_uniform-avg256` | 294.0 μs | 313.2 μs | 0.9386 | 117.3306 |
| `shape-a-near_uniform-avg2048` | 2.123 ms | 2.232 ms | 0.9511 | 118.8922 |
| `shape-a-very_skewed-avg256` | 296.6 μs | 315.2 μs | 0.9408 | 117.6015 |
| `shape-a-very_skewed-avg2048` | 2.132 ms | 2.236 ms | 0.9538 | 119.2227 |
| `shape-b-near_uniform-avg256` | 954.8 μs | 1.000 ms | 0.9547 | 119.3432 |
| `shape-b-near_uniform-avg2048` | 6.759 ms | 7.406 ms | 0.9127 | 114.0923 |
| `shape-b-very_skewed-avg256` | 959.6 μs | 1.007 ms | 0.9527 | 119.0936 |
| `shape-b-very_skewed-avg2048` | 6.787 ms | 7.427 ms | 0.9138 | 114.2277 |

The [14:28 submission](https://competition.iquestlab.com/submissions/cmx1gjnl9jnu6v20ajhrfcmpm) passed all eight scored cases in 21.94 ms of total GPU time. All eight ran slower than baseline. All submission times below are also Beijing time on November 29, 2026.

<a id="problem-b"></a>

## B · Sink Attention

[`B-sink-attention/`](B-sink-attention/) · Triton · **649.7664 / 1500** (base 1000) · 207th of 379 · 13 submissions

**Task.** Compute variable-length causal attention. Each KV head has eight extra sink keys shared across all sequences. These keys are always visible and their values are zero. The forward kernel must include them in the online softmax and return both the output `out` and the log-sum-exp `lse`. The six cases include batches of 64 fixed- or variable-length sequences at head dimension 64, and sequences around 4K or 8K tokens at head dimensions 128 and 256.

**Implementation**

- The FlashAttention-style kernel computes the eight sink scores first, padding to 16 columns for `tl.dot`. The scores initialize the row maximum and denominator. Each subsequent KV tile updates the running softmax over ordinary keys. The outputs are `O = acc / den` and `LSE = ln(2) · (peak + log2(den))`.
- All exponentials use `exp2`. The attention scale already includes `log2(e) · d^(−1/2)`.
- Fully visible KV tiles need no mask. The remaining tiles use a bottom-right-aligned causal mask, so query `i` can see key `j` when `j ≤ i + Lk − Lq`.
- The `_attention` path uses M = 64, N = 64 and four warps for D = 64, or M = 128, N = 64 and eight warps for D = 128. TMA descriptors load K and V.
- For D = 256, `_attention_fwd` processes ordinary keys first. It then merges the sink scores, rescaling by `exp2(peak − merged_peak)`. The KV loop uses `tl.range(num_stages=…)` for software pipelining. When `batch == 1`, the kernel also uses a TMA store for the output.
- When `total_k == 0`, `_sink_only` writes zero to O and computes LSE from the sinks alone. The mapping `g = h // (Hq / Hkv)` supports MHA, GQA, and MQA.

| Case | Baseline | Measured | Baseline ÷ measured | Points |
|---|---:|---:|---:|---:|
| `prefill_b64_s128_d64` | 89.63 μs | 116.6 μs | 0.7684 | 128.0736 |
| `prefill_b64_short_varlen_d64` | 125.9 μs | 166.5 μs | 0.7564 | 126.0719 |
| `prefill_b1_s4096_d128` | 1.011 ms | 1.707 ms | 0.5925 | 98.7444 |
| `prefill_b1_s8192_d128` | 3.611 ms | 6.337 ms | 0.5699 | 94.9890 |
| `prefill_b1_s4097_d256` | 2.071 ms | 3.325 ms | 0.6229 | 103.8124 |
| `prefill_b1_s8191_d256` | 7.179 ms | 12.20 ms | 0.5885 | 98.0751 |

The [14:20 submission](https://competition.iquestlab.com/submissions/cmx1g9rcpj6rab4kcxi39ngpy) passed all six scored cases in 23.85 ms of total GPU time. All six ran slower than baseline.

<a id="problem-c"></a>

## C · ISA Block-Mean Indexer

[`C-isa-block-mean-indexer/`](C-isa-block-mean-indexer/) · CUDA C++ · **982.4220 / 2250** (base 1500) · 163rd of 379 · 25 submissions

**Task.** Implement the indexer for Indexer-based Sparse Attention (ISA). Project the new tokens, then apply RMSNorm and partial RoPE. Average the raw cached keys in blocks of four tokens, accumulating in FP32 and rounding back to BF16 before normalization and RoPE. Score each block with `Σ_h relu(q·k)`. Keep the most recent 32 blocks and select up to 512 more by score, breaking ties in favor of the smaller block ID. Expand the selected blocks into token IDs in ascending order. The dimensions are E = 3072, H = 8, and D = 128. The four cases cover 8K prefill, 32K chunked prefill, and decoding with 16K and 128K contexts.

**Implementation**

- A series of kernels builds the RoPE angle table (`angles`), computes projections and scores, then selects and expands blocks (`select_blocks` or `select_planes`). A single reusable workspace grows on demand.
- Projection and scoring share the `tensor_product` WGMMA template. It double-buffers 128-byte XOR-swizzled tiles with `cp.async`. On Hopper it uses `wgmma.mma_async.m64n128k16`, with an `mma.sync` fallback. During scoring, warp shuffles reduce across eight heads after ReLU, keeping the intermediate FP32 score matrix out of global memory.
- Only full blocks competing for the 512 slots need scores. The fixed suffix of 32 recent blocks and the final causally truncated block skip scoring. When a query can see at most 544 blocks, `emit_all` writes them directly.
- For decoding with `Tq ≤ 8`, the preferred `clustered_query` path groups eight CTAs into a thread-block cluster. A three-stage TMA pipeline uses mbarriers and WGMMA, then combines split-K partial sums through distributed shared memory. Next, `factorized_decode` constructs and scores block keys in registers and shared memory, avoiding a separate key buffer.
- For top-K selection, `select_blocks` examines the BF16 score bits from high to low. A 512-bin histogram locates the bin containing the 512th score. Warp ballots and prefix counts resolve ties by block ID. For small decode cases, `select_planes` packs scores into bit planes and uses a single warp to find the threshold in 15 steps.
- The kernel writes four token IDs at a time as an `int4` and fills in the fixed suffix in the same pass.

| Case | Baseline | Measured | Baseline ÷ measured | Points |
|---|---:|---:|---:|---:|
| `prefill_8k` | 400.7 μs | 627.1 μs | 0.6390 | 239.6192 |
| `prefill_chunk_8k_32k` | 1.048 ms | 1.946 ms | 0.5383 | 201.8499 |
| `decode_b8_16k` | 42.56 μs | 50.08 μs | 0.8498 | 318.6875 |
| `decode_b32_128k` | 404.5 μs | 682.5 μs | 0.5927 | 222.2655 |

The [12:55 submission](https://competition.iquestlab.com/submissions/cmx1d85vwfpnrrebcvs81d1rq) passed all four scored cases in 3.306 ms of total GPU time. All four ran slower than baseline.

<a id="problem-d"></a>

## D · Batch-Invariant GQA

[`D-batch-invariant-gqa/`](D-batch-invariant-gqa/) · CUDA C++ · **732.3626 / 1500** (base 1000) · 170th of 379 · 7 submissions

**Task.** Compute causal grouped-query attention for vLLM continuous batching, with head dimension 128 and six query heads per KV head. For a given logical query, `O` and `LSE` must match the standalone full request byte for byte, including the sign of zero. This holds when requests run alone, in a mixed decode/prefill batch, or as part of a chunked prefill. The outputs must also meet accuracy thresholds against an FP64 reference. The eight benchmark cases cover decode, prefill, and mixed workloads with batch sizes below eight.

**Implementation**

- Single-query requests marked `is_decode` use split-K. The `short_partition` or `decode_partition` kernel computes partial results, and `decode_finish` merges them in a fixed order in FP32. Every prefill chunk uses the same `prefill` kernel, including a final chunk containing a single query.
- For prefill, one CTA handles 64 queries for one head. It loads K and V with `cp.async` into two panels with a 128-byte swizzle. Hand-built WGMMA descriptors drive QKᵀ and P·V (`m64n64k16` and `m64n128k16`).
- For decode, the six query heads form matrix rows or columns for the tensor-core products K × Qᵀ and Vᵀ × P. For long KV sequences, the visible length determines a split width of 64, 128, or 256, avoiding cross-warp vector merges.
- Query and key tiles are anchored to offsets within each request. Rounding P to BF16 always occurs at the same tile or split boundaries. The online softmax rounds row maxima upward to multiples of eight in log₂ space, giving exact powers of two for rescaling. Most tiles need no rescaling.
- An optional INT8 QKᵀ path uses per-vector symmetric quantization for Q and K. Rows with squared cosine similarity below 0.9998 or mean square above 3 fall back to BF16. Both variants launch, and a per-row mask determines which one writes the result.

| Case | Baseline | Measured | Baseline ÷ measured | Points |
|---|---:|---:|---:|---:|
| `decode_b2_k512` | 12.96 μs | 12.83 μs | 1.0100 | 126.2469 |
| `decode_b1_k8192` | 22.34 μs | 30.03 μs | 0.7437 | 92.9675 |
| `decode_b1_k65536` | 92.03 μs | 109.1 μs | 0.8438 | 105.4706 |
| `decode_b4_varlen` | 155.7 μs | 200.6 μs | 0.7762 | 97.0270 |
| `mixed_decode_prefill4096` | 2.787 ms | 5.024 ms | 0.5547 | 69.3399 |
| `mixed_decode_dominant` | 164.9 μs | 219.8 μs | 0.7503 | 93.7865 |
| `prefill_b1_q8192` | 3.982 ms | 6.752 ms | 0.5897 | 73.7135 |
| `prefill_b4_q2048` | 6.229 ms | 10.55 ms | 0.5905 | 73.8106 |

The [11:50 submission](https://competition.iquestlab.com/submissions/cmx1awvyncbblv20ahbqz5fbb) passed all eight scored cases in 22.90 ms of total GPU time. Only `decode_b2_k512` beat baseline, at 12.83 μs against 12.96 μs.

<a id="problem-e"></a>

## E · FP8 MoE Forward and Backward

[`E-fp8-moe-training/`](E-fp8-moe-training/) · CUDA C++ · **952.0145 / 2250** (base 1500) · 202nd of 379 · 21 submissions

**Task.** Implement the forward and backward passes of a routed expert MLP between DeepEP dispatch and combine. The forward pass runs FC1 with interleaved gate and up columns, applies SiTU-GLU, runs FC2, and weights the result by the routing probability to produce `y`. The backward pass returns `dx` and `dprobs`, and accumulates `dw1` and `dw2` into `prev`. All six grouped GEMMs must use blockwise FP8 (E4M3FN), with 1×128 scale blocks for activations and gradients and 128×128 blocks for weights. The other operations use BF16 or FP32. The 49,152 rows are grouped by expert. The four cases pair two matrix shapes with uniform or hot-expert routing.

**Implementation**

- All six GEMMs (FC1, FC2, two input-gradient products, and two weight-gradient products) share `multiply`, a persistent, warp-specialized WGMMA kernel written in CUDA and inline PTX. Its grid has one CTA per SM. The implementation has no CUTLASS dependency.
- A producer warp transfers FP8 tiles with TMA (`cp.async.bulk`) into a five-stage ring buffer synchronized by mbarriers. Two consumer warpgroups execute `wgmma.mma_async.m64n64k32.f32.e4m3.e4m3`. The kernel uses `setmaxnreg` to allocate 40 registers per producer thread and 232 per consumer thread.
- Within each block of 128 along K, the kernel accumulates in FP32. At the block boundary it applies `acc = fmaf(acc_block, scaleA·scaleB, acc)`. The producer precomputes the scale product, leaving one `fmaf` per element for the consumer. Two interleaved WGMMA chains overlap rescaling one half with matrix multiplication on the other.
- Quantization produces two layouts in one pass. Weights are transposed through shared memory to produce both the original and transposed (K-major) FP8 copies. For activations, `pack_both` emits a `[k-block][row][128]` layout for the forward and input-gradient products, plus a token-major layout for weight gradients. The 128-row blocks start afresh at each expert boundary.
- The quantization kernels also compute the SiTU-GLU forward and backward operations and `dz = probs·dy`. The FC2 epilogue computes `y = probs·z` and reduces the unrounded FP32 `z` for `dprobs`, eliminating a separate `z` buffer.
- A single-thread `segments` kernel builds a prefix table of tile counts by expert. Each CTA uses binary search to locate its expert. The weight-gradient pass processes experts in descending order of row count.

| Case | Baseline | Measured | Baseline ÷ measured | Points |
|---|---:|---:|---:|---:|
| `train-A-uniform` | 7.767 ms | 12.14 ms | 0.6397 | 239.8932 |
| `train-A-hot` | 7.688 ms | 12.20 ms | 0.6301 | 236.2728 |
| `train-B-uniform` | 25.43 ms | 40.04 ms | 0.6350 | 238.1321 |
| `train-B-hot` | 25.36 ms | 40.01 ms | 0.6339 | 237.7165 |

The [13:32 submission](https://competition.iquestlab.com/submissions/cmx1ekavwhaqv9amcuk2m6rqm) passed all four scored cases in 104.4 ms of total GPU time. All four ran slower than baseline.

## Repository layout

Each problem directory contains the original problem statement and editorial notes (`problem.md`), the best submission as entered (`solution.py` for Triton or `solution.cu` for CUDA C++), and the per-case measurements for that submission (`metrics.json`).

```text
.
├── A-swiglu-backward/
│   ├── problem.md
│   ├── solution.py
│   └── metrics.json
├── B-sink-attention/
├── C-isa-block-mean-indexer/
├── D-batch-invariant-gqa/
├── E-fp8-moe-training/
├── README.md
├── README.en.md
└── LICENSE
```

## License and benchmark data

The code is distributed under the [MIT License](LICENSE). The organizers retain copyright in the problem statements. The copies in `problem.md` are archived for study and discussion and are outside the scope of the MIT License.

The organizers supplied the fixed baseline times. All reported scores come from the competition platform. The evaluator and data generator are unavailable in this repository.
