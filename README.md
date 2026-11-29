# 九坤大模型性能优化挑战赛 · 初赛题解存档

> IQuest Competition · `preliminary-round` · NVIDIA H20 · Triton / CUDA C++

本仓库收录了我在九坤大模型性能优化挑战赛初赛（[IQuest Competition · preliminary-round](https://competition.iquestlab.com/contests/preliminary-round)）中 5 道题的**题面、最佳提交代码与逐用例成绩**，用于存档与交流。

*English: archive of my solutions to the 5 GPU-kernel problems of the Ubiquant LLM performance-optimization challenge (preliminary round) — original statements, my best submitted Triton / CUDA C++ kernels for NVIDIA H20, and per-case benchmark results.*

## 目录

- [比赛概况](#比赛概况)
- [成绩总览](#成绩总览)
- [题 A · Grouped GEMM + SwiGLU 反向融合](#problem-a)
- [题 B · Sink Attention](#problem-b)
- [题 C · ISA Block-Mean Indexer](#problem-c)
- [题 D · Batch-invariant GQA](#problem-d)
- [题 E · FP8 MoE 正反向加速](#problem-e)
- [仓库结构](#仓库结构)
- [声明](#声明)

## 比赛概况

| | |
|---|---|
| 时间 | 2026-11-29 10:00 – 2026-11-29 18:00（北京时间），共 8 小时 |
| 题量 | 5 题（A–E），基础分合计 6000，上限合计 9000 |
| 硬件 | NVIDIA **H20**（Hopper，sm_90a），单卡 32 GiB 显存 |
| 语言 | CUDA C++ / Triton / CuTe DSL |
| 提交 | 每队上限 100 次；每次评测限时 5 分钟（题 E 为 10 分钟） |
| 参赛规模 | 排名榜共 378 个账号；各题有得分的账号数 题 A 370、题 B 352、题 C 335、题 D 332、题 E 325 |

**计分。** 每题的每个性能用例有一个主办方公布的固定基准耗时 `baselineMs`，按相对速度计分，各用例等权，加速比封顶 1.5×：

```text
score = round_half_up( (基础分 / N) × Σ_i min(1.5, baselineMs_i / runTime_i), 4 )
```

与基准同速得基础分，全部快 1.5 倍得上限；`runTime` 为预热后 100 个 GPU 时间样本（CUDA Event）的中位数。

**主要限制。** 必须用自己的 kernel 完成计算：Triton 禁用 `tl.sort` / `tl.topk`；Python kernel 禁用 PyTorch、动态代码执行、文件与子进程；CUDA 禁用 Thrust、`std::sort` / `std::stable_sort` / `qsort`。由设备输入内容派生的调度元数据必须在当次调用内生成，只允许跨调用复用 workspace 和仅由形状 / 常量 / 地址决定的描述信息。各题另有自己的约束（如题 A 要求单 kernel 融合、题 D 要求逐位 batch-invariant），见题面。

## 成绩总览

| 题号 | 题目 | 难度 | 语言 | 得分 | 基础分 | 上限 | 单题名次 | 提交次数 |
|:--:|---|:--:|---|---:|---:|---:|---:|---:|
| [A](#problem-a) | Grouped GEMM + SwiGLU 反向融合 | `HARD` | Triton | **939.8037** | 1000 | 1500 | 138 / 378 | 9 |
| [B](#problem-b) | Sink Attention | `EXPERT` | Triton | **649.7664** | 1000 | 1500 | 196 / 378 | 13 |
| [C](#problem-c) | ISA Block-Mean Indexer | `EXPERT` | CUDA C++ | **982.4220** | 1500 | 2250 | 153 / 378 | 25 |
| [D](#problem-d) | Batch-invariant GQA | `EXPERT` | CUDA C++ | **732.3626** | 1000 | 1500 | 159 / 378 | 7 |
| [E](#problem-e) | FP8 MoE 正反向加速 | `EXPERT` | CUDA C++ | **952.0145** | 1500 | 2250 | 196 / 378 | 21 |
| | **合计** | | | **4256.3692** | 6000 | **9000** | **162 / 378** | 75 |

- **总分 4256.3692 / 9000，排名 162 / 378**（第 1 名 6845.2694 分，第 161 名 4260.4988 分，第 163 名 4254.8993 分）。
- 共提交 75 次，其中 65 次通过全部正确性检查并计分；上表取每题的最高分。
- ⚠️ 排名为 **2026-11-29 17:17（北京时间）** 的快照，当时比赛仍在进行（2026-11-29 18:00:00 结束），最终名次可能略有变化；分数为最终成绩（此后未再提交）。

<a id="problem-a"></a>

## 题 A · Grouped GEMM + SwiGLU 反向融合

[`A-swiglu-backward/`](A-swiglu-backward/) · Triton · **939.8037 / 1500**（基础分 1000） · 单题 138 / 378 · 9 次提交

**题意。** MoE 反向的一环：输入已按专家排好序的 `dy`、各专家 FC2 权重 `wd`，以及 SwiGLU 的两个输入 `p`、`u`。要求在**单个 kernel** 内完成各专家的 GEMM `D_e = dy @ wd[e]ᵀ` 与 SwiGLU 反向并写出 `dp`、`du`，中间量 D 只能留在片上。8 个性能用例 = 两组 H/I 尺寸（1536/1536、3072/2560）× 近似均匀 / 严重倾斜的专家分布 × 平均 256 / 2048 tokens/专家。

**实现要点。**

- 单 kernel 完成全部计算：每个 program 自行读取 `cu_seqlens` 并做 `tl.cumsum`，把各专家的行 tile「紧致打包」成连续编号（空专家天然被跳过，多余的 program 直接退出），grid 只需按 `M // BM + E` 的上界启动。
- tile 按组优先（GM = 8）排序，让同一组行 tile 复用 W 的同一列块，提高 L2 命中率。
- GEMM 用 TMA `TensorDescriptor` 加载 DY / W 并走 `tl.dot`（Hopper 上即 WGMMA），FP32 累加器留在寄存器里直接进入 epilogue。
- 按平均每专家 token 数切换两套配置：≥ 512 用 (BM, BN, BK) = (64, 128, 64)；< 512 用 BM = 32 并开启 `SWAP_AB`（改为计算 W @ DYᵀ 得到转置的累加器），既保持原生 WGMMA 形状又减少小专家的 padding 浪费。
- Epilogue 在寄存器内计算 `S = sigmoid(p)`、`V = p·S`，先写 `du = D·V`，再写 `dp = D·u·(S + V(1−S))`；`p` / `u` 的读取和输出写入都用 `eviction_policy="evict_first"`，避免把 L2 中的 W 挤出去。
- 跨调用只缓存 TMA descriptor（仅由指针地址与形状决定），符合「不得缓存数据相关状态」的规则。

| 用例 | baseline | 实测 | baseline ÷ 实测 | 得分 |
|---|---:|---:|---:|---:|
| `shape-a-near_uniform-avg256` | 294.0 μs | 313.2 μs | 0.9386 | 117.3306 |
| `shape-a-near_uniform-avg2048` | 2.123 ms | 2.232 ms | 0.9511 | 118.8922 |
| `shape-a-very_skewed-avg256` | 296.6 μs | 315.2 μs | 0.9408 | 117.6015 |
| `shape-a-very_skewed-avg2048` | 2.132 ms | 2.236 ms | 0.9538 | 119.2227 |
| `shape-b-near_uniform-avg256` | 954.8 μs | 1.000 ms | 0.9547 | 119.3432 |
| `shape-b-near_uniform-avg2048` | 6.759 ms | 7.406 ms | 0.9127 | 114.0923 |
| `shape-b-very_skewed-avg256` | 959.6 μs | 1.007 ms | 0.9527 | 119.0936 |
| `shape-b-very_skewed-avg2048` | 6.787 ms | 7.427 ms | 0.9138 | 114.2277 |

提交 [`cmx1gjnl9jnu6v20ajhrfcmpm`](https://competition.iquestlab.com/submissions/cmx1gjnl9jnu6v20ajhrfcmpm)（2026-11-29 14:28 北京时间）：8/8 个计分用例通过，合计 GPU 耗时 21.94 ms；8 个用例全部慢于 baseline（baseline ÷ 实测 < 1）。

<a id="problem-b"></a>

## 题 B · Sink Attention

[`B-sink-attention/`](B-sink-attention/) · Triton · **649.7664 / 1500**（基础分 1000） · 单题 196 / 378 · 13 次提交

**题意。** 变长 causal attention 前向，每个 KV head 额外有 8 个所有序列共享的 sink key（value 为 0、恒可见），要把 sink 融进 online softmax，并同时输出 `out` 与 `lse`。6 个性能用例：D=64 的 64 条序列（定长 / 变长），以及 D=128 / 256 的 4K、8K 长序列。

**实现要点。**

- Flash-Attention 式 online softmax，8 个 sink 的分数直接并入归一化统计量：先算 sink 分数（补齐到 16 列以便 `tl.dot`）得到初始的行最大值与行和，再沿 KV 分块累加普通 key；最后 `O = acc / den`，`LSE = ln2 · (peak + log2(den))`。
- 指数统一用 `exp2`，把 `log2(e) · d^(−1/2)` 预先折进 scale。
- KV 循环拆成两段：无需 mask 的整块（只需更新行最大值）与带因果 mask 的尾块（右下对齐 causal，可见 `j ≤ i + Lk − Lq`）。
- 按 head dim 分派：D = 64 用 M=64 / N=64、4 warps；D = 128 用 M=128 / N=64、8 warps（`_attention`）；K / V 用 TMA descriptor 加载。
- D = 256 走 `_attention_fwd`：先跑完 KV 循环再合并 sink（用 `exp2(peak − merged_peak)` 重标定），KV 循环用 `tl.range(num_stages=…)` 做软件流水；`batch == 1` 时输出走 TMA store。
- 边界：`total_k == 0` 时用 `_sink_only` kernel 直接写 `O = 0` 与仅含 sink 的 LSE；GQA 映射 `g = h // (Hq / Hkv)`，同时覆盖 MHA / GQA / MQA。

| 用例 | baseline | 实测 | baseline ÷ 实测 | 得分 |
|---|---:|---:|---:|---:|
| `prefill_b64_s128_d64` | 89.63 μs | 116.6 μs | 0.7684 | 128.0736 |
| `prefill_b64_short_varlen_d64` | 125.9 μs | 166.5 μs | 0.7564 | 126.0719 |
| `prefill_b1_s4096_d128` | 1.011 ms | 1.707 ms | 0.5925 | 98.7444 |
| `prefill_b1_s8192_d128` | 3.611 ms | 6.337 ms | 0.5699 | 94.9890 |
| `prefill_b1_s4097_d256` | 2.071 ms | 3.325 ms | 0.6229 | 103.8124 |
| `prefill_b1_s8191_d256` | 7.179 ms | 12.20 ms | 0.5885 | 98.0751 |

提交 [`cmx1g9rcpj6rab4kcxi39ngpy`](https://competition.iquestlab.com/submissions/cmx1g9rcpj6rab4kcxi39ngpy)（2026-11-29 14:20 北京时间）：6/6 个计分用例通过，合计 GPU 耗时 23.85 ms；6 个用例全部慢于 baseline（baseline ÷ 实测 < 1）。

<a id="problem-c"></a>

## 题 C · ISA Block-Mean Indexer

[`C-isa-block-mean-indexer/`](C-isa-block-mean-indexer/) · CUDA C++ · **982.4220 / 2250**（基础分 1500） · 单题 153 / 378 · 25 次提交

**题意。** ISA（Indexer-based Sparse Attention）的 indexer 部分：对新 token 做投影 → RMSNorm + partial RoPE → 把缓存的原始 key 每 4 个 token 求块均值（FP32 累加后回舍 BF16）再归一化、加 RoPE → `Σ_h relu(q·k)` 打分 → 在块粒度做 top-544 选择（最近 32 块必选 + 512 个竞争名额，同分取块号小者）→ 展开为升序 token id 写出。规模为 E=3072、H=8、D=128；4 个用例覆盖 8K prefill、32K chunked prefill、16K / 128K 长上下文 decode。

**实现要点。**

- 多 kernel 流水：RoPE 角度表（`angles`）→ 投影 / 打分 → 选择并展开（`select_blocks` / `select_planes`）；只用一块按需增长、跨调用复用的 workspace。
- 投影与打分共用 WGMMA 模板 `tensor_product`：`cp.async` 双缓冲搬运 128B XOR-swizzle 的 tile，Hopper 上走 `wgmma.mma_async.m64n128k16`（否则回退 `mma.sync`）；打分时 ReLU 与 8 个 head 的求和用 warp shuffle 在寄存器内完成，不落 FP32 分数矩阵。
- 只给「需要竞争」的整块打分：最近 32 块的固定后缀与按因果截断的末块从不计算；可见块数 ≤ 544 的 query 无需选择，直接整段输出（`emit_all`）。
- decode（`Tq ≤ 8`）优先走 `clustered_query`：8 个 CTA 组成 thread-block cluster，TMA + mbarrier 三级流水 + WGMMA，split-K 的部分和经 distributed shared memory 合并；随后 `factorized_decode` 在寄存器 / 共享内存里就地构造块 key 并打分，不写 key 缓冲。
- Top-K 不用任何排序库：`select_blocks` 用 512 桶直方图沿 BF16 位模式从高到低开窗，定位第 512 名所在的桶，再用 ballot + 前缀计数处理同分（块号小者优先）；小规模 decode 用 `select_planes`，把分数压成位平面（bit-plane），单个 warp 15 步逐位收敛出阈值。
- 选中的块以 `int4`（一次 4 个 token id）写回，固定后缀一并填充。

| 用例 | baseline | 实测 | baseline ÷ 实测 | 得分 |
|---|---:|---:|---:|---:|
| `prefill_8k` | 400.7 μs | 627.1 μs | 0.6390 | 239.6192 |
| `prefill_chunk_8k_32k` | 1.048 ms | 1.946 ms | 0.5383 | 201.8499 |
| `decode_b8_16k` | 42.56 μs | 50.08 μs | 0.8498 | 318.6875 |
| `decode_b32_128k` | 404.5 μs | 682.5 μs | 0.5927 | 222.2655 |

提交 [`cmx1d85vwfpnrrebcvs81d1rq`](https://competition.iquestlab.com/submissions/cmx1d85vwfpnrrebcvs81d1rq)（2026-11-29 12:55 北京时间）：4/4 个计分用例通过，合计 GPU 耗时 3.306 ms；4 个用例全部慢于 baseline（baseline ÷ 实测 < 1）。

<a id="problem-d"></a>

## 题 D · Batch-invariant GQA

[`D-batch-invariant-gqa/`](D-batch-invariant-gqa/) · CUDA C++ · **732.3626 / 1500**（基础分 1000） · 单题 159 / 378 · 7 次提交

**题意。** vLLM 连续组批场景下的 causal GQA 前向（D=128，GQA 6:1）。核心约束是 **batch-invariant**：同一个逻辑 query 无论单独执行、与 decode / prefill 请求混合组批、还是作为 chunked prefill 的一段，其 `O` 与 `LSE` 都必须与「单独执行完整请求」逐字节一致（区分 ±0，没有容差），同时满足对 FP64 参考的精度门槛。8 个性能用例都是低并发（batch < 8）的 decode / prefill / 混合场景。

**实现要点。**

- 按调度阶段分两条路径：`is_decode` 的单 query 请求走 split-K 解码路径（`short_partition` / `decode_partition` 算各个 split，`decode_finish` 按固定顺序做 FP32 归并）；所有 prefill chunk（包括只剩 1 个 query 的尾段）都走同一个 `prefill` kernel。
- Prefill：一个 CTA 负责一个 head × 64 个 query；K / V 用 `cp.async` 搬入 128B swizzle 的双面板布局，QKᵀ 与 P·V 用手写 descriptor 的 WGMMA（`m64n64k16` / `m64n128k16`）。
- Decode：把 6 个 GQA head 当作矩阵的行 / 列送入 tensor core（`K × Qᵀ`、`Vᵀ × P`），长 KV 按可见长度选 64 / 128 / 256 宽的 split，避免跨 warp 合并向量。
- 逐位不变性的来源：query tile 与 key tile 都锚定在请求自身的偏移上；P → BF16 的舍入点固定在 tile / split 边界；online softmax 的行最大值只向上取到 8 的整数倍（log2 域），重标定因子因此是精确的 2 的幂，多数 tile 无需重标定。
- 可选的 INT8 QKᵀ：对 Q / K 做逐向量的对称量化，带 `cos² < 0.9998` / RMS² > 3 的 unsafe 判定逐行回退到 BF16；INT8 与 BF16 两个变体同时启动，由逐行 mask 决定由谁写出。

| 用例 | baseline | 实测 | baseline ÷ 实测 | 得分 |
|---|---:|---:|---:|---:|
| `decode_b2_k512` | 12.96 μs | 12.83 μs | 1.0100 | 126.2469 |
| `decode_b1_k8192` | 22.34 μs | 30.03 μs | 0.7437 | 92.9675 |
| `decode_b1_k65536` | 92.03 μs | 109.1 μs | 0.8438 | 105.4706 |
| `decode_b4_varlen` | 155.7 μs | 200.6 μs | 0.7762 | 97.0270 |
| `mixed_decode_prefill4096` | 2.787 ms | 5.024 ms | 0.5547 | 69.3399 |
| `mixed_decode_dominant` | 164.9 μs | 219.8 μs | 0.7503 | 93.7865 |
| `prefill_b1_q8192` | 3.982 ms | 6.752 ms | 0.5897 | 73.7135 |
| `prefill_b4_q2048` | 6.229 ms | 10.55 ms | 0.5905 | 73.8106 |

提交 [`cmx1awvyncbblv20ahbqz5fbb`](https://competition.iquestlab.com/submissions/cmx1awvyncbblv20ahbqz5fbb)（2026-11-29 11:50 北京时间）：8/8 个计分用例通过，合计 GPU 耗时 22.90 ms；8 个用例中有 7 个慢于 baseline（baseline ÷ 实测 < 1）。

<a id="problem-e"></a>

## 题 E · FP8 MoE 正反向加速

[`E-fp8-moe-training/`](E-fp8-moe-training/) · CUDA C++ · **952.0145 / 2250**（基础分 1500） · 单题 196 / 378 · 21 次提交

**题意。** DeepEP dispatch 之后、combine 之前的 routed expert MLP 完整正向 + 反向：FC1（gate / up 交替列）→ SiTU-GLU → FC2 → 按路由概率缩放得到 `y`；反向输出 `dx`、`dprobs` 以及在 `prev` 上累加的 `dw1` / `dw2`。6 个 grouped GEMM 必须用 blockwise FP8（E4M3FN；激活 / 梯度 1×128、权重 128×128 分块 scale）加速，其余计算保持 BF16 / FP32。R = 49152 行、按专家排列；两组尺寸 × 均匀 / 热点路由共 4 个用例。

**实现要点。**

- 手写 CUDA + inline PTX，不依赖 CUTLASS：6 个 GEMM（FC1 / FC2、两个 dgrad、两个 wgrad）共用一个持久化（grid = SM 数）、warp-specialized 的 WGMMA kernel `multiply`。
- 每个 GEMM kernel：1 个 producer warp 用 `cp.async.bulk`（TMA）向 5 级 mbarrier 环形缓冲搬运 FP8 tile；2 个 consumer warpgroup 执行 `wgmma.mma_async.m64n64k32.f32.e4m3.e4m3`，并用 `setmaxnreg` 在 producer / consumer 之间重新分配寄存器（40 / 232）。
- 分块 scale：每个 128-K 块内 FP32 累加，块结束后 `acc = fmaf(acc_block, scaleA·scaleB, acc)`；scale 乘积由 producer warp 预先算好，consumer 每个元素只做一次 `fmaf`。两条 WGMMA 链交错发射，使一半的 rescale 与另一半的矩阵乘重叠。
- 量化 kernel 一次产出两种布局：权重量化时经共享内存转置，同时得到正常与转置（k-major）的 FP8 副本；激活量化 `pack_both` 同时产出 `[k-block][row][128]`（前向 / dgrad）和 token-major（wgrad）布局，并在专家边界重新开始 128 行分块。
- SiTU-GLU 正向 / 反向、`dz = probs·dy` 直接融合进量化 kernel；FC2 的 epilogue 顺便算出 `y = probs·z` 与 `dprobs`（对未舍入的 FP32 `z` 做归约），省掉 `z` 缓冲。
- 路由：单线程 `segments` kernel 生成各专家的前缀 tile 表，CTA 用二分查找定位所属专家；wgrad 按行数从大到小的专家顺序处理。

| 用例 | baseline | 实测 | baseline ÷ 实测 | 得分 |
|---|---:|---:|---:|---:|
| `train-A-uniform` | 7.767 ms | 12.14 ms | 0.6397 | 239.8932 |
| `train-A-hot` | 7.688 ms | 12.20 ms | 0.6301 | 236.2728 |
| `train-B-uniform` | 25.43 ms | 40.04 ms | 0.6350 | 238.1321 |
| `train-B-hot` | 25.36 ms | 40.01 ms | 0.6339 | 237.7165 |

提交 [`cmx1ekavwhaqv9amcuk2m6rqm`](https://competition.iquestlab.com/submissions/cmx1ekavwhaqv9amcuk2m6rqm)（2026-11-29 13:32 北京时间）：4/4 个计分用例通过，合计 GPU 耗时 104.4 ms；4 个用例全部慢于 baseline（baseline ÷ 实测 < 1）。

## 仓库结构

```text
.
├── A-swiglu-backward/
│   ├── problem.md      题面原文（Markdown）+ 整理者注
│   ├── solution.py     最佳提交，代码原样未改动（Triton 为 .py，CUDA C++ 为 .cu）
│   └── metrics.json    该提交的逐用例指标
├── B-sink-attention/        （结构同上）
├── C-isa-block-mean-indexer/   （结构同上）
├── D-batch-invariant-gqa/   （结构同上）
├── E-fp8-moe-training/   （结构同上）
├── README.md
└── LICENSE
```

## 声明

- 代码以 [MIT 许可证](LICENSE)开源。**题面文字版权归赛事主办方所有**，`problem.md` 中的题面仅为学习交流目的的存档，不在 MIT 许可范围内。
- 仓库不含评测器或数据生成代码；`baseline` 来自主办方公布的固定值，成绩以平台评测结果为准。
