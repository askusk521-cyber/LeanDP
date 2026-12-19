# `LeanDP` 论文叙事蓝图（Contracts & Approximation Envelopes）

> **核心定位（目标期刊：*JCTC* 或 *Nature Computational Science* Resource/Analysis）**：  
> 与其试图逐行验证每一行 CUDA 代码，或宣称形式化方法能消除 MLIP 相对 DFT 的统计拟合误差，Lean 4 在科学计算软件中的高杠杆角色是：**形式化并机器校验共享数值内核的数学契约与近似误差包络**——显式化隐含前置条件、在形式化过程中暴露边界缺陷并转化为上游补丁、驱动勒贝格零测度边界回归测试，并用定量误差分析替代保守启发式。

## 一、两大审稿人核心质询的诚实回应

1. **质询 A（“MLIP 拟合误差本身有 20–50 meV/Å，抠算子精度有何意义？”）**：
   - 区分**认识论拟合误差**（只要落在保守、对称、$C^2$ 势能类内，Velocity–Verlet 仍具备影子哈密顿量）与**非保守离散算子奇点**（如 `sel` 溢出、非整除双步长拼接、`exp_sw` 截断跳变或 `float32` 细步长差商放大），后者会在长时 MD 中累积能量漂移。
   - 同时诚实承认：**`fp64->fp32` Horner 修复与 `DPA-4c` Sobolev-$H^1$ SVD 均可通过经典数值分析推导，并非必须借助 Lean 4 才能发现**；Lean 4 的价值在于对精确常数（如 $1/46080$、$\sqrt{5}/30000$、$15/4$）、可达性与隐含前置条件给出机器校验，并在形式化审计中发现真实上游缺陷（`PR #6226/#6227/#6254`）。

2. **质询 B（“为何选 Lean 4，而非 SMT/Coq+Flocq/F\*/Isabelle/Python 或 Julia 区间库？”）**：
   - 在正文中增设 **Related Work & Tool Comparison** 对比表：
     - *SMT (`Z3`/`dReal`)*：擅长有界/无量词约束，不擅长高阶组合光滑性（`ContDiffOn`）与 6 阶 ODE 喷流组合；`dReal` 存在较大 C++ 求解器 TCB。
     - *Coq/Rocq (`Flocq`/`Gappa`/`VCFloat2`/`Coq.Interval`), `Isabelle/HOL`, `F\*`*：Coq/Rocq 在**比特级 IEEE-754 浮点验证**上更为成熟（需坦承 Lean 4 目前较弱）；Lean 4 的优势在于 `Mathlib4` 统一的实分析/多变量微积分 + `LeanCert` 二进区间 + 同语言编译可执行检查器。
     - *`mpmath` / `IntervalArithmetic.jl` / `SymPy`*：适合快速原型，但本身未经内核验证，也无法与 $C^k$/对称性/球堆积定理组合。
   - 在 **Limitations & TCB** 中诚实说明：29 个 `.lean` 文件（19,084 LOC）、80 条 `#check` 固定声明（76 条定理 + 1 条 CompCert 式参数化已证健全 `def` `certifySeRFunctional` + 3 条尚未端到端证明的旧版多物种 `def` `CERT-11`/`CERT-17`/`EXE-01`），外加 2 条未固定配套定理；`se_r` 认证器的 8 条显式前提（有限簇无 PBC 晶格求和、`env_protection=0`、`exclude_types=[]`、`use_exp_switch=False`、实数 Horner、编译器/JSON TCB）；Lean 模型与上游 Python/C++/CUDA 的语义鸿沟；`MACE`/`NequIP` 审计属于契约引导的人工源码审计+PyTorch 复现而非 Lean 证明；以及 8 个上游 PR（`deepmd-kit` `#6226/#6227/#6254/#6255` + `ACEsuit/mace` `#1913–#1916`）目前均处于开放未合并状态。

## 二、九图叙事弧线（所有数值严格来自再生 `manifests/*.json`；含 Route 2 新增 `v3_fig8` 与 `v3_fig9`）

| 主图 | 核心命题 | 面板要点（去除夸大与缺陷） |
| --- | --- | --- |
| **Fig. 1** | 算子契约失效 vs 连续光滑性 | (a) 统一单位的力微扰量级谱（区分 `max` 与 `RMSE`）；(b) 截断开关交接与 $s_{\mathrm{ext}}$ 非整除跳变（标注插图横轴）；(c) 有限 `sel` 排序相变（区分能量 $C^0 \setminus C^1$ 折点与力 $C^{-1}$ 跳变）；(d) NVE 对比（使用真实 `fs`/`ps` 横轴，图例不遮挡曲线，移除未重缩放 `gr /= nnei` 的混淆算例）。 |
| **Fig. 2** | 四代光滑阶梯与无权重级联 `RMSNorm` 标度 | (a) $C^2 \setminus C^3$ 五次开关 vs $C^3 \setminus C^4$ `C3CutoffEnvelope(p=5)`（使用精确三阶导 $-1680 u^2(1-u)(2-8u+7u^2)$ 并标明归一化系数）；(b) 级联深度 $H=1..3$ 曲率标度（`SPEC-14`）；(c)–(d) 明确标注为 320 步一维谐振势阱随机权重玩具二聚体，同时说明 `DPA-4 v1.5` 与 `DPA-4c` 均达到积分器底噪。 |
| **Fig. 3** | 二进力包络紧致度与两项离线表合成改进 | (a) 透明展示全部 4 个冻结模型（`Cu se_r` vs 3 个 `se_e2_a`）的真实保守比，不把单模型最优比贴在另一模型曲线上；(b) `fp64->fp32` 离线 Horner 合成消除细步长 `1/h` 放大（同时标注默认步长 `0.01` 与最优步长对比）；(c) `DPA-4c` 物理域 Sobolev-$H^1$ 低秩表（同时对比 `PR #6255` 归一化变体、无缩放变体与同步长全秩 `fp32`，并诚实披露认证界宽松度）；(d) `DPA-4c` 查表体积（`KiB`，拆分步长粗化与低秩压缩贡献，诚实对比 L1/SMEM `128 KiB` 与 L2 `96 MiB`）。 |
| **Fig. 4** | 33 模型跨代审计（区分外部社区模型与作者自有玩具模型） | (a) 按代际与来源分组（外部社区 vs `deepmodeling` 测试夹具 vs 作者 4 个 `Frozen-*` 模型）；(b) 有限 `sel` 临界密度比（明确 `<1.15` 与 `<1.35` 统计）；(c) `DPA-4` `RMSNorm` **静态架构公式**审计（对发散的 `edge_norm=True` 明确绘制截断 `∞` 标记柱而非空白）；(d) `fp64->fp32` 力精度增益（明确仅涵盖已测的 12 个模型，并区分外部 `.pb` 与自有玩具 `.dp`）。 |
| **Fig. 5** | 9 零测度流形 × 6 执行栈对齐与 O–H 截断曲线 | (a) 紧凑覆盖摘要（不占大面积）；(b) 6 执行栈力对齐热图（正文解释 `TF .pb` 与 `pt_expt .pt2` 在 M3/M4/M6/M7 的差异）；(c) **MLIP**（非 *ab initio*）O–H 键跨 $r_c$ 力曲线；(d) `DPA-4c` 低秩 Mega-Kernel LAMMPS 对齐（包含 `M9` 并解释 $r < r_{\min}$，图例不遮挡柱子）。 |
| **Fig. 6** | RTX 5090 1.00 ns 原生 LAMMPS 生产动力学 | (a) 300 K SCAN 水 1.00 ns NVE（注明 `stride0 = 0.001` 非默认 `0.01`）；(b) $g_{\mathrm{OO}}(r)$ 与 $D_{\mathrm{H_2O}}$（注明单轨迹有限尺寸统计方差）；(c) 192 / 1,536 原子吞吐（补全 `SCAN stock fp32` 柱子，诚实呈现 `DPA4C-Neo` 1,536 原子略慢于 stock 的事实）；(d) 700 K $\mathrm{Li_3YCl_6}$ MSD（单位 `meV/(atom·ns)`，诚实区分原生 `LYC1_pure.pb` `sel=25`、安全 `sel=50` 及重缩放混淆说明）。 |
