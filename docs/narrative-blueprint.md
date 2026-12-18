# `LeanDP` v2.0 课题叙事结构与深层科学意义蓝图（Controlled Approximation & Constructive Formalism Blueprint）

> **核心哲学定位**：分子模拟本质上是一条**受控近似链（Chain of Controlled Approximations）**——从 DFT 交换关联泛函、MLIP 统计泛化误差（$20\text{--}50\ \mathrm{meV/\AA}$）、有限步长辛积分、空间截断到 IEEE-754 浮点、五次样条查表与低秩子空间分解。模拟软件并不需要处处满足纯数学 $\mathbb{R}$-精确恒等（残差 $= 0$），而是需要**严格保持 $C^2$ 保守哈密顿几何结构，并对跨算子耦合近似误差给出紧致可预算的上界**。  
> 因此，`LeanDP` 中 Lean 4 + `LeanCert` 的真实使命**绝不是**充当到处追加 `RuntimeError` 的“布尔数学警察”，而是构建一张**定量的多算子耦合误差总账（Formal Multi-Operator Error Ledger）**——既揪出摧毁影子哈密顿量的隐蔽非保守算子奇点，更**在不修改一行 C++/CUDA 内核代码的前提下，释放出原版 `DeePMD-kit` 因软件设计短板而长期自我封锁的两项高性能计算能力**。

---

## 一、两大审稿人核心质询的正面击破（The "So-What" Defense）

1. **质询 A（“纯数学苛求 vs. 模拟近似本质”）**：“分子模拟本身就是近似艺术，MLIP 静态拟合 RMSE 高达 $20\text{--}50\ \mathrm{meV/\AA}$，用形式化定理去抠 $10^{-4}\ \mathrm{eV/\AA}$ 算子细节到底有什么用？”
   - **正面击破（认识论误差与结构非保守缺陷的正交性 + 形式化释放算力）**：
     - **结构层面**：$35\ \mathrm{meV/\AA}$ 的静态拟合偏差只要落在 $E(3)$ 不变、$C^2(\mathbb{R}^{3N})$ 光滑的保守势能类内部，Velocity–Verlet 辛积分就拥有精确影子哈密顿量 $\tilde{H} = H + O(\Delta t^2)$，纳秒级 NVE 能量有界无漂移；反之，哪怕亚毫电子伏级的非 $C^2$ 算子破缺（`sel` 排序溢出、非整除双步长拼接、`exp_sw` 窄窗口截断、`DPA-4` 级联 `RMSNorm` 边界层或单精度差商噪声）都会在每秒数亿次跨边界事件中持续做非保守功 $\delta W \neq 0$。
     - **构造层面（最具说服力的实证）**：过去工业级模拟软件正是因为**缺乏跨算子误差传播定理**，才不得不采取两种极端保守的自我设限——要么硬编码 `if resnet_dt: raise RuntimeError` 一刀切封杀残差时间步网络压缩，要么在 `DPA-4c` 低秩 GPU 核前硬设双精度纯数学洁癖阈值 `_LOW_RANK_TOLERANCE = 1e-8`，导致官方发布的 `DPA4C-OMol25-100M` 全系模型低秩折叠 CUDA Mega-Kernel **激活率为 `0%`（`0/3`）**！`LeanDP` 用形式化误差总账精准拆解真假风险，直接唤醒被埋没的硬件算力与单精度哈密顿保真度。

2. **质询 B（“纸面微积分可证论”）**：“五次多项式光滑性、Hermite 插值余项在纸面上几行就能推完，为什么非要用 Lean 4 + `LeanCert`？”
   - **正面击破**：纸面推导面对的是无截断排序、无零填充偏置、无有限精度差商的理想集合求和；而生产级 `DeePMD-kit v3.2.1` 包含四代描述符（`se_e2_a`/`se_r`、`DPA-1`/`2`、`DPA-3`、`DPA-4`/`DPA-4c`）的复杂张量图、6 阶嵌套激活函数（`tanh`、`silu`、`swiglu`、Bessel RBF）与 3D 球壳几何堆积。`LeanDP` 将 20 个零 `sorry` 模块编译为 Fail-Closed 原生二进制 `.lake/build/bin/leandp-cert`（通过 `Tests/AxiomAudit.lean` 全环境 `collectAxioms` 核验与 `leanchecker` 逐模块内核重放），把纸面无法手工闭合的二进区间 6-Jet Riccati ODE、4 步迭代 Gram 谱范数与 5 阶 Delsarte 球谐平方和容量直接变成自动化先验认证引擎（`float64` 最紧保守比达 **`20.41×`**，违规率 **`0/96`**）。

---

## 二、两项“原版程序做不到、零内核改动即刻生效”的标志性突破

| 突破维度 | 原版 `DeePMD-kit v3.2.1` 的设计短板与后果 | `LeanDP` 形式化洞察与无损构造 | 实测提升（RTX 5090 & 真实模型） |
| --- | --- | --- | --- |
| **突破 A：唤醒 `DPA-4c` 沉睡的低秩折叠 CUDA Mega-Kernel** | `build_low_rank_table` 在全区间 $[0, r_c]$ 上做无权重列归一化 SVD 并硬卡 `1e-8` 相对节点误差：低秩路径在官方 `DPA4C-OMol25`（`Neo`/`Air`/`Plus`）上 **`0/3`（`0%`）激活**；若强行放宽阈值，$r < 0.9\ \text{\AA}$ 核重叠区振荡耗尽秩空间，3D 力误差暴涨至 **`1.66–2.65 eV/Å`**。 | 形式化证明光滑线性子空间投影残差经 $\mathcal{I}_5$ 插值**无 $1/h$ 导数放大**（`CERT-15`），改在物理域 $[r_{\min}, r_c]$ 上对 `C3CutoffEnvelope(p=5)` 加权函数值与一阶导联合做欧氏-$\ell_2$ Sobolev-$H^1$ SVD，输出完全二进制兼容的 `(basis_table, basis_matrix)`。 | 低秩折叠 `sm_120` Mega-Kernel 激活率 **`0% -> 100%`（`3/3`）**；3D 力误差降低 **`40.1×–97.0×`**（`0/40` 证书违规）；GPU 活跃查表体积缩小 **`19.4×–47.2×`**（`Plus` 从 `9,281.3 KiB` 压至 `196.8 KiB` 驻留 L1/L2 缓存），LAMMPS 吞吐达 **`42.7 ns/day`**（较未压缩提速 **`2.75×`**）。 |
| **突破 B：消除十年 `float32` 查表 U 型底噪并解除 8 年 `resnet_dt=True` 禁令** | `BaseTabulate` 在除以 $h^3, h^4, h^5$ **之前**将节点值截断为 `float32`，导致细步长下力误差按 $\frac{15}{4}\frac{\epsilon_{32} M_0}{h}$ 反比爆炸（十年来被误认为单精度硬件极限）；同时漏传 `NativeLayer.idt` 导数导致 `resnet_dt=True` 被硬编码禁止压缩。 | 并列证明端点量化锐界（`CERT-14`）与运行时 Horner 局部坐标求值无 $1/h$ 放大定理（`CERT-16`）：离线用 `float64` 合成含 `idt` 传播（上游 **PR #6227**）的精确五次系数，仅在落盘瞬间转为 `float32` 供原版 C++/CUDA `tabulate_fusion` 执行。 | U 型曲线坍缩为平坦 L 型曲线（`0/28` 违规）；纯 `float32` 运行时力精度提升 **`288×–1,327.0×`**（192 原子 SCAN 液态水 **`2,480.2×`**，`16.19 meV/Å -> 6.53e-6 eV/Å`），丙二醛过渡态简正模误差降低 **`217×`**（`45.02 -> 0.207 cm⁻¹`）。 |

---

## 三、*Nature Computational Science* 六图叙事弧线（Six-Figure Arc）

```mermaid
flowchart LR
    F1["Fig. 1 受控近似总纲<br/>误差谱 vs 算子破缺与排序二分"] --> F2["Fig. 2 四代光滑阶梯<br/>C³包络与DPA-4级联RMSNorm边界层"]
    F2 --> F3["Fig. 3 原生TCB与双突破<br/>DPA-4c低秩唤醒 + fp32 U曲线消除"]
    F3 --> F4["Fig. 4 33模型开源普查<br/>跨四代生态健康度与电池溢出实证"]
    F4 --> F5["Fig. 5 9流形×6执行栈<br/>零测度对齐 + O-H解离 + 上游PR闭环"]
    F5 --> F6["Fig. 6 RTX 5090 1ns LAMMPS<br/>NVE守恒/控温器热功/RDF/超离子扩散"]
```

| 主图编号与文件 | 核心科学命题 | 关键实证面板（Panels a–d） |
| --- | --- | --- |
| **Fig. 1** [`v2_fig1_controlled_approx_overview.pdf`](../paper/figures/v2_fig1_controlled_approx_overview.pdf) | 受控物理近似 vs. 失控离散算子缺陷 | (a) 认识论 DFT/MLIP 误差与算子缺陷及双解锁态量级谱；(b) $r \to r_c$ 开关交接与 $s_{\mathrm{ext}}$ 非整除跳变；(c) 有限 `sel` 排序相变；(d) 静态 RMSE 与辛守恒正交性。 |
| **Fig. 2** [`v2_fig2_smoothness_and_dpa4_rmsnorm.pdf`](../paper/figures/v2_fig2_smoothness_and_dpa4_rmsnorm.pdf) | 四代描述符光滑阶梯与 `DPA-4` `RMSNorm` 三分相图 | (a) $C^2 \setminus C^3$ 五次开关升级至 $C^3 \setminus C^4$ `C3CutoffEnvelope(p=5)`；(b) 级联深度 $H=1..3$ 下 $\Theta(\varepsilon^{-H/2})$ 曲率放大；(c) `DPA-4 v1.0/v1.5` vs `DPA-4c` 截断区曲率；(d) `11,609×` 跨截断球 NVE 漂移抑制。 |
| **Fig. 3** [`v2_fig3_tcb_and_dual_unlocks.pdf`](../paper/figures/v2_fig3_tcb_and_dual_unlocks.pdf) | 编译态 Lean 4 TCB 紧致包络与两大构造性突破 | (a) `leandp-cert` 对比朴素谱界与真实力误差（`20.41×` 最紧比，`0/96` 违规）；(b) `fp64->fp32` Horner L 型坍缩与过渡态虚频保真；(c) `DPA-4c` Sobolev-$H^1$ 低秩力误差降低 `40.1–97.0×`；(d) `0/3 -> 3/3` 低秩激活与 `47.2×` 缓存瘦身。 |
| **Fig. 4** [`v2_fig4_community_corpus_33models.pdf`](../paper/figures/v2_fig4_community_corpus_33models.pdf) | 33 个真实开源模型跨四代健康度与解锁普查 | (a) Gen-1 至 Gen-4 语料分布；(b) 临界溢出密度比 $\rho_{\mathrm{crit}}/\rho_{\mathrm{ref}}$ 揪出已发表固态电解质 `LYC1_pure.pb` 100% 帧溢出；(c) 11 个 `DPA-4` 预训练模型边界放大审计；(d) 社区模型单精度力精度普适增益。 |
| **Fig. 5** [`v2_fig5_9manifold_6stack_and_upstream_prs.pdf`](../paper/figures/v2_fig5_9manifold_6stack_and_upstream_prs.pdf) | 9 零测度流形 × 6 执行栈对齐、从头算解离与上游 PR | (a) 10,000 随机热帧（`0/9`）vs 确定性 `Golden Suite v2`（`9/9`）；(b) `dpmodel`/`pth`/`pt2`/`jax`/`pb`/原生 `lmp` 对齐热图；(c) O–H 键跨 $r_c$ 解离力曲线；(d) `DPA-4c` Mega-Kernel 跨栈一致性与 4 项上游开放 **PR #6226 / #6227 / #6254 / #6255**。 |
| **Fig. 6** [`v2_fig6_rtx5090_1ns_lammps_observables.pdf`](../paper/figures/v2_fig6_rtx5090_1ns_lammps_observables.pdf) | RTX 5090 原生 LAMMPS C++/CUDA $\ge 1.00\ \mathrm{ns}$ 生产动力学 | (a) 300 K SCAN 液态水 1.00 ns NVE 能量守恒与 Nosé–Hoover 控温器寄生热功；(b) 1.00 ns $g_{\mathrm{OO}}(r)$ 径向分布函数与自扩散系数 $D_{\mathrm{H_2O}}$；(c) 192 / 1,536 原子 RTX 5090 吞吐率（`ns/day`）；(d) 700 K 超离子 $\mathrm{Li_3YCl_6}$ 1.00 ns $\mathrm{Li}^+$ MSD、$D_{\mathrm{Li}}$ 与溢出修复对比。 |
