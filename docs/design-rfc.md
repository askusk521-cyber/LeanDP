# `LeanDP` v2.0：面向生产级深度学习原子间势函数（`DeePMD-kit` v3.2.1）的形式化误差总账、算力解锁与多栈验证架构方案（Design RFC）

> **目标验证底座**：`deepmodeling/deepmd-kit` `v3.2.1`（`deepmd.dpmodel`、`BaseTabulate` / `tabulate_fusion`、`deepmd.pt_expt.descriptor.dpa4*` 及 PyTorch `.pth` / AOTInductor `.pt2` / JAX / TensorFlow `.pb` / 原生 C++/CUDA LAMMPS 六大执行栈）  
> **形式化与二进区间底座**：`leanprover/lean4:v4.36.0` · `Mathlib4` (`v4.36.0`) · `LeanCert` (`fe6aa4903b16e9b27209deac8a64302abd62e030`)  
> **全量可追溯索引**：35 条机器校验命题与测试映射见 [`docs/REFERENCES.md`](REFERENCES.md)（由 [`Tests/ReferenceCheck.lean`](../Tests/ReferenceCheck.lean) 与 [`Tests/AxiomAudit.lean`](../Tests/AxiomAudit.lean) 强制守护）

| 属性 | 内容 |
| --- | --- |
| **文档版本与状态** | `v2.0` · 2026-12-13（完成 P0+P1 TCB 硬化、四代架构扩展、双构造性算力解锁与 6 栈闭环） |
| **三层核心模块** | `LeanDP-Spec`（8 模块连续公理层）、`LeanDP-Cert`（12 模块二进误差认证与解锁层 + `leandp-cert`）、`LeanDP-Bridge`（跨格式审计、9 零测度边界合成与 LAMMPS 驱动层） |
| **核心覆盖算子** | Gen-1 (`se_e2_a`, `se_r`, `se_e3`) · Gen-2 (`dpa1`, `dpa2`) · Gen-3 (`dpa3`) · Gen-4 (`dpa4`, `dpa4c` `C3CutoffEnvelope`, `ContactClamp`, `RMSNorm`, `SwiGLU`, Bessel RBF, `build_low_rank_table`) |

---

## 1. 核心科学原则：受控物理近似与多算子形式化误差总账

分子动力学（MD）并非符号代数恒等式检验，而是由 DFT 泛函近似、MLIP 统计拟合误差（$20\text{--}50\ \mathrm{meV/\AA}$）、有限时间步辛积分、空间截断、IEEE-754 浮点舍入、五次埃尔米特样条与低秩奇异值分解共同构成的**受控近似体系**。`LeanDP` v2.0 确立以下两条基本设计公理：

1. **几何正则性与统计近似幅值的严格正交分离**：只要离散势能算子在 $\mathbb{R}^{3N}$ 上保持 $C^2$ 光滑性、$E(3)$ 正交平移对称与同种原子置换不变性，Velocity–Verlet 积分器即具备精确影子哈密顿量 $\tilde{H} = H + O(\Delta t^2)$；反之，跨边界 $C^{-1}/C^0/C^1$ 奇点或高曲率边界层会在长时动力学中持续注入非保守功 $\delta W \neq 0$。
2. **以定量误差总账取代防御性布尔禁令（Constructive Formalism）**：将形式化证明延伸至有限精度差商、霍纳（Horner）局部坐标求值与光滑线性子空间投影，消除原版代码因缺乏误差上界而设置的过度防御门槛，在**零 C++/CUDA 内核源码改动**前提下解锁：
   - **`DPA-4c` 低秩折叠 CUDA Mega-Kernel**（由官方预训练模型 `0/3` 激活提升至 `3/3` `100%` 激活，3D 力误差降低 `40.1×–97.0×`，GPU 活跃查表体积缩小 `19.4×–47.2×` 驻留 L1/L2 缓存）；
   - **`BaseTabulate` 离线 `fp64->fp32` 霍纳合成与 `resnet_dt=True` 压缩解禁**（消除十年单精度 U 型差商底噪，纯 `float32` 运行时力精度提升达 `1,327.0×`（192 原子 SCAN 液态水达 `2,480.2×`），过渡态简正模误差降低 `217×`，对应上游 `PR #6227`）。

---

## 2. 三层架构与形式化命题体系（20 模块，$\le 1,200$ LOC/模块硬上限）

```mermaid
flowchart TD
    Models["跨四代真实模型 (.dp / .pb / .pth / .pt / .pt2)"] --> Bridge["Layer 3: LeanDP-Bridge (src/leandp/)"]
    Spec["Layer 1: LeanDP-Spec (8 Lean 4 模块, SPEC-01..16)"] --> Cert["Layer 2: LeanDP-Cert & leandp-cert (12 模块 + Main.lean, CERT-01..18)"]
    Cert --> Bridge
    Bridge --> UnlockA["突破 A: DPA-4c 物理域 C³-Sobolev 低秩 Mega-Kernel"]
    Bridge --> UnlockB["突破 B: 离线 fp64→fp32 Horner 查表 & resnet_dt 解禁"]
    Bridge --> Golden9["Boundary Golden Suite v2 (9 类勒贝格零测度奇异流形)"]
    UnlockA & UnlockB & Golden9 --> SixStacks["6 大生产执行栈 & RTX 5090 >=1.00 ns 原生 LAMMPS 验证"]
```

### 2.1 第一层：`LeanDP-Spec`（连续公理与四代光滑阶梯，`LeanDP/Spec/`）

1. **急切双分支自动微分无 `NaN` 拉回语义（`Basic.lean`, `SPEC-01`）**：在扩展实数域 $\mathbb{R} \sqcup \{\bot_{\mathrm{NaN}}\}$（$0 \cdot \bot_{\mathrm{NaN}} = \bot_{\mathrm{NaN}}$）上证明 `safe_for_vector_norm` 嵌套双 `where` 在重合零填充虚拟原子上无奇点且虚拟梯度恒为 `0`。
2. **四代截断开关与短程钳位光滑阶梯（`Splice.lean`, `Switch.lean`, `C3CutoffClamp.lean`, `SPEC-02..05`, `SPEC-12..13`）**：
   - 证明余弦开关 $\in C^1 \setminus C^2$，五次多项式 $P_5(u) = 1 - 10u^3 + 15u^4 - 6u^5 \in C^2 \setminus C^3$ 为唯一最低阶 $C^2$ 开关，硬截断 `exp_sw` 在 $r_c$ 处产生 $\exp(-\exp(20(r_c/r_s - 1)))$ 跳变；
   - 证明第四代 `C3CutoffEnvelope(p=5)` 八次多项式 $(1-u)^4(1+4u+10u^2+20u^3+35u^4) \in C^3(\mathbb{R}) \setminus C^4(\mathbb{R})$（在 $r_c$ 处精确消除三阶导跳变），且短程 `ContactClamp` $\in C^4(\mathbb{R})$ 并冻结 $r \le r_{\mathrm{inner}}$ 核梯度。
3. **填充槽位二分定理、$S_{\mathrm{sel}}$ 排序相变与注意力分母分歧（`EnvMat.lean`, `Attention.lean`, `SPEC-06..09`）**：严格区分固定 `sel` 槽位极限匹配（$\mu_0 \neq 0$，锁定训练后 `sel` 扩容）与严格 `sel` 无关性（`set_davg_zero=True`）；证明 $n_{\mathrm{real},\beta} \le \mathrm{sel}_\beta$ 时 Young 子群精确消去排序折点（$C^2$），而 $n_{\mathrm{real},\beta} > \mathrm{sel}_\beta$ 诱发 $C^{-1}$ 能量跳变（`se_e2_a`）或 $C^0 \setminus C^1$ 力折点（`se_r`）；刻画 `DPA-1` 稠密路径 $e^{-20}$ 幽灵分母与图路径差异及二阶消失充要条件。
4. **$E(3)$ 对称、维里对称与 `DPA-4` 级联 `RMSNorm` 边界层三分定理（`SymmetryVirial.lean`, `DPA4Smoothness.lean`, `SPEC-10..11`, `SPEC-14..16`）**：证明平移不变蕴含净力为零（$\sum_i \mathbf{F}_i = \mathbf{0}$）、旋转不变经 $\mathfrak{so}(3)$ 李代数蕴含维里对称（$\Xi^T = \Xi$），证明 `DPA-4c` 正则化距离 $r_\varepsilon = \sqrt{\|\mathbf{v}\|^2 + \varepsilon^2}$ 保守性与 $\le \varepsilon^2/(2r_{\min})$ 偏差上界，并揭示 `DPA-4` 在 $(1-r/r_c)^4$ 包络之后施加零偏置 `RMSNorm` 导致的 $\Theta(\varepsilon^{-H/2})$ 级联二阶导边界层放大与外部 $C^3$ 包络彻底治愈机制。

### 2.2 第二层：`LeanDP-Cert` 与原生执行器 `leandp-cert`（`LeanDP/Cert/` + `Main.lean`）

1. **双尺度五次埃尔米特样条 $C^2$ 保真、非整除破缺与尖锐 Peano 核常数（`Spline.lean`, `CERT-01..03`）**：证明满足 $(s_{\mathrm{ext}}-s_{\min})/\Delta s_1, (s_{\max}-s_{\mathrm{ext}})/\Delta s_2 \in \mathbb{N}^+$ 时跨双步长交界严格 $C^2$（违背整除时在 $s_{\mathrm{ext}}$ 丧失 $C^0$），函数值与一阶导最优 Peano 常数为 $C_0 = 1/46080$ 与 $C_1 = \sqrt{5}/30000$。
2. **多激活函数族 6 阶 Riccati/ODE 二进区间泰勒喷流（`TaylorJet.lean`, `LogisticSwiGLUJet.lean`, `SiluRBFJet.lean`, `CERT-04`, `CERT-12..13`）**：在 `LeanCert.Core.IntervalDyadic`（定宽指数 `prec ≤ 0`，默认 `-53`）上建立 `tanh`、`sigmoid`、`silu`、`swiglu` 以及 Bessel/Gaussian 径向基的 6 阶归一化泰勒喷流传播与实数实现可靠性定理。
3. **纯编译态紧致 3D 力误差认证流水线（`DyadicRoots.lean`, `MatrixNorms.lean`, `SphericalPacking.lean`, `EnvMatBounds.lean`, `DPModelCertifier.lean`, `CERT-05..11`）**：在 `leandp-cert` 原生机器码内闭合方向泛函交换、$p=4$ 迭代 Gram 矩阵谱范数、中心—半径拟合网络雅可比、5 阶 Delsarte 球谐 SOS 四球壳堆积容量、半球带号矢量合力以及 8 子胞单调 `EnvMat` 界，将朴素谱范数界收紧 $10^5\text{--}10^{12}$ 倍至最紧 `20.41×`。
4. **五次样条端点量化锐界、霍纳 L 型平坦界与光滑低秩子空间投影定理（`SplinePerturbation.lean`, `DPA4CSpline.lean`, `CERT-14..18`）**：
   - 证明两端点独立量化下导数误差锐界 $\frac{15}{4}\frac{\delta_0}{h} + \delta_1 + \frac{\sqrt{3}}{18} h \delta_2$（`CERT-14`）与函数值锐界 $\delta_0 + \frac{5}{16}h\delta_1 + \frac{1}{32}h^2\delta_2$（`CERT-18`），对比 `fp64->fp32` 霍纳系数转换无 $1/h$ 奇点的平坦误差上界（`CERT-16`）；
   - 证明光滑秩-$K$ 线性子空间投影残差 $e = g(I - P)$ 满足 $\|g' - \mathcal{I}_5[\hat{g}]'\|_\infty \le C_1 h^5 \|g^{(6)}\|_\infty + \|e'\|_\infty + C_1 h^5 \|e^{(6)}\|_\infty$（零 $1/h$ 吹胀，`CERT-15`），并编译进 `certifyDPA4CStridesDyadic`（`CERT-17`）。

### 2.3 第三层：`LeanDP-Bridge`（跨格式生态桥接、9 流形合成与生产动力学层，`src/leandp/`）

- **零依赖跨格式模型重水化与良构审计**（`pb_rehydrate.py`, `community_audit.py`, `constraints.py`）：支持直接从冻结 TensorFlow `.pb`（`GraphDef` + `TabulateFusionSeA` 嵌入样条表）、PyTorch `.pth`/`.pt`/`.pt2` 及 `.dp` 无损重建算子并审计良构门禁与 `sel` 临界溢出密度比。
- **零内核侵入式双突破生成器**（`dpa4c_cert.py`, `fp32_tabulate.py`）：生成二进制兼容的 `DPA-4c` 物理域 $C^3$-Sobolev 低秩 `.pt2` 压缩表与含 `idt` 导数传播的 `fp64->fp32` 霍纳 `.pth`/`.dp` 查表。
- **9 流形零测度黄金测试集与 6 执行栈/LAMMPS 驱动**（`boundary.py`, `rtx5090_lammps_bench.py`）：覆盖 $r=r_s$、$r=r_c$、非溢出等距简并、溢出等距奇点、$s=s_{\mathrm{ext}}$ 双网格交界、重合零填充 AD、`RMSNorm` $\varepsilon$-拐点 $r^* = r_c(1 - \varepsilon^{1/8})$ 及 `ContactClamp` 内外拼接点共 9 类零测度流形。

---

## 3. 可信计算基（TCB）与 Fail-Closed 健全性防线

| 组件模块 | 是否属于 TCB | 健全性核验机制 |
| --- | --- | --- |
| **Lean 4.36.0 内核与 `leanchecker`** | **是（核心 TCB）** | [`Tests/AxiomAudit.lean`](../Tests/AxiomAudit.lean) 执行全环境 `Lean.collectAxioms` 扫描与 `#assert_trust kernel` 钉扎，强制所有声明仅依赖 `{propext, Classical.choice, Quot.sound}`（零 `sorryAx`、零自定义 `axiom`、零 `native_decide`）；外加 `lake env leanchecker` 逐根重放 `.olean`。 |
| **`Mathlib4` (`v4.36.0`) & `LeanCert` (`fe6aa490`)** | **是（基础库 TCB）** | `lakefile.toml` 以不可变标签/40 位 Commit SHA 锁定，严禁浮动分支引用。 |
| **原生二进制 `.lake/build/bin/leandp-cert`** (`Main.lean`, `EXE-01`) | **是（执行态 TCB）** | 实施 Fail-Closed JSON 反序列化：遇到零/负分母 `d <= 0`、反转区间 `lo > hi`、`prec > 0`、维度失配或未知 `mode` 立即返回 `Except.error`，由 `tests/test_tcb_hardening_and_references.py` 逐项红队测试。 |
| **Python 有理序列化胶水** (`src/leandp/lean_backend.py`) | **是（I/O 胶水 TCB）** | `Fraction.from_float` 无损转换 IEEE-754 权重（拒绝 `bool`/`NaN`/`Inf`），回传有理上界经 `np.nextafter(..., +inf)` 向外舍入。 |
| **Python 诊断镜像、LAMMPS 驱动与绘图脚本** | **否（TCB 之外）** | 仅用于经验误差探针、6 栈对齐、$\ge 1.00\ \mathrm{ns}$ 动力学实证与论文图表渲染；全部 `pytest` 用例严格只读无副作用。 |
