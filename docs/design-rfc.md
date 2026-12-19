# `LeanDP` v2.0：面向生产级深度学习原子间势函数（`DeePMD-kit` v3.2.1）的形式化数学契约、误差包络与多栈审计架构方案（Design RFC）

> **目标验证底座**：`deepmodeling/deepmd-kit` `v3.2.1`（`deepmd.dpmodel`、`BaseTabulate` / `DPTabulate`、`deepmd.dpmodel.descriptor.dpa4*` / `pt_expt` 及 PyTorch `.pth` / AOTInductor `.pt2` / JAX / TensorFlow `.pb` / 原生 C++/CUDA LAMMPS 六大执行栈）  
> **形式化与二进区间底座**：`leanprover/lean4:v4.36.0` · `Mathlib4` (`v4.36.0`) · `LeanCert` (`fe6aa4903b16e9b27209deac8a64302abd62e030`)  
> **全量可追溯索引**：32 条基准索引 `theorem`/`lemma`、15 条 `SplinePerturbation.lean` 配套定理、14 条 `CubicSplinePerturbation.lean` 三次埃尔米特定理、15 条单物种 `se_r`/已证认证器定理 + 1 条**已证健全纯函数 `def`**（`certifySeRFunctional`）、2 条未固定配套定理，以及 3 条未端到端证明的旧版可执行 `def`（`CERT-11`、`CERT-17`、`EXE-01`）；共 **80 条 `#check` 固定声明**，见 [`docs/REFERENCES.md`](REFERENCES.md)（29 个 `.lean` 文件，19,084 LOC，28/28 `leanchecker` 重放）。

| 属性 | 内容 |
| --- | --- |
| **文档版本与状态** | `v3.0 (Route 2)` · 2026-12-19（新增 `CubicSplinePerturbation`、端到端已证 `se_r` 认证器、MACE/LAMMPS EAM 跨生态验证、45 条 GPU 重复 MD 与跨代码库契约审计） |
| **三层核心模块** | `LeanDP-Spec`（9 模块连续公理层，含 `SeR.lean`）、`LeanDP-Cert`（16 模块二进误差引理、三次样条与已证 `se_r` 认证器 + `Main.lean` / `leandp-cert`）、`LeanDP-Bridge`（跨格式审计、9 零测度边界合成、跨生态样条基准与 LAMMPS 驱动层） |
| **核心覆盖算子** | Gen-1 (`se_e2_a`，`se_r` 仅在认证驱动中有缩放处理而无独立 `Spec` 模块) · Gen-2 (`dpa1` 一维标量门控注意力、`dpa2` 审计) · Gen-3 (`dpa3` 审计) · Gen-4 (`dpa4`/`dpa4c` `C3CutoffEnvelope`、`ContactClamp`、无权重级联 `RMSNorm`、`SwiGLU`、Bessel/Gaussian RBF、`build_low_rank_table`) |

---

## 1. 核心科学定位：形式化高杠杆数学契约与误差包络

分子动力学（MD）是一条由 DFT 交换关联泛函、MLIP 统计拟合误差、有限步长辛积分、空间截断、IEEE-754 浮点舍入、五次样条查表与低秩投影构成的**受控近似体系**。`LeanDP` 的目标**不是**逐行形式化验证 C++/CUDA 内核源码，也**不是**用形式化方法消除 MLIP 相对 DFT 的认识论拟合误差，而是把形式化证明集中在最具杠杆价值的**数学契约（contracts）与近似误差包络（approximation envelopes）**上：

1. **几何正则性与统计拟合误差的正交分离**：当离散势能算子在 $\mathbb{R}^{3N}$ 上保持保守性、$E(3)$ 对称与同种原子置换不变性时，Velocity–Verlet 积分器具备修改影子哈密顿量；反之，跨边界 $C^{-1}/C^0/C^1$ 奇点（`sel` 排序溢出、非整除双步长拼接、`exp_sw` 截断跳变或单精度差商噪声）会在长时动力学中引入非保守功 $\delta W \neq 0$。
2. **以显式误差分析与可复现补丁替代保守启发式**：在形式化过程中暴露隐含前置条件与边界缺陷，转化为针对上游 `deepmodeling/deepmd-kit` 的补丁（`PR #6226`、`#6227`、`#6254`、`#6255` 及本地暂存 `Patch 0005`）：
   - **离线 `fp64->fp32` 霍纳合成与 `resnet_dt=True` 导数传播**（`CERT-14` vs `CERT-16`，`PR #6227` + `Patch 0005`）：将五次埃尔米特差商的 `float64` 离线合成与 `float32` 运行时 Horner 查表解耦，消除细步长下的 $\frac{15}{4}\frac{\epsilon_{32} M_0}{h}$ 截断放大；并修复 `DPTabulate` 遗漏 `NativeLayer.idt` 导数的问题。
   - **`DPA-4c` 物理域 $C^3$-Sobolev 低秩径向表**（`CERT-15`，`PR #6255`）：用物理域 $[r_{\min}, r_c]$ `C3CutoffEnvelope` 加权 Sobolev-$H^1$ SVD 替代原版无权重 $[0, r_c]$ SVD，激活原版中在 `DPA4C-OMol25-100M`（`Neo`/`Air`/`Plus`）上 `0/3` 未触发的 rank-32 低秩折叠 CUDA Mega-Kernel 路径。该方案本质上是**查表显存与力精度之间的权衡**（具体数值与 1,536 原子吞吐表现见 `manifests/v2_dpa4c_cert_and_lowrank.json` 与 `docs/benchmark-report.md`）。

---

## 2. 三层架构与形式化命题体系（20 库模块，$\le 1,200$ LOC/模块硬上限）

```mermaid
flowchart TD
    Models["跨四代真实模型 (.dp / .pb / .pth / .pt / .pt2)"] --> Bridge["Layer 3: LeanDP-Bridge (src/leandp/)"]
    Spec["Layer 1: LeanDP-Spec (8 Lean 4 模块, 16 条定理)"] --> Cert["Layer 2: LeanDP-Cert & leandp-cert (12 模块 + Main.lean, 16 条定理 + 3 条可执行 def)"]
    Cert --> Bridge
    Bridge --> UnlockA["DPA-4c 物理域 C³-Sobolev 低秩表 (PR #6255)"]
    Bridge --> UnlockB["离线 fp64→fp32 Horner 查表 & resnet_dt (PR #6227 / Patch 0005)"]
    Bridge --> Golden9["Boundary Golden Suite v2 (9 类零测度奇异流形)"]
    UnlockA & UnlockB & Golden9 --> SixStacks["6 执行栈对齐 & RTX 5090 1.00 ns 原生 LAMMPS 实证"]
```

### 2.1 第一层：`LeanDP-Spec`（连续公理与光滑阶梯，`LeanDP/Spec/`，16 条内核定理）

1. **急切双分支自动微分无 `NaN` 拉回语义（`Basic.lean`, `SPEC-01`）**：在扩展实数域 $\mathbb{R} \sqcup \{\bot_{\mathrm{NaN}}\}$（$0 \cdot \bot_{\mathrm{NaN}} = \bot_{\mathrm{NaN}}$）上证明 `safe_for_vector_norm` 拉回有限且在 $v=0$ 处为 `0`（不含 IEEE-754 溢出/下溢模型）。
2. **截断开关与短程钳位光滑阶梯（`Splice.lean`, `Switch.lean`, `C3CutoffClamp.lean`, `SPEC-02..05`, `SPEC-12..13`）**：
   - 证明余弦开关 $\in C^1 \setminus C^2$，五次多项式 $P_5(u) = 1 - 10u^3 + 15u^4 - 6u^5 \in C^2 \setminus C^3$ 为唯一最低阶 $C^2$ 开关，硬截断 `exp_sw` 在 $r_c$ 处不连续；
   - 证明 `C3CutoffEnvelope(p=5)` 八次多项式 $(1-u)^4(1+4u+10u^2+20u^3+35u^4) \in C^3(\mathbb{R}) \setminus C^4(\mathbb{R})$（含精确四阶导跳变 $24\binom{p+3}{4}/r_c^4$），短程 `ContactClamp` $\in C^4(\mathbb{R}) \setminus C^5(\mathbb{R})$ 且单调、冻结 $r \le r_{\mathrm{inner}}$ 核梯度。
3. **填充槽位二分、溢出不连续与注意力门控（`EnvMat.lean`, `Attention.lean`, `SPEC-06..09`）**：
   - 在**单物种** `SpeciesEnvStat` 与单近邻沿固定射线移动的设定下，区分固定 `sel` 槽位极限匹配（$\mu_0 \neq 0$）与严格 `sel` 无关性（$\mu_0 = 0$），并证明单物种 `se_e2_a` 溢出处不连续；
   - 在 `Attention.lean` 中刻画一维标量门控项 `splice rc (α · v0) 0`（常数 $v_0 \neq 0$）的 $C^2$ 充要条件（注：尚未形式化完整多头 Softmax 归一化分母）。
4. **对称性、维里对称与无权重级联 `RMSNorm` 标度（`SymmetryVirial.lean`, `DPA4Smoothness.lean`, `SPEC-10..11`, `SPEC-14..16`）**：
   - 证明单物种 `se_e2_a` 描述符 $O(3)$ 不变性、抽象平移不变蕴含净力为零、抽象线性化应变不变性（$\forall \Omega^T = -\Omega,\ \mathrm{d}E_{\mathrm{strain}}(0)\Omega = 0$）蕴含维里对称 $\Xi^T = \Xi$；
   - 证明 `DPA-4c` 正则化距离 `regularizedDist`/`regularizedDir` 的 $E(3)$ 不变性与成对项 $\sum_e s_e v_{e,a} v_{e,b}$ 对称性，以及**无权重**（$\gamma = 1$，不含线性层/SiLU/残差）级联 `RMSNorm` 沿单位 RMS 射线的三分标度定理（`SPEC-14`）。

### 2.2 第二层：`LeanDP-Cert` 与原生执行器 `leandp-cert`（`LeanDP/Cert/` + `Main.lean`）

- **16 条内核校验叶子定理（`CERT-01..10`, `CERT-12..16`, `CERT-18`）**：
  - `Spline.lean`：两相邻五次埃尔米特段在 `sExt` 处的 $C^2$ 拼接（`CERT-01`）、非整除拼接丧失 $C^0$（`CERT-02`）、尖锐 Peano 常数 $C_0 = 1/46080$ 与 $C_1 = \sqrt{5}/30000$（`CERT-03`）；
  - `TaylorJet.lean` / `LogisticSwiGLUJet.lean` / `SiluRBFJet.lean`：基于 `LeanCert.Core.IntervalDyadic`（`prec ≤ 0`）的 `tanh`、`sigmoid`、`silu`、`swiglu`、Gaussian RBF 与 Bessel $\sin(\omega r)/r$ RBF 6 阶泰勒喷流可靠性（注：`softplus`/`gelu`/`gelu_tf`/`gelu_erf` 尚无 Lean 6-Jet 证明）；
  - `MatrixNorms.lean` / `SphericalPacking.lean` / `EnvMatBounds.lean` / `DyadicRoots.lean`：迭代 Gram 谱范数、三阶张量展开、双线性 Frobenius 界、5 阶 Delsarte 球谐 SOS 壳层容量（`13, 14, 17, 21`）、4 壳层截断 Abel 求和带号矢量合力与 `EnvMat` 区间包络；
  - `SplinePerturbation.lean` / `DPA4CSpline.lean`：两端点量化分量锐界与分别可达性（`CERT-14`：$\frac{15}{4}\delta_0/h + \delta_1 + \frac{\sqrt{3}}{18} h \delta_2$，三项分别在 $h/2$、$0$、$(3-\sqrt{3})h/6$ 达到，非同时达到；`CERT-18`：$\delta_0 + \frac{5}{16}h\delta_1 + \frac{1}{32}h^2\delta_2$）、15 条差值抵消/固定与变步长坐标舍入/中点联合锐界/多通道秩-1 相干配套定理、实数微扰下的 Horner 三角不等式上界（`CERT-16`，非完整 IEEE-754 规格化/FMA/`dx` 舍入证明）以及光滑线性子空间投影残差分解（`CERT-15`）。
- **3 条可执行 `def` 驱动（`CERT-11`, `CERT-17`, `EXE-01`，非端到端已证定理）**：
  - `DPModelCertifier.lean`（`certifyDPModelStridesDyadic`）、`DPA4CSpline.lean`（`certifyDPA4CStridesDyadic`）与 `Main.lean`（`handleCertifyJson`）由上述叶子引理组合实现为可执行二进区间计算程序（响应标记 `soundness_tier: "executable_dyadic_from_verified_lemmas"`），**目前尚未具备把输出有理数端到端连接回 `Mathlib` 实数的完整机器证明**。

### 2.3 第三层：`LeanDP-Bridge`（跨格式审计、9 流形合成与动力学层，`src/leandp/`）

- **跨格式模型审计与门禁**（`corpus_audit.py`、`dp_audit.py`、`spec.py`、`constraints.py`）：审计 `.pb`、`.pth`、`.pt`、`.dp` 模型的静态配置与 `sel` 临界溢出密度比（注：`.pb` 到 `.pth` 的重水化需要显式单点能量/力对齐断言，不能默认视为“无损重建”——历史 `LYC1_pure.pb` 重水化存在 `1,021.17 eV` / `13.7 meV/Å` 偏差）。
- **表合成器**（`dpa4c_cert.py`、`fp32_tabulate.py`）：生成二进制兼容的 `DPA-4c` 低秩 `.pt2` 径向表与含 `idt` 导数传播的 `fp64->fp32` 霍纳表。
- **9 流形零测度测试集与 6 执行栈/LAMMPS 驱动**（`boundary.py`、`gpu_multibackend.py`、`rtx5090_lammps_bench.py`）：覆盖 $r=r_s$、$r=r_c$、非溢出等距简并、溢出等距奇点、$s=s_{\mathrm{ext}}$、重合零填充 AD、`RMSNorm` $\varepsilon$-拐点及 `ContactClamp` 内外拼接点。

---

## 3. 可信计算基（TCB）与未验证边界

| 组件模块 | 是否属于 TCB / 状态 | 核验机制与已知限制 |
| --- | --- | --- |
| **Lean 4.36.0 内核与 `leanchecker`** | **是（核心 TCB）** | `Tests/AxiomAudit.lean` 执行 `Lean.collectAxioms` 与 `#assert_trust kernel` 扫描（强制仅依赖 `{propext, Classical.choice, Quot.sound}`）及面向 `LeanDP.*` 与 `Main` 公开（非内部）声明的元程序检查禁用 `@[implemented_by]`/`@[csimp]`/`unsafe`；外加 `lake env leanchecker` 逐叶模块重放 `.olean`。 |
| **`Mathlib4` (`v4.36.0`) & `LeanCert` (`fe6aa490`)** | **是（基础库 TCB）** | `lakefile.toml` 以不可变标签/40 位 Commit SHA 锁定。 |
| **Lean 4 编译器、C 编译器与运行时/GMP** | **是（执行态 TCB）** | 将 `Main.lean` 编译为原生可执行文件 `.lake/build/bin/leandp-cert`；未经过 CompCert 式编译器正确性验证。 |
| **语义鸿沟（Lean 模型 ↔ 上游 `deepmd-kit` 源码）** | **未形式化验证** | `LeanDP-Spec`/`Cert` 为手工转写的数学模型，无从 Python/C++/CUDA 自动提取机制；依赖 9 流形 × 6 栈差分测试缓解。 |
| **可执行认证驱动（`DPModelCertifier.lean`, `certifyDPA4CStridesDyadic`, `Main.lean`）** | **是（未端到端证明的 TCB）** | 仅通过叶子引理 + Fail-Closed JSON 校验 + 红队测试守护；`certify_dpa4c` 外部敏感度参数（`pair_scale_max`、`readout_and_fit_lip` 等）作为可信输入传入。 |
| **Python 序列化胶水（`src/leandp/lean_backend.py`）** | **是（I/O 胶水 TCB）** | `Fraction.from_float` 无损转换 IEEE-754 权重并校验维度/门禁，回传有理上界经 `np.nextafter(..., +inf)` 向外舍入。 |
| **Python 诊断镜像、LAMMPS 驱动与绘图脚本** | **否（TCB 之外）** | 仅用于经验误差探针、6 栈对齐、$\ge 1.00\ \mathrm{ns}$ 动力学实证与论文图表渲染；快速默认 `pytest` 严格只读无副作用。 |
