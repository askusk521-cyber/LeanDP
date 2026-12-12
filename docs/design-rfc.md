# `LeanDP`：面向生产级深度学习原子间势函数（DeePMD-kit v3）的形式化数学规约与误差认证框架技术方案（Design RFC）

> **目标代码底座**：`deepmodeling/deepmd-kit` v3（跨后端参考实现 `deepmd.dpmodel` 与模型压缩引擎 `dp compress` / `BaseTabulate`）  
> **形式化与区间算术底座**：`leanprover/lean4:v4.36.0`、`Mathlib4 (v4.36.0)`、`LeanCert`（`alerad/leancert`）  
> **工程规范基准**：对齐 `jinzhezenggroup/gqc-rxn-3c` Day-1 打包测试、精确有理数规格身份哈希与里程碑门禁（M0–M4）

| 属性 | 内容 |
| --- | --- |
| **文档类型** | 课题技术审阅、形式化数学规约与执行设计（Design RFC） |
| **版本与状态** | v1.0 · 2026-12-10（已完成对照 `dpmodel` 与 `LeanCert` 源码级审计修订） |
| **三层核心模块** | `LeanDP-Spec`（连续公理规约层）、`LeanDP-Cert`（导数与误差认证层）、`LeanDP-Bridge`（`.dp` 桥接与零测度边界合成层） |
| **核心覆盖算子** | `EnvMat`、`DescrptSeA` (`se_e2_a`)、`DescrptSeR` (`se_r`)、`DescrptDPA1` (`dpa1` / `se_atten`)、`safe_for_vector_norm`、`BaseTabulate` / `tabulate_fusion` |

---

## 1. 背景、定位与源码级前置技术审计（Design Audit）

### 1.1 核心战略定位

`LeanDP` 定位于构建国际上首个面向生产级深度学习原子间势函数（MLIP）的形式化数学规约与误差认证框架。不同于停留在两体 Lennard-Jones 对势（`LeanLJ`）或一维吸附等温线（`LeanBET`）的简单解析公式形式化，`LeanDP` 直接以 DeePMD-kit v3 多后端对齐锚点 `dpmodel` 与加速核心 `dp compress` 为研究对象，将长期依赖经验调参和随机帧 `pytest` 抽样的**物理守恒律、截断与排序边界光滑性、自动微分零填充全纯性以及五阶埃尔米特查表力场误差**，升级为经 Lean 4 编译器核验的严格定理与先验认证工具。

### 1.2 对照 `deepmd-kit` v3 与 `LeanCert` 源码的七项关键修正与新发现

在立项阶段对 `deepmd/dpmodel/`、`deepmd/utils/tabulate*.py` 及 `alerad/leancert` 源码逐行审计后，本 RFC 修正并固化以下 **7 条核心数学与工程边界条件**，避免后续形式化证明出现“前提不可满足”或“定理与真实代码语义脱节”：

1. **`se_e2_a` 虚拟槽位机制精确二分（修正“双线性缩并消除虚拟槽位贡献”表述）**：
   - 核查 `dpmodel/utils/env_mat.py`（`EnvMat.call`）与 `exclude_mask.py`（`PairExcludeMask`）可知：`_make_env_mat` 先将 `nlist == -1` 的空槽位置零，**随后对全部 `sel` 槽位统一执行 `(em - davg) / dstd`**，且无排斥对时 `PairExcludeMask` 对空槽位返回 `1`。
   - 因此，当 `set_davg_zero=False`（默认 `se_e2_a`，$\mu_0 = \text{davg}[0] \neq 0$）时，零填充虚拟槽位的标准化环境向量为 $\tilde{\mathcal{R}}_{\text{pad}} = (-\mu_0/\sigma_0, 0, 0, 0) \neq \mathbf{0}$，其对缩并矩阵 $(\mathcal{G}^i)^T \tilde{\mathcal{R}}^i$ 第 0 列的贡献为**非零常数** $(-\mu_0/\sigma_0) G(-\mu_0/\sigma_0) \neq \mathbf{0}$（这也是修改 `sel` 会改变传统 `se_e2_a` 能量的根本原因）。
   - 正确的数学定理必须二分为：
     - **定理 1A（一般 $\mu_0 \neq 0$，固定 `sel` 槽位极限连续匹配）**：当真实邻居 $r_{ij^*} \to r_c^-$ 时，原始环境行 $\mathcal{R}^{\text{raw}}_{ij^*} \to \mathbf{0}$ 且 $1, 2$ 阶导数为零，故 $\tilde{\mathcal{R}}_{ij^*} \to (-\mu_0/\sigma_0, \mathbf{0}) = \tilde{\mathcal{R}}_{\text{pad}}$ 且 $G(\tilde{s}_{ij^*}) \to G(\tilde{s}_{\text{pad}})$，退出截断球的真实槽位与替补虚拟槽位在 $0, 1, 2$ 阶导数上无缝交接，保证固定 `sel` 下势能面严格 $C^2$；
     - **定理 1B（`set_davg_zero=True` 即 $\mu_0 = 0$，双线性零化与 `sel` 容量无关性）**：当且仅当 $\mu_0 = 0$ 时 $\tilde{\mathcal{R}}_{\text{pad}} = \mathbf{0}$，双线性缩并 $G(0) \otimes \mathbf{0} = \mathbf{0}$ 精确消去非零网络偏置 $G(0) \neq \mathbf{0}$，使势能面对一切满足 $\text{sel} \ge n_{\text{real}}$ 的容量配置严格不变。
2. **`dp compress` (`BaseTabulate`) 的步长整除性硬约束与边界线性外推（直接约束 `LeanDP-Bridge`）**：
   - 核查 `deepmd/utils/tabulate.py`（`BaseTabulate.build` & `_build_lower`）发现：建表网格由 `np.arange(ll, uu, stride0)` 与 `np.arange(uu, extrapolate * uu, stride1)` 拼接，而系数生成硬编码前 `int((uu - ll) / stride0)` 段步长为 `stride0`、后续段步长为 `stride1`（其中 `ll = floor(-davg[0]/dstd[0])`、`uu = ceil(...)` 均为整数）。
   - **关键漏洞**：若推荐步长 $\Delta s_1$ 不能精确整除整数宽度 $U - L$（如 $\Delta s_1 = 0.03$ 或 $0.003$），在 $s_{\text{ext}} = U$ 左侧会产生宽度为 $(U - L) \bmod \Delta s_1 \neq \Delta s_1$ 的残余区间，但 `_build_lower` 却代入 `stride1` 计算五次系数，**直接破坏 $s \ge U - \Delta s_1$ 全表连续性（甚至丧失 $C^0$）**！同时 `float32` 下的 `np.arange` 存在 $\sim 1.5 \times 10^{-3}$ 的末段累积漂移。
   - 此外，`dpmodel/utils/tabulate.py`（`tabulate_fusion`）在表外 $(-\infty, s_{\min}) \cup [s_{\max}, +\infty)$ 采用**线性切线外推** `values + values_grad * extrapolate_delta`，仅具 $C^1 \setminus C^2$ 光滑性；且当 `set_davg_zero=True` 时 $s_{\min} = \text{floor}(0) = 0 = \tilde{s}(r_c)$ 恰好落在左端点。
   - **架构铁律**：`LeanDP-Bridge` 仅在满足精确有理整除不变量 $(U - L)/\Delta s_1 \in \mathbb{N}^+$ 与 $((k_{\text{ext}}-1)U)/\Delta s_2 \in \mathbb{N}^+$ 的容许集 $\mathcal{S}_{\text{adm}}$ 上搜索 $\Delta s^*$，并将全局 $C^2$ 定理域严格表述在开区间 $(s_{\min}, s_{\max})$（辅以 $s_{\min}$ 右极限非负不变量与最小核间距 $r > r_{\min}$ 门禁）。
3. **现行开关函数族扩展与 DPA-1 稠密/图路径（`call` vs `call_graph`）Softmax 分母分歧**：
   - `dpmodel/utils/env_mat.py` 除五次多项式 `compute_smooth_weight`（$C^2 \setminus C^3$）外，还实现了指数开关 `compute_exp_sw`：$w_{\exp}(r) = \exp[-\exp(20(r - r_s)/r_s)]$（早期余弦开关仅作为 v1 历史对照）。由于 $w_{\exp}(r_c) > 0$，乘上邻居掩码后在 $r = r_c$ 处发生 $\Delta w(r_c) = \exp(-e^{20(r_c/r_s - 1)})$ 的 $C^{-1}$ 跳变——必须满足 $r_c / r_s \ge 1 + \frac{\ln 37}{20} \approx 1.1805$ 才能压低至 `float64` 机器精度以下。
   - 对注意力描述符（`dpa1` / `se_atten`）：保证总能量 $C^2$（力场 $C^1$ 且无 Hessian 奇点）要求门控因子在 $r \to r_c^-$ 处 **$0, 1, 2$ 阶导数同时为零**（即多项式意义下的**三阶消失** $O((r_c - r)^3)$，由 $w_m w_n$ 满足）。同时，`dpa1.py` 稠密路径将 `sel` 填充槽以 $e^{-\text{attnw\_shift}} = e^{-20} \approx 2.06 \times 10^{-9}$ 留在 Softmax 分母中（产生 $\sim 10^{-4}$ 的 `sel` 依赖），而 v3 `call_graph` 移除填充槽后，边跨越 $r_c$ 进出图时分母存在 $e^{-20}$ 的微小跳变。`LeanDP-Spec` 对两条路径分别给出精确刻画。
4. **分种 Young 子群对称性、`.dp` 统计量良构门禁与 `sel` 溢出奇点阶数**：
   - `se_e2_a`（`mixed_types=False`）按元素种类分块排序，置换对称群为 Young 子群 $\prod_{\beta} S_{\text{sel}_\beta}$（`mixed_types=True` 时为 $S_{\text{sel}}$）。Lean 4 光滑性证明通过 $n_{\text{real},\beta} \le \text{sel}_\beta$ 邻域内的**逐点代数消去恒等式** $(\Phi \circ \text{sort})(\mathbf{r}) = \Phi(\text{unsorted}(\mathbf{r}))$ 绕开不可微排序算子的链式求导。
   - `.dp` 文件中 `davg`/`dstd` 形状为 `(ntypes, nnei, 4)`，$O(3)$ 不变性与排序消去成立必须以**角向零均值与各向同性**（`davg[..., 1:4] == 0`、`dstd[..., 1]==dstd[..., 2]==dstd[..., 3]>0`）及**同种槽位均匀性**为静态校验前提。
   - 当 $n_{\text{real}} > \text{sel}$ 且 $r_{i,\text{sel}} = r_{i,\text{sel}+1} < r_c$ 时：含角向描述符（`se_e2_a`/`dpa1`）因 $\hat{\mathbf{r}}_{i,\text{sel}} \neq \hat{\mathbf{r}}_{i,\text{sel}+1}$ 直接产生 **$C^{-1}$ 能量跳变**；纯径向描述符（`se_r`）能量保持 $C^0$，产生 **$C^0 \setminus C^1$ 力场折点**。
5. **紧致 Peano 核导数常数 $C_1 = \frac{\sqrt{5}}{30000}$、激活函数光滑门禁与全链式力误差泛函**：
   - 五阶埃尔米特插值函数值余项最优常数为 $C_0 = \frac{1}{46080}$（中点 $u = 1/2$ 取到），一阶导数余项紧致最优常数为 **$C_1 = \frac{\sqrt{5}}{30000} = \frac{1}{6000\sqrt{5}} \approx 7.45356 \times 10^{-5}$**（在 $u^* = \frac{5 - \sqrt{5}}{10}$ 处取到，Birkhoff–Priver 定理）。
   - 力误差泛函 $\mathcal{B}_{\text{force}}$ 同时覆盖 $O(\Delta s^5)$ 主导导数项、$O(\Delta s^6)$ 拟合网络 Hessian 交叉项以及 $O(\epsilon_{\text{mach}} M_0 / \Delta s)$ 浮点差商舍入项，导出最优步长标度律 $\Delta s^* \propto (\epsilon_{\text{mach}} M_0 / M_6)^{1/6}$。
   - 激活函数门禁仅放行 $C^\infty$ 激活函数（`tanh`, `gelu`, `gelu_erf`, `silu`, `sigmoid`, `softplus`, `linear`），静态拦截 `relu`/`relu6`（$C^0 \setminus C^1$）与 `silut`（在阈值处二阶导跳变为 0，仅 $C^1 \setminus C^2$）。
6. **`LeanCert` 对接路线：一维 Riccati 6 阶泰勒喷流（6-Jet）递推**：
   - 为避免 3 层宽度 100 的残差 `tanh` 网络（注意 `dpmodel` `EmbeddingNet` 采用行向量乘法 $\mathbf{y} = \mathbf{x}\mathbf{W} + \mathbf{b}$，且在 $M_l = 2 M_{l-1}$ 时执行 $\mathbf{y} + [\mathbf{x}, \mathbf{x}]$ 拼接残差！）在符号求导时发生 Faà di Bruno 爆炸，`LeanDP-Cert` 在区间域上直接传播归一化泰勒喷流 $(y_0, \dots, y_6)$（其中 $y_k = y^{(k)}/k!$）：利用 $y = \tanh(z) \implies y' = (1 - y^2)z'$ 的柯西乘积递推，时间复杂度仅为 $O(L M^2 \cdot 6 + L M \cdot 6^3)$。
7. **PBC 晶格平铺模型与带 $\bot_{\text{NaN}}$ 吸收元的急切双分支 AD 语义**：
   - PBC 采用与 `dpmodel` 一致的晶格平铺相对位移 $\mathbf{r}_{ji,\mathbf{n}} = (\mathbf{r}_j + \mathbf{n}\mathbf{h}) - \mathbf{r}_i$（$\mathbf{n} \in \mathbb{Z}^3$），无最小镜像 $r_c < L/2$ 限制；
   - 自动微分安全性在扩展实数域 $\mathbb{R}_{\bot} = \mathbb{R} \sqcup \{\bot_{\text{NaN}}\}$（定义 $0 \cdot \bot_{\text{NaN}} = \bot_{\text{NaN}}$ 且 `where(true, a, b)` 反向拉回同时求值两分支梯度再做浮点掩码乘法）上形式化，严格证明 `safe_for_vector_norm` 的嵌套双 `where` 消除重合虚拟坐标奇点。

---

## 2. 三层系统架构与形式化数学命题

```mermaid
flowchart TD
    DP[".dp Production Model (HDF5 / JSON)"] --> Bridge["Layer 3: LeanDP-Bridge (src/leandp/)"]
    Spec["Layer 1: LeanDP-Spec (Lean 4 + Mathlib4)"] --> Cert["Layer 2: LeanDP-Cert (Lean 4 + LeanCert)"]
    Cert --> Bridge
    Bridge --> Stride["Certified Optimal Stride (Δs₁*, Δs₂*)"]
    Bridge --> Golden["Boundary Golden Suite (6 Measure-Zero Manifolds)"]
    Golden --> Backends["DeePMD-kit CI (dpmodel / PyTorch / JAX / TF / Paddle)"]
```

### 2.1 第一层：`LeanDP-Spec`（连续公理规约层）

1. **开关函数光滑分级定理（`LeanDP/Spec/Switch.lean`）**：
   - 余弦开关 $w_{\cos}(u) = \frac{1}{2}\cos(\pi u) + \frac{1}{2}$ 满足 $w_{\cos} \in C^1(\mathbb{R}) \setminus C^2(\mathbb{R})$（在 $r_s, r_c$ 处二阶导跳变幅值为 $\frac{\pi^2}{2(r_c - r_s)^2}$）。
   - 五次埃尔米特开关 $P(u) = 1 - 10u^3 + 15u^4 - 6u^5$ 是满足 $P(0)=1, P(1)=0, P'(0)=P'(1)=P''(0)=P''(1)=0$ 的唯一最低阶多项式，拼接后 $w_{\text{quintic}} \in C^2(\mathbb{R}) \setminus C^3(\mathbb{R})$（三阶导跳变幅值 $\frac{60}{(r_c - r_s)^3}$）。
   - 指数开关 $w_{\exp}(r) \cdot \mathbf{1}_{r < r_c}$ 在 $r_c$ 处的跳变精确等于 $\exp(-\exp(20(r_c/r_s - 1)))$。
2. **环境矩阵偏置连续性与距离排序二分定理（`LeanDP/Spec/EnvMat.lean`）**：
   - 形式化证明定理 1A（固定 `sel` 极限匹配）与定理 1B（$\mu_0 = 0$ 容量无关性）。
   - 证明距离排序奇点二分定理：当 $\forall \beta, n_{\text{real},\beta} \le \text{sel}_\beta$ 时，$\prod_\beta S_{\text{sel}_\beta}$ 不变缩并逐点恒等于无排序晶格有限和，故在等距简并流形 $\{r_{ij} = r_{ik}\}$ 上严格 $C^2$；当 $\exists \beta, n_{\text{real},\beta} > \text{sel}_\beta$ 时，在 $\{r_{i,\text{sel}_\beta} = r_{i,\text{sel}_\beta+1} < r_c\}$ 上产生 $C^{-1}$ 能量跳变（角向描述符）或 $C^0 \setminus C^1$ 力折点（纯径向描述符）。
3. **完整物理对称性与维里张量对称定理（`LeanDP/Spec/SymmetryVirial.lean`）**：
   - 证明总能量泛函 $E(\{\mathbf{r}_i\}, \mathbf{h})$ 对整体平移群 $\mathbb{R}^3$、正交群 $O(3)$ 及同种元素置换群 $\prod_\alpha S_{N_\alpha}$ 严格不变。
   - 证明总保守力恒为零（$\sum_{i=1}^N \mathbf{F}_i = \mathbf{0}$），并由 $SO(3)$ 李代数无穷小生成元 $\Omega^T = -\Omega$ 方向导数消失严格导出维里应力张量对称（$\Xi^T = \Xi$）。

### 2.2 第二层：`LeanDP-Cert`（导数与误差认证层）

1. **跨双尺度网格的 $C^2$ 保真与精确 Peano 余项定理（`LeanDP/Cert/Spline.lean`）**：
   - 在任意严格单调节点序列 $\{s_k\}$ 上，两端匹配 $(G_m, G_m', G_m'')$ 的分段五次埃尔米特样条在开区间 $(s_{\min}, s_{\max})$（含步长切换点 $s_{\text{ext}}$）严格 $C^2$ 连续；当步长满足 `BaseTabulate` 整除不变量时，查表索引算子与理论分段样条逐点一致。
   - 对 $G_m \in C^6([s_k, s_{k+1}])$ 及 $h_k = s_{k+1} - s_k$：
     $$\|G_m - \tilde{G}_m\|_{L^\infty([s_k, s_{k+1}])} \le \frac{h_k^6}{46080} \sup_{\xi \in [s_k, s_{k+1}]} |G_m^{(6)}(\xi)|,$$
     $$\|G_m' - \tilde{G}_m'\|_{L^\infty([s_k, s_{k+1}])} \le \frac{\sqrt{5}}{30000} h_k^5 \sup_{\xi \in [s_k, s_{k+1}]} |G_m^{(6)}(\xi)|.$$
2. **残差 `tanh` 网络的 6 阶 Riccati 区间泰勒喷流传播（`LeanDP/Cert/TaylorJet.lean`）**：
   - 对子区间 $I_k = [s_k, s_{k+1}]$，构造初始 1 维喷流 $S = (I_k, 1, 0, 0, 0, 0, 0)$。
   - 线性仿射层传播：$Z_d = S_d \mathbf{W}^{(l)} + \delta_{d,0}\mathbf{b}^{(l)}$（$d = 0, \dots, 6$）。
   - 激活层 Riccati 柯西递推：$Y_0 = \tanh(Z_0)$，$Q_d = \sum_{j=0}^d Y_j \odot Y_{d-j}$，且对 $d = 0, \dots, 5$：
     $$Y_{d+1} = Z_{d+1} - \frac{1}{d+1} \sum_{i=0}^{d} (i+1) Z_{i+1} \odot Q_{d-i}.$$
   - 残差连接（含 `dpmodel` 维度翻倍拼接 $[X_d, X_d]$）后得到输出喷流 $G_d(I_k)$，从而严格包络 $\sup_{\xi \in I_k} |G_m^{(6)}(\xi)| \in 720 \cdot |G_{6,m}(I_k)|$。
3. **截断—浮点舍入联合力误差上界泛函 $\mathcal{B}_{\text{force}}$**：
   - 综合描述符双线性缩并范数、拟合网络雅可比上界 $L_{\mathcal{F}}$ 与二阶导 Lipschitz 常数 $L_{J_{\mathcal{F}}}$，以及五次差商系数在机器精度 $\epsilon_{\text{mach}}$ 下的导数舍入放大项 $\frac{60 \epsilon_{\text{mach}} M_{0,k}}{h_k}$，给出显式可计算上界 $\mathcal{B}_{\text{force}}(\Delta s_1, \Delta s_2; \Theta, \epsilon_{\text{mach}})$。

### 2.3 第三层：`LeanDP-Bridge`（模型桥接与零测度边界测试层）

1. **`.dp` 模型静态良构审计器（`leandp audit`）**：解析 HDF5/JSON `.dp` 模型，检查 `davg`/`dstd` 各向同性与槽位均匀性、激活函数 $C^6$ 准入性、`exp_sw` 跳变幅值与 `BaseTabulate` 区间范围 $[s_{\min}, s_{\text{ext}}, s_{\max}]$。
2. **认证步长推荐器（`leandp certify-stride`）**：输入 `.dp` 权重、目标精度（`float64`/`float32`）与力误差容差 $\varepsilon_F$，在整除容许步长网格 $\mathcal{S}_{\text{adm}}$ 上最小化查表内存体积并输出满足 $\mathcal{B}_{\text{force}} \le \varepsilon_F$ 的最大安全步长 $(\Delta s_1^*, \Delta s_2^*)$。
3. **零测度几何奇异流形测试合成（`leandp synth-boundary`）**：确定性生成 6 类勒贝格零测度边界构型集（`r_eq_rs`、`r_eq_rc`、`equidistant_non_overflow`、`equidistant_sel_overflow`、`s_eq_sext_junction`、`zero_padded_coincident_ad`），反哺多后端 CI。

---

## 3. 里程碑规划与量化准出门禁（Milestones & Exit Gates）

| 里程碑 | 周期 | 核心交付物 | 量化准出门禁（Machine-Checkable Gates） |
| --- | --- | --- | --- |
| **M0** | 第 1 周 | 双栈仓库骨架、Design RFC v1.0、Day-1 Python 不变量与 6-Jet 参考实现、冻结基准 `.dp` 包 | `ruff check` + `ruff format --check` + `pytest` 100% 通过；契约身份哈希确定性复现 |
| **M1** | 第 2–3 周 | `LeanDP-Spec` 全部核心定理（开关分级、槽位连续/消去、排序二分、$E(3)$ 与维里对称、NaN-AD） | `LeanDP/Spec/` 下 `sorry` 计数 `== 0`；`lake build` 零错误通过 |
| **M2** | 第 4–5 周 | `LeanDP-Cert` 双尺度样条 $C^2$ 定理、Peano 余项定理与 `LeanCert` 二进区间 6-Jet 传播器 | `LeanDP/Cert/` 下 `sorry` 计数 `== 0`；样条经验误差 100% 被 Peano 上界包络（违规率 `== 0`） |
| **M3** | 第 6–7 周 | `LeanDP-Bridge` `.dp` 解析器、浮点舍入耦合认证器与主流体系（水/铜/有机小分子）步长标定 | 真实 `.dp` 模型上认证力上界违规率 `== 0`，且 `float64` 下保守比 $\mathcal{B}_{\text{force}} / \Delta F_{\max} \le 25.0$ |
| **M4** | 第 8 周 | 6 类零测度 `Boundary Golden Suite` 多后端对齐审计、1 ns NVE 能量守恒验证与上游 PR | `6/6` 奇异流形在 `dpmodel`/`pt`/`jax` 对齐误差 $\le 10^{-11}\ \mathrm{eV/\AA}$（`float64`）；压缩前后 1 ns NVE 漂移率差异 $\le 10^{-5}\ \mathrm{eV/(atom\cdot ns)}$ |

---

## 4. 可信计算基（Trusted Computing Base, TCB）边界审计表（v2.1 Fail-Closed 硬化闭环）

为消除形式化证明层与实验步长证书之间的“内核—脚本断层”，并对齐 `LeanCert` / `SafeVerify` / `RadiiPolynomial` 形式化科学计算工程规范，`LeanDP` v2.1 将全部紧致算子按数学职责垂直解耦为五个 `<1,100` 行的独立模块（`DyadicRoots.lean`、`MatrixNorms.lean`、`SphericalPacking.lean`、`EnvMatBounds.lean`、`DPModelCertifier.lean`，由 `TightForceBound.lean` 统一导出），编译进 Fail-Closed 硬化版原生二进制 `.lake/build/bin/leandp-cert`（`Main.lean`），并由 [`Tests/AxiomAudit.lean`](../Tests/AxiomAudit.lean) 与 `leanchecker --fresh` 实施环境级公理与 `.olean` 内核重放门禁：

| 组件模块 | 是否属于 TCB | 形式化/工程职责边界 |
| --- | --- | --- |
| **Lean 4 类型检查内核与 `leanchecker`** (`leanprover/lean4:v4.36.0`) | **是（核心 TCB）** | 独立核验并从头重放 `LeanDP/Spec/*.lean`、`LeanDP/Cert/*.lean` 与 `Tests/AxiomAudit.lean`，由 `collectAxioms` 全环境扫描钉死公理集严格包含于 `{propext, Classical.choice, Quot.sound}`（零 `sorryAx`、零 `native_decide` 泄漏）。 |
| **`Mathlib4` 实分析与 `LeanCert` 二进区间库** | **是（基础库 TCB）** | 以不可变 Commit SHA 锁定（`v4.36.0` / `fe6aa490`），提供经证明的微积分与显式定宽精度（`prec ≤ 0`）向外舍入二进区间算术（`IntervalDyadic`）。 |
| **编译态原生签发器 `.lake/build/bin/leandp-cert`** (`Main.lean` + `LeanDP/Cert/*`) | **是（执行态 TCB）** | 在编译后的 Lean 4 原生机器码内独立执行 6-Jet 传播、$p=4$ 迭代 Gram 谱范数、中心—半径雅可比、Delsarte 四球壳容量/半球矢量合力与单调环境矩阵区间包络，直接输出精确有理数证书与推荐步长 $\Delta s_1^*$。 |
| **Fail-Closed 二进有理数序列化边界** (`Main.lean` + `src/leandp/lean_backend.py`) | **是（I/O 胶水 TCB）** | 无损将 `.dp`/`.pt`/`.pb` 双精度权重映射为精确整数对 `(n, d)`，对 `d <= 0`、反转区间 `lo > hi`、`prec > 0`、非有限浮点数或维度失配强制 `Except.error` / `ValueError` 拒绝（严禁静默零值回退），并将有理上界经 `np.nextafter` 向 $+\infty$ 外舍入。 |
| **Python NumPy 镜像计算层** (`dp_audit.py` `use_lean_kernel=False`) | **否（已移出 TCB）** | 仅作为快速诊断镜像，由 `tests/test_tight_force_tcb.py` 与 `leandp-cert` 只读交叉校对（相对偏差 $< 10^{-3}$）。 |
| **经验探针构型合成、LAMMPS MD 驱动与绘图脚本** | **否（位于 TCB 之外）** | 用于经验误差下界测量、多后端对齐测试、长时动力学模拟与论文图表渲染。 |

---

## 5. 下一代架构演进路线图（P2 Roadmap：LCF 离线证书校验器与有限精度硬件语义）

借鉴 `TorchLean`（`Verify/Certificate/`）与 `FLARE`（IEEE-754 硬件舍入推导）的前沿范式，`LeanDP` 下一阶段演进按以下优先级推进：

1. **第一优先级（P2-A）—— LCF 式离线有理数证书工件与内核轻量校验器（进一步剥离编译态 C/JSON 运行时 TCB）**：
   - 扩展 `leandp-cert` 导出结构化离线有理数证书工件 `StrideCertificate`（记录模型规格有理哈希、各子区间 6-Jet 包络见证、$p=4$ Gram 矩阵幂无穷范数见证、四球壳 Abel 合成上界及最终不等式见证）；
   - 在 `LeanDP/Cert/` 内提供极简布尔核验函数 `verifyStrideCert : DPModelCertSpecRat → StrideCert → Bool` 及内核级可靠性定理 `verifyStrideCert_sound`，支持针对发版基准势函数生成独立 `.lean` 证书模块，由 `lake build` + `leanchecker --fresh` 在纯内核信任基下完成零编译器信任核验。
2. **第二优先级（P2-B）—— 标量多态算子 IR 与 IEEE-754 有限精度查表舍入语义**：
   - 将 `tabulate_fusion` 与 `DPA-4c` 霍纳（Horner）求值中的局部坐标减法 `(s - s_k)`、`float32`/`float64` 乘加舍入、次正规数下溢及 `BaseTabulate` `np.arange` 网格节点累积漂移纳入显式 IEEE-754 有限精度执行语义，用形式化定理端到端导出硬件舍入误差包络项。
