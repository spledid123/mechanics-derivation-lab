# 实现与接口（v0.3.0）

## 组成与职责

```text
用户 → DSH / Codex / DeepSeek 宿主 Agent → 子 Agent（可选）
                ↓ 七个 MCP 工具，显式 derivation_id + branch_id
        MCPServer / Pydantic 参数校验 (server.py / models.py)
                ↓
        Service + SQLite WAL 分支/步骤/检查记录 (service.py / storage.py / exporter.py)
                ↓ 异步并发信号量 + 常驻工作进程池 (executor.py / worker.py)
        受限数学 AST 解析 (parsing.py) → 数学内核编排 (engine.py)
                ├─ SymPy 符号代数/微积分/ODE/PDE/向量 (engine.py)
                ├─ 复变奇点/留数/留数定理围道积分 (complex_analysis.py)
                ├─ mpmath 高精度数值求根与复路径积分 (numeric.py)
                ├─ Z3 非线性实数/整数 SMT 证明与反例 (smt.py)
                ├─ 任意阶张量缩并与拉格朗日/哈密顿方程 (mechanics.py)
                └─ Pint 量纲检查、Π 群与单位换算 (units.py)
```

模型、API key、子 Agent 编排和最终解释属于宿主。插件负责安全的符号/数值/SMT/量纲运算、持久化、有限范围核验与原生报告导出。计算时不持有数据库写锁，工作进程复用以消除重复导入开销，超时或取消时强杀并自动拉起新进程。

## 接口约定

七个工具均接收一个 `request` 对象，拒绝未知顶层字段，`api_version = "1"`。每个工具的 `description` 与关键字段 `Field(description=...)` 直接内置工作流与参数速查说明，不依赖客户端透传 server-level `instructions`。

表达式通过受限 AST 解析（禁止 `eval`/`sympify` 与任意属性访问），支持显式乘法、`**`/`^`、链式比较（`0 <= z <= 1`）、布尔运算（`& | ~`）、矩阵/列表下标切片、矩阵 `.T`/`.H`、`.subs(...)`、以及连续介质张量辅助函数（`dot/cross/outer/norm/sym_part/skew_part/dev_part/double_contraction/invariants`）。导出或返回 `input_latex` 时会先对嵌套未求值乘法/加法做等价展平正规化，避免符号负号渲染错乱。

### 1. 上下文与分支（`derivation_context`）

`action` 支持 `create/get/update/fork`：
* `symbols`：支持标量或函数（`kind="function"`），性质覆盖 SymPy 常用假设（`real/complex/positive/negative/nonnegative/nonpositive/nonzero/zero/integer/even/odd/rational/irrational/finite/infinite/commutative`），以及 Pint `unit`。
* `constraints`：结构化数学关系列表（如 `["a > b", "0 <= z <= 1"]`），参与 `refine`、`ask`、`smt_check`、围道极点判定与反例过滤。
* `assumptions` / `boundary_conditions`：物理假设与边界说明文本。
* `update` 需携带 `expected_revision`；条件修改后旧步骤自动标记 `stale`。

### 2. 符号、复变、数值、SMT、力学与量纲操作（`symbolic_math`）

支持通过 `expression_id="step_id:index"` 与 `expression_part="whole|lhs|rhs"` 复用前序结果并继承 `domain_requirements`。支持 **61 种**操作（参数报错时会直接提示该操作允许的参数列表）：

| 类别 | operation | 关键 parameters |
| --- | --- | --- |
| 化简与变形（14） | `simplify`, `expand`, `factor`, `trigsimp`, `powsimp`, `radsimp`, `cancel`, `together`, `apart`, `collect`, `nsimplify`, `refine`, `substitute`, `evalf` | `expand.hints`, `apart.variable`, `collect.variable(s)`, `refine.assumptions`, `substitute.substitutions`, `evalf.precision/substitutions` |
| 微积分与变换（9） | `diff`, `integrate`, `series`, `limit`, `summation`, `laplace_transform`, `inverse_laplace_transform`, `fourier_transform`, `inverse_fourier_transform` | `diff` 支持混合偏导 `variables`；`integrate` 支持单/多重积分；`series` 支持 `remove_order` |
| 复变分析（3） | `singularities`, `residue`, `contour_integral` | `singularities`: `variable`, `region`（`complex/real/upper_half_plane/lower_half_plane/unit_circle/disk`）, `center`, `radius`；`residue`: `variable`, `point`；`contour_integral`: `variable`, `contour`（含 `explicit_poles`）, `orientation`, `poles` |
| 方程、不等式与微分方程（7） | `solve`, `solveset`, `linsolve`, `nonlinsolve`, `reduce_inequalities`, `dsolve`, `pdsolve` | `solve`/`linsolve`/`nonlinsolve`/`reduce_inequalities` 同时兼容单数 `variable` 与复数 `variables`；`dsolve` 支持方程组 `functions` 及函数/导数边值 `ics`；`solveset` 支持 `domain` |
| 高精度数值计算（2） | `nsolve`, `nintegrate` | `nsolve`（`mpmath`）支持初值/区间、多元方程组以及 `all_poly_roots=true` / `real_only=true` 求高次多项式全根；`nintegrate`（`mpmath.quad`）支持实无穷区间、分段点 `points`、复多边形路径 `path` 与圆弧 `contour="circle"` |
| 线性代数、矩阵微积分与高阶张量（13） | `determinant`, `inverse`, `rank`, `nullspace`, `rref`, `charpoly`, `eigenvalues`, `eigenvects`, `matrix_exp`, `jacobian`, `hessian`, `matrix_diff`, `tensor_contract` | `matrix_diff` 支持对矩阵变量求导（如 $\partial W / \partial F$）；`tensor_contract` 基于 `sympy.tensor.array` 支持任意阶张量 `einsum`（如 `"ijk,jk->i"`）、`axes` 缩并、`permutation` 与 `outer=true` |
| 向量微积分（4） | `gradient`, `divergence`, `curl`, `laplacian` | `variables` + `coordinate_system`: `cartesian` / `cylindrical` / `spherical` |
| 离散、变分与分析力学（4） | `finite_diff_weights`, `euler_equations`, `lagrange_equations`, `hamilton_equations` | `finite_diff_weights` 支持最多 31 个节点；`lagrange_equations` 支持广义坐标、广义力 `forces`，同时返回广义动量与能量函数；`hamilton_equations` 返回正则方程并支持可选泊松括号 `observable` |
| 量纲、单位与逻辑/SMT（5） | `dimensions`, `pi_groups`, `convert_units`, `ask`, `smt_check` | `dimensions` 支持矩阵逐元素与关系式；`convert_units` 支持数值与符号换算；`ask` 在 SymPy 返回 `None` 时自动回退 **Z3**；`smt_check` 支持 `mode="prove"\|"sat"` 与 `timeout_ms` |

### 3. 记录、核验、比对与原生导出

* `record_step`：仅用于非计算类物理建模、近似与定性说明（初始状态 `unverified`）；若调用 `kind="inference"` 或携带 `expression`，返回值附带纠偏 `warning` 提醒优先使用 `symbolic_math` + `verify_step`。
* `verify_step`：
  * 传入 `reference` 时做符号残差化简与精确有理数反例搜索（考虑 `constraints` 与 `domain_requirements`）。
  * 内置自动核验覆盖：`dimensions`、`solve`/`linsolve`/`nonlinsolve`/`solveset`(FiniteSet)、`nsolve`（`mpmath` 升高精度残差检查，返回 `numerically_checked`）、`dsolve`（含函数值与导数初边值）、`pdsolve`、不定积分反求导、**定积分原函数 FTC 检查（先扫描 $(a,b)$ 内部实奇点，检出奇点时拒绝误判）**、`residue`（洛朗 $(z-z_0)^{-1}$ 系数与 $m$ 阶极点极限公式交叉检验）、`contour_integral`（逐极点洛朗核验 + 具体围道下独立 `mpmath.quad` 复围道数值交叉核验）、`smt_check`（返回 `smt_proved` 或 `counterexample`）、11 种等价变形前后残差、`inverse`（$A A^{-1}=I$）、`eigenvalues`、`eigenvects`、`nullspace`、`finite_diff_weights`。
* `compare_derivations`：支持 `ignore_text_assumptions`（仅按 `symbols` + `constraints` 判等）和 `check_solution_set`（比较方程比例/解集等价性）。
* `export_derivation`：原生将分支推导程序化导出为中文 `markdown`（默认，每步渲染为“算子 + 输入 = 结果”LaTeX 方程，依赖引用自动转为“第 N 步”）、中文 `latex`（`\usepackage{ctex}` 完整 `.tex` 或 `standalone=false` 片段）、`json`（附 `effective_status`）或独立可运行 `python` 脚本。
  * 步骤状态解析严格分支隔离：渲染时优先读取当前分支该步骤最新一条非 `unresolved` 的核验记录，不污染父分支，也兼容历史库记录。
  * 返回统计 `calculation_count` 与 `verified_count`；当两者为 0 时自动附带 `warnings` 提醒。
  * 支持 `output_path` 写盘（相对路径落于 `<data_dir>/exports/`，绝对路径写至指定位置）、`step_ids` 精选步骤与 `include_stale` 过滤。

## 运行配置与预算

| 环境变量 | 默认值 | 含义 |
| --- | --- | --- |
| `MATH_MCP_DATA_DIR` | 当前目录 `/.mechanics-mcp` | SQLite 保存目录 |
| `MATH_MCP_WORKERS` | `2` | 常驻计算工作进程上限 |
| `MATH_MCP_TIMEOUT` | `30` | 单次计算超时秒数，超时终止并重建进程 |

安全与规模上限：单表达式 ≤ 32,768 字符 / 4,096 AST 节点，矩阵/张量 ≤ 1,000 项，微/展开阶数 ≤ 30，数值幂绝对值 ≤ 200，Z3 单次超时 ≤ 15,000 ms，单次返回 ≤ 2,000,000 字符。
