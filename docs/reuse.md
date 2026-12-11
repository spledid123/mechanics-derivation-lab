# 现有项目复用评估与技术选型

## 是否有必要自建独立封装

如果目标只是让 Agent 调用基础微积分、方程求解和公式存档，直接接入 SymKit MCP 就有价值，不必维护第二套同类服务。SymKit 已经有推导会话、条件、验证和来源记录；这些不是本项目首创。[上游仓库](https://github.com/LBurny/symkit-mcp)

本项目保留小型独立实现，是为了满足明确提出的工程与科研需求：同一主 Agent 委派多条路线、显式 `derivation_id/branch_id` 隔离分支条件、常驻受限计算进程池、原生中文 Markdown/LaTeX/JSON/Python 导出、严格区分“计算完成”与“多层次核验”，以及在单一 MCP 中有机整合 **SymPy + mpmath + Z3 + Pint**。底层引擎全部复用成熟开源库，协议复用官方 MCP SDK，存储使用 SQLite，没有重写数学内核，也没有再造 Agent 框架。

## 参考仓库评估与取舍

早期调研阶段直接检查了本地 `references/` 克隆源码（`references/` 不进入 wheel，也不作为运行依赖）。结论绑定以下提交：

| 项目 | 检查提交 | 观察与采用方式 |
| --- | --- | --- |
| [SymKit MCP](https://github.com/LBurny/symkit-mcp) | `614d855cb6f6acabed05d539798e00c9637f6add` | 最贴近需求；参考统一符号入口、步骤来源、条件与检查分离。未将其作为第二个运行后端 |
| [Physics Intern](https://github.com/huggingface/physics-intern) | `41d75f998710948e90b9254fba1cc501fe09fc84` | 参考物理问题中的规划、工具调用和验证流程；宿主已承担 Agent 调度，无需搬入完整系统 |
| [Solver Agent](https://github.com/starrfree/solver-agent) | `dbffbe0681f3d80f0463b5ddef33e998b5898022` | 应用与模型编排范围超出当前 MCP 插件，无需接入其 Web 和模型层 |
| [TensorDerive](https://github.com/QuackFrog/TensorDerive) | `392fbe48827355e47ab9d897eea0bb01870f358e` | 本构与张量案例可作题目参考；被检查脚本存在导入和占位验证问题，未作为计算或验证依赖 |

SymKit 克隆的许可证为 Apache-2.0，TensorDerive 为 MIT，Solver Agent 声明 AGPL-3.0-or-later。Physics Intern 克隆根目录未发现 LICENSE。本项目没有复制这些仓库的实现。

### SymKit 关键差异观察

* 源码 `src/symkit_mcp/tools/_state.py` 使用全局 `_current_session` 和 `_current_context`，多子 Agent 并行调用时存在隐式会话切换风险；本项目所有工具均强制显式传 `derivation_id` + `branch_id`，以分支快照和不可变步骤实现隔离。
* 检查提交中 `src/symkit/domain/lean_translation.py:clear_denominators` 分别取等式两侧分子，可能丢弃不同分母导致等价性失真；本项目保留 `domain_requirements` 并按原表达式残差检验。

### TensorDerive 关键差异观察

* 检查提交中存在缺失导入以及 `felupe_numerical_validation` 未实际执行回调却固定返回 `PASS` 的占位校验问题；本项目严格区分符号残差、高精度数值残差、Z3 证明、反例、未解决与执行失败，不提供虚假通过状态。

## 后端引擎演进（v0.1.0 → v0.3.0）

* **v0.1.0–v0.2.0**：以 **SymPy + Pint** 为核心，覆盖微积分、ODE/PDE、矩阵/向量微积分、变分、离散权重与量纲分析，验证了多数经典物理与力学推导。
* **v0.3.0 增量补强（针对真实论文与科研推导暴露的短板）**：
  1. **启用 `mpmath`（SymPy 自带，零额外依赖）**：补齐高次多项式全根求解、超越方程高精度求根（`nsolve`）及复平面围道高精度数值积分（`nintegrate`，并作为 `contour_integral` 留数定理的独立数值交叉核验）。
  2. **接入 `z3-solver`（MIT 许可，纯 Python wheel）**：补齐 SymPy `ask`/`reduce_inequalities` 在多变量非线性实数不等式（稳定性判据、正定条件、参数可行域、含参极点位置判定）上频繁返回 `unresolved` 的短板，提供可判定证明与精确反例模型。
  3. **开放 SymPy 内置 `sympy.tensor.array` 与分析力学能力**：提供任意阶张量 `einsum` 缩并、拉格朗日动力学方程与哈密顿正则方程（暂不引入固体力学专用梁/桁架模块）。
* **为何暂不接入 Lean 4 / 大型数值求解器**：
  * **Lean 4 + Mathlib** 仅在需要形式化证明抽象分析定理（如测度论 Fubini 定理、广义函数收敛性与极限交换）时有必要，维护与翻译成本高；当前符号/数值/SMT 核验已明确标注范围，不伪称为 Lean 形式化证明。
  * **大型数值仿真（DNS/FEM/CFD）** 超出本轻量 MCP 定位，应由专用数值工作流承担。
