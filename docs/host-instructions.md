# 给宿主 Agent 的使用说明

下列说明可直接加入 DSH、Codex、DeepSeek 等宿主客户端的项目指令或系统提示词。七个工具的 schema、参数速查与防误用说明也已内置于各工具的 `description` 中。

## 快速系统提示词（可直接粘贴至 DeepSeek 等通用 MCP 客户端）

> 使用 `mechanics` MCP 进行数学/物理推导时必须遵守：
> 1. **禁止口算后用 `record_step` 记推导步骤**。所有化简、代入、求导、积分、解方程、留数/围道积分、张量缩并、拉格朗日/哈密顿方程、量纲检查、不等式证明必须调用 `symbolic_math` 实际计算。
> 2. `record_step` 只能用来记录物理建模假设、近似前提或无法符号化的定性说明，严禁把常规公式推导写成 `record_step(kind="inference")`。
> 3. 每个关键推导结果必须调用 `verify_step` 验证通过后，再调用 `export_derivation` 导出报告。

## 完整工作流规范

1. **先建立 `derivation_context`**：列出已知方程、几何、符号、单位、参数符号、结构化数学约束 `constraints`（如 `"a > b"`）和初边界条件。用 `record_step` 将自己提出的建模、近似与用户给定条件区分开。关键条件缺失时保留通解或条件分支。
2. **所有数学计算必须调用 `symbolic_math`**：不能凭叙述声称工具已经计算。声明函数 `kind="function"`，使用 `Eq(...)` 和显式乘法（`*`、`**`）。继续变换优先用 `expression_id`，避免手抄造成定义域条件丢失。
3. **保留全部分支与条件**：保留所有返回根、积分常数、余项与 `domain_requirements`。解的筛选需要单独给出物理依据。无量纲群只能给出可能的函数关系；比例常数和未知函数不能由量纲凭空确定。
4. **合理选用复变、数值与 SMT 工具**：
   - 遇到环路积分/复积分优先用 `singularities` → `residue` / `contour_integral`；注意检查返回中的 `boundary_poles`、`undecided_poles`、`branch_point_hints` 与大圆弧衰减提示 `arc_check`，不把围道闭合条件默认当成已证明。
   - 遇到 5 次以上多项式或超越方程，使用 `nsolve`（多项式全根可设 `all_poly_roots=true`）；复杂数值或复围道验证可使用 `nintegrate`。
   - 遇到多变量非线性实数不等式（稳定性判据、正定性、参数可行域），优先调用 `smt_check`（或 `ask`，其内部会自动回退 Z3）。
5. **并行分叉隔离**：并行时由主 Agent 先从同一条件表 `fork` 不同 `branch_id`，每个子 Agent 固定使用自己的分支。分叉在委派前完成，不让子 Agent 来回切换同一个全局会话。插件不创建子 Agent；宿主没有委派能力时，可顺序执行两个分支。
6. **核验关键式与诚实报告范围**：积分反求导、带区间奇点检查的 FTC、洛朗留数/复围道数值交叉检查、解回代、ODE/PDE 及边值检查、Z3 SMT 证明、高精度数值残差、量纲检查是不同范围的证据。差分格式需检查 Taylor 系数，稳定性需检查放大因子在全部允许波数上的界，而非几个波数样点。
7. **跨分支比对**：两条路线分别完成后，用 `compare_derivations` 比较单个目标表达式。`conditions_differ` 时先分析条件差异，不强行归为一致（仅文本假设表述不同时可按需传 `ignore_text_assumptions=true`）。两条路线得到同式只是交叉检查，仍可能共享同一错误物理假设。
8. **区分状态标签**：`computed`、`symbolically_checked`、`numerically_checked`、`smt_proved`、`ode_residual_checked`、`pde_residual_checked`、`solution_residuals_checked`、`dimensionally_consistent`、`counterexample`、`unresolved` 和 `stale_context` 含义不同。检查未覆盖的步骤保持未验证；未解决不改写为通过。
9. **交付与导出**：完成后调用 `export_derivation` 导出中文 Markdown 报告（默认格式，也支持 `latex`/`json`/`python`）。最终解释列出问题与符号约定、编号公式、建模或近似依据、适用范围及逐项核验状态。工具报错时记录错误或按提示改写为支持的数学步骤，不伪造结果。

并行委派示例：主 Agent 在同一问题下创建 `momentum` 和 `variation`，分别推导速度并积分到流量 `Q`；两者使用总间隙 `h`、`p_x=dp/dx` 和无滑移条件。每个子 Agent 返回公式、检查状态、最后 `step_id`，主 Agent 比较流量并解释符号。可运行案例见 `scripts/demo_mcp.py`。

对于离散方法，最终交付应明确空间/时间格式、截断误差、放大因子和步长条件。例如上风对流加显式中心扩散，应检查联合限制，不能只列彼此独立的 CFL 和扩散条件。无需运行网格或时间推进。
