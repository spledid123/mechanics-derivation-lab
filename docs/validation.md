# v0.3.0 验收记录

日期：2026-12-10。环境：Windows、Python 3.12.12、SymPy 1.14.0、mpmath 1.3.0、z3-solver 5.5.0.0、MCP SDK 2.3.0、Pint 0.26.2、Pydantic 2.14.4。

## 程序检查

当前本地自动测试 **47 项**全部通过（`.\.math-venv\Scripts\python.exe -m unittest discover -s tests -v`）：

| 测试文件 / 测试组 | 项数 | 检查范围 |
| --- | --- | --- |
| `tests/test_plugin.py` (`MathEngineTests`) | 19 | 数学解析、定义域要求、全部返回根、反例过滤、单位/量纲、符号性质与约束冲突校验 |
| `tests/test_plugin.py` (`ServiceTests`) | 10 | SQLite 持久化、分叉隔离、条件版本与过期标记、超时/取消与并发常驻进程池、原生导出 |
| `tests/test_plugin.py` (`ExpandedCapabilitiesTests`) | 6 | 结构化约束 `refine`/`ask`、单位换算、柱/球坐标向量微积分、超弹性矩阵求导、ODE 导数边值与 PDE 核验、变换与线性代数自动检查 |
| `tests/test_mcp_protocol.py` (`MCPProtocolTests`) | 2 | MCP SDK 真实工具发现/参数校验/报错；stdio 子进程并行调用与重启后持久化读取 |
| `tests/test_v030_features.py` (`V030FeatureTests`) | 10 | `input_latex` 负号与未求值乘法渲染修复、奇点/极点分类与区域过滤、留数与洛朗自动核验、留数定理围道积分与 `mpmath` 复围道交叉检验、定积分内部奇点保护、超越方程与 8 次多项式 `nsolve`、实/复路径 `nintegrate`、Z3 `smt_check` 与 `ask` 回退、高阶张量 `einsum` 与拉格朗日/哈密顿方程、LLM 防偷懒警告与分叉分支状态隔离导出 |

* **代码风格与静态检查**：`ruff format --check` 与 `ruff check src tests` 0 错误通过。
* **独立安装与冒烟**：已构建 `dist/mechanics_derivation_lab-0.3.0-py3-none-any.whl` 并安装至独立 `.plugin-venv`；运行 `.\.plugin-venv\Scripts\python.exe scripts/smoke_installed.py` 确认从 `.plugin-venv\Lib\site-packages\math_agent` 加载，发现全部 **7 个工具**并通过端到端 stdio 核验。
* **CI**：GitHub Actions 已配置 Windows/Linux 同类检查（本地验收不宣称远端 Linux 已实测）。

## 确定性 MCP 推导与真实科研验证案例

### 1. 内置确定性回放脚本

* `scripts/demo_mcp.py`：真实 MCP stdio 并行双分支（`momentum` / `variation`）推导平面 Poiseuille 流，两条路线均得 $v(y) = \frac{p_x y(y-h)}{2\mu}$ 与 $Q = -\frac{p_x h^3}{12\mu}$，ODE 与边界回代状态均为 `ode_residual_checked`，跨分支流量差残差为零。
* `scripts/demo_discretization.py`：推导一维上风对流 + 显式中心扩散联合时间步限制 $0 \le \Delta t \le \frac{\Delta x^2}{U\Delta x + 2D}$，差分权重、放大因子残差与不等式求解全程由工具验证。

### 2. 真实科研笔记与期刊论文实测（基于 stdio MCP + 原生中文 Markdown 导出）

以下案例在 v0.2.0–v0.3.0 迭代中通过真实 MCP 服务完成符号/量纲核验并原生导出报告：

| 实测课题 | 覆盖能力 | 关键发现 / 核验结论 |
| --- | --- | --- |
| 月球斜坡太阳入射角 Eq. (7) 合并证明 | 三角化简、向量投影、参考残差核验 | 合并公式精确成立（残差为 `0`） |
| 一维半无限大 Stefan 融化问题笔记核验 | 相似变换、ODE/初边值求解、误差函数积分、量纲 | 检出原笔记 5 处数学/系数错误并完成最小修正 |
| 二维边界层方程无量纲化 | 链式求导、代入替换、量纲与无量纲数 | 证明主方程无量纲化正确，并检出能量方程忽略黏性耗散 $Ec/Re_L$ 的隐含前提与偏导笔误 |
| 熟化：LSW 理论推导笔记核验 | 球坐标拉普拉斯算子、渐近分析、数值估算 | 检出球坐标拉普拉斯笔误、$\langle R^2\rangle$ 与 $\langle R\rangle^2$ 混淆及冰-汽扩散时间量级误差 |
| 二维隐式（BTCS/ADI）与二元耦合扩散差分格式 | 有限差分权重、矩阵代数、稳定性分析 | 导出完整离散格式与截断误差验证报告 |
| 3D 球棍体系几何参数（逃逸概率与弦长分布） | 积分、概率分布推导与期望验证 | 严格证明弦长分布 $f(l)=l/2, \langle l\rangle=4/3$，给出精确逃逸概率闭式解 $p_p = 3(1-\sqrt{1-(R-1)^2})$ |
| 论文核验：*Phys. Rev. Fluids* **11**, 064607 (2026) | 傅里叶盒滤波核、泰勒渐近、向量恒等式、Biot-Savart 环量、色散求根、量纲 | 验证第 II 节 Eq. (12)、第 III 节 Eqs. (25)/(26)/(30) 与第 IV 节 Eq. (38) 及量纲正确；检出第 4 页 $\alpha\to-\infty$ 系数差 2 倍（$16\pi^2$ 误作 $32\pi^2$）、第 III 节 Eq. (28) 符号反了且 Eq. (36) 主值证 $I=0$ 对线性阻尼存在数学悖论、第 IV 节左端点 $K_1\approx 30.0554$ 等问题 |

## 能力边界与持续验证

* **本工具适用范围**：解析推导、微积分/变换、复变极点与留数围道积分、ODE/PDE 解析与残差回代、高次/超越方程高精度数值求根、多变量非线性实数不等式 Z3 证明、任意阶张量缩并、拉格朗日/哈密顿方程、量纲/单位核验及原生报告导出。
* **明确不在范围内**：高分辨率 PDE/DNS 网格模拟（如 $2048\times 2048$ 伪谱计算）、抽象测度论/泛函分析级形式化定理证明（如 Fubini 定理、广义函数收敛性，需借助 Lean 4 + Mathlib）。
* **回归要求**：每次修改解析器、假设推理、分支存储、复变/数值/SMT 模块或导出器时，均须通过 `ruff check`、全套 `unittest` 及独立 `.plugin-venv` wheel 冒烟测试。
