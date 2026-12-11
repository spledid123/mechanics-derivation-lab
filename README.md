# 力学公式推导 MCP · v0.3.0

供 DSH、Codex、DeepSeek 等宿主 Agent 调用的本地符号与力学推导插件。底层由 **SymPy**（符号代数/微积分/复变/张量/分析力学）、**mpmath**（高精度数值求根与复围道积分）、**Z3**（非线性实数/整数算术 SMT 证明与反例搜索）和 **Pint**（量纲检查与单位换算）共同驱动，**SQLite** 保存分支、条件与核验记录。宿主 Agent 负责理解问题、规划路线、并行委派子 Agent 和撰写解释。

支持微积分、多重积分、拉普拉斯/傅里叶变换、**复变极点分类/留数/留数定理围道积分**、**高精度数值求根与复路径积分**、**Z3 SMT 不等式证明与反例搜索**、常/偏微分方程（ODE/PDE）、代数与集合求解、线性代数与矩阵微积分、笛卡尔/柱/球坐标向量微积分、连续介质与**任意阶张量爱因斯坦缩并**、变分与**拉格朗日/哈密顿分析力学方程**、差分权重、量纲分析、单位换算及假设推理。插件本身不需要 API key，不加载语言模型，也不执行大型 PDE/DNS 网格模拟。

## 安装与接入

支持 Python 3.12。Linux/macOS 将下列 `Scripts/python.exe` 换成 `bin/python`。在项目目录运行：

```powershell
uv venv --python 3.12 .plugin-venv
uv pip install --python .plugin-venv/Scripts/python.exe -r requirements.lock
uv pip install --python .plugin-venv/Scripts/python.exe --no-deps .
```

将 [Codex 配置示例](examples/codex-mcp.toml)、[通用 MCP 配置](examples/mcp.json) 或 [DSH 配置条目](examples/dsh-mcp.yaml) 合并到宿主配置，按实际安装位置修改绝对路径。宿主启动命令：

```text
<安装路径>/.plugin-venv/Scripts/python.exe -m math_agent.server
```

服务使用 stdio 交互；建议通过 `MATH_MCP_DATA_DIR` 指定数据目录（默认 `.mechanics-mcp/`）。

## 七个 MCP 工具

所有参数外层均为 `{"request": {...}}`。完整操作表见 [接口文档](docs/design.md) 与 [宿主使用说明](docs/host-instructions.md)。

| 工具 | 用途 |
| --- | --- |
| `derivation_context` | 第 1 步：创建问题、声明符号/函数（`kind="function"`）/单位/结构化约束 `constraints`/文字条件、更新条件、分叉 |
| `symbolic_math` | 第 2 步：调用 **61 种**符号/复变/数值/SMT/张量/力学/量纲操作，返回全部结果、LaTeX、`expression_ids` 与定义域要求 |
| `record_step` | **仅限**非计算类物理建模假设、近似或定性说明（永久标记 `unverified`，严禁用它代替 `symbolic_math` 记录常规公式推导） |
| `verify_step` | 第 3 步：按操作类型执行回代、反求导、带区间奇点扫描的 FTC、洛朗留数与 `mpmath` 复围道核验、ODE/PDE 回代、矩阵逆/特征对、差分精度、高精度数值残差、Z3 SMT 证明、量纲或参考公式残差检查 |
| `read_derivation` | 查询分支记录、条件版本、过期标记和检查记录 |
| `compare_derivations` | 检查过期与条件一致后比对两条路线的单个结果；支持 `ignore_text_assumptions` 与 `check_solution_set` |
| `export_derivation` | 第 4 步：将分支推导程序化原生导出为中文 `markdown`（默认）、中文 `latex`（`ctex`）、`json` 或独立可运行 `python`，支持直接落盘 |

并行由宿主发起：主 Agent 建立问题后为子 Agent 分别 `fork` 独立分支。服务使用常驻工作进程池（默认并发 2、单次超时 30 秒），避免重复冷启动 SymPy，超时或取消时强制终止并重建对应工作进程。

> **接入 DeepSeek 等通用 MCP 客户端提示**：建议将 [宿主使用说明](docs/host-instructions.md) 中的简短系统提示词加入客户端指令，明确要求所有计算步骤调用 `symbolic_math`、关键结论调用 `verify_step`，避免模型在思维链口算后直接用 `record_step(kind="inference")` 抄写过程。

## 开发与测试

```powershell
.\.math-venv\Scripts\ruff.exe check src tests
.\.math-venv\Scripts\python.exe -m unittest discover -s tests -v
.\.math-venv\Scripts\python.exe scripts/demo_mcp.py
.\.math-venv\Scripts\python.exe scripts/demo_discretization.py
.\.plugin-venv\Scripts\python.exe scripts/smoke_installed.py
```

真实 Codex 小样评测在 CLI 登录后运行：

```powershell
.\.math-venv\Scripts\python.exe scripts/evaluate_codex.py
```
