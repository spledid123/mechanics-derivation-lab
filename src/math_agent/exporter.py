"""Programmatic native export of derivation branches to Markdown, LaTeX, JSON, and Python."""

from __future__ import annotations

import json
import pprint
import re
from datetime import UTC, datetime
from pathlib import Path

from math_agent.models import API_VERSION

KIND_ZH = {
    "symbol": "标量",
    "function": "函数",
    "modeling": "建模假设",
    "approximation": "近似处理",
    "inference": "推理步骤",
    "note": "备注",
}

PROP_ZH = {
    "real": "实数",
    "complex": "复数",
    "positive": "正数",
    "negative": "负数",
    "nonnegative": "非负",
    "nonpositive": "非正",
    "nonzero": "非零",
    "zero": "为零",
    "integer": "整数",
    "even": "偶数",
    "odd": "奇数",
    "rational": "有理数",
    "irrational": "无理数",
    "finite": "有限",
    "infinite": "无穷",
    "commutative": "可交换",
}

OP_ZH = {
    "simplify": "化简",
    "expand": "展开",
    "factor": "因式分解",
    "trigsimp": "三角化简",
    "powsimp": "幂次化简",
    "radsimp": "根式化简",
    "cancel": "有理式约分",
    "together": "通分合并",
    "apart": "部分分式分解",
    "collect": "合并同类项",
    "nsimplify": "有理/解析近似化简",
    "refine": "按假设精化",
    "substitute": "代入替换",
    "evalf": "高精度数值求值",
    "diff": "求导",
    "integrate": "积分",
    "series": "级数展开",
    "limit": "求极限",
    "summation": "符号求和",
    "laplace_transform": "拉普拉斯变换",
    "inverse_laplace_transform": "拉普拉斯逆变换",
    "fourier_transform": "傅里叶变换",
    "inverse_fourier_transform": "傅里叶逆变换",
    "singularities": "奇点与极点分析",
    "residue": "留数计算",
    "contour_integral": "围道积分（留数定理）",
    "solve": "方程求解",
    "solveset": "解集求解",
    "linsolve": "线性方程组求解",
    "nonlinsolve": "非线性方程组求解",
    "nsolve": "高精度数值求根",
    "nintegrate": "高精度数值/围道积分",
    "reduce_inequalities": "不等式化简求解",
    "dsolve": "常微分方程求解",
    "pdsolve": "偏微分方程求解",
    "determinant": "行列式",
    "inverse": "矩阵求逆",
    "rank": "矩阵秩",
    "nullspace": "零空间",
    "rref": "行最简形",
    "charpoly": "特征多项式",
    "eigenvalues": "特征值",
    "eigenvects": "特征值与特征向量",
    "matrix_exp": "矩阵指数",
    "jacobian": "雅可比矩阵",
    "hessian": "海森矩阵",
    "matrix_diff": "矩阵求导",
    "gradient": "梯度",
    "divergence": "散度",
    "curl": "旋度",
    "laplacian": "拉普拉斯算子",
    "tensor_contract": "高阶张量缩并",
    "finite_diff_weights": "有限差分权重",
    "euler_equations": "欧拉-拉格朗日方程",
    "lagrange_equations": "拉格朗日动力学方程",
    "hamilton_equations": "哈密顿正则方程",
    "dimensions": "量纲检查",
    "pi_groups": "无量纲 Π 群",
    "convert_units": "单位换算",
    "ask": "假设谓词推理",
    "smt_check": "Z3 SMT 逻辑/不等式核验",
}

STATUS_ZH = {
    "symbolically_checked": "符号残差为零",
    "numerically_checked": "高精度数值残差通过",
    "smt_proved": "Z3 SMT 严格证明",
    "ode_residual_checked": "ODE 及初边值回代通过",
    "pde_residual_checked": "PDE 回代通过",
    "solution_residuals_checked": "求解根回代通过",
    "dimensionally_consistent": "量纲一致",
    "dimensionally_inconsistent": "量纲不一致",
    "counterexample": "发现反例",
    "unresolved": "未解决",
    "stale_context": "上下文已过期",
    "conditions_differ": "分支条件不一致",
    "unverified": "未核验",
}

METHOD_ZH = {
    "exact symbolic residual": "精确符号残差检验",
    "exact substitution witness": "精确数值代入反例",
    "exact constant difference": "精确常数差反例",
    "dimensional analysis only": "仅量纲一致性检验",
    "equation proportionality / solveset equivalence": "方程比例/解集等价检验",
    "solveset mismatch": "解集不一致",
    "characteristic determinant det(A - lambda*I) = 0": "特征行列式检验",
    "eigenpair check A*v = lambda*v": "特征对回代检验",
    "nullspace check A*v = 0": "零空间回代检验",
    "full column rank check for empty nullspace": "满列秩空零空间检验",
    "antiderivative FTC check (assumes no interior singularity)": "原函数牛顿-莱布尼茨检验（假定区间内无奇点）",
    "antiderivative FTC check (interior singularity scan clean)": "原函数牛顿-莱布尼茨检验（区间内无奇点）",
    "antiderivative FTC check (some candidate singularities had undecided position)": "原函数牛顿-莱布尼茨检验（部分候选奇点位置未定）",
    "Laurent series coefficient of (z - z0)^(-1)": "洛朗展开 (z-z₀)⁻¹ 系数交叉检验",
    "Laurent series coefficient mismatch": "洛朗展开系数不一致",
    "Laurent residue cross-check + mpmath contour quadrature": "洛朗留数交叉检验 + mpmath 复围道数值积分核验",
    "Laurent residue cross-check + residue theorem sum": "洛朗留数交叉检验 + 留数定理求和核验",
    "mpmath complex contour numerical integration mismatch": "mpmath 复围道数值积分不一致",
    "Z3 SMT nonlinear real arithmetic proof (unsat negation)": "Z3 SMT 非线性实算术反证法证明",
    "Z3 SMT counterexample model": "Z3 SMT 反例模型",
}


def _label_op(key: str) -> str:
    zh = OP_ZH.get(key) or KIND_ZH.get(key)
    return f"{zh}（{key}）" if zh else key


def _label_status(status: str) -> str:
    zh = STATUS_ZH.get(status)
    return f"{zh}（{status}）" if zh else status


def _label_method(method: str) -> str:
    if not method:
        return ""
    if method in METHOD_ZH:
        return METHOD_ZH[method]
    if method.startswith("polynomial exactness up to degree "):
        degree = method.removeprefix("polynomial exactness up to degree ")
        return f"最高 {degree} 次多项式精度检验"
    return method


def _format_props_zh(props: dict[str, bool]) -> str:
    if not props:
        return "-"
    parts = []
    for k, v in sorted(props.items()):
        name = PROP_ZH.get(k, k)
        parts.append(name if v else f"非{name}")
    return "、".join(parts)


GREEK_NAMES = {
    "alpha",
    "beta",
    "gamma",
    "delta",
    "epsilon",
    "zeta",
    "eta",
    "theta",
    "iota",
    "kappa",
    "lambda",
    "mu",
    "nu",
    "xi",
    "pi",
    "rho",
    "sigma",
    "tau",
    "upsilon",
    "phi",
    "chi",
    "psi",
    "omega",
    "Gamma",
    "Delta",
    "Theta",
    "Lambda",
    "Xi",
    "Pi",
    "Sigma",
    "Phi",
    "Psi",
    "Omega",
}

COORD_ZH = {
    "cylindrical": r"\text{柱}",
    "spherical": r"\text{球}",
}


def _sym_tex(name: str) -> str:
    text = str(name).strip()
    if "_" in text:
        base, sub = text.split("_", 1)
        base_tex = f"\\{base}" if base in GREEK_NAMES else base
        sub_tex = f"\\{sub}" if sub in GREEK_NAMES else sub
        return f"{base_tex}_{{{sub_tex}}}"
    return f"\\{text}" if text in GREEK_NAMES else text


def _compose_step_equation_latex(step: dict) -> list[str]:
    """Compose 'operator(input) = result' LaTeX equations when both input and output LaTeX exist."""
    op = step.get("operation", "")
    req = step.get("request", {})
    params = req.get("parameters", {})
    out = step.get("output", {})
    inp = out.get("input_latex")
    results = out.get("latex", [])
    if not results:
        return []
    if not inp:
        return results

    joined_res = r",\quad ".join(results)

    if op in {
        "simplify",
        "expand",
        "factor",
        "trigsimp",
        "powsimp",
        "radsimp",
        "cancel",
        "together",
        "apart",
        "collect",
        "nsimplify",
        "refine",
        "evalf",
    }:
        return [f"{inp} = {joined_res}"]

    if op == "substitute":
        subs = params.get("substitutions", {})
        simple = (
            subs
            and len(subs) <= 4
            and all(
                re.fullmatch(r"[\w.]+", str(k)) and re.fullmatch(r"[\w.]+", str(v)) for k, v in subs.items()
            )
        )
        if simple:
            sub_str = r",\,".join(f"{_sym_tex(k)}={_sym_tex(v)}" for k, v in subs.items())
            return [rf"\left.\left({inp}\right)\right|_{{{sub_str}}} = {joined_res}"]
        return [rf"{inp} \xrightarrow{{\text{{代入}}}} {joined_res}"]

    if op == "diff":
        if "variables" in params:
            specs = params["variables"]
            total_order = 0
            denom_parts = []
            for item in specs:
                if isinstance(item, list) and len(item) == 2:
                    v, n = _sym_tex(item[0]), int(item[1])
                    total_order += n
                    denom_parts.append(rf"\partial {v}^{{{n}}}" if n > 1 else rf"\partial {v}")
                else:
                    total_order += 1
                    denom_parts.append(rf"\partial {_sym_tex(item)}")
            sup = f"^{{{total_order}}}" if total_order > 1 else ""
            return [rf"\frac{{\partial{sup}}}{{{' '.join(denom_parts)}}}\!\left({inp}\right) = {joined_res}"]
        var = _sym_tex(params.get("variable", "x"))
        order = int(params.get("order", 1))
        if order == 1:
            return [rf"\frac{{\partial}}{{\partial {var}}}\!\left({inp}\right) = {joined_res}"]
        return [
            rf"\frac{{\partial^{{{order}}}}}{{\partial {var}^{{{order}}}}}\!\left({inp}\right) = {joined_res}"
        ]

    if op == "integrate":
        if "variables" in params:
            return [rf"\int \left({inp}\right) = {joined_res}"]
        var = _sym_tex(params.get("variable", "x"))
        if "lower" in params and "upper" in params:
            lo, hi = _sym_tex(params["lower"]), _sym_tex(params["upper"])
            return [rf"\int_{{{lo}}}^{{{hi}}} \left({inp}\right)\,d{var} = {joined_res}"]
        return [rf"\int \left({inp}\right)\,d{var} = {joined_res}"]

    if op == "limit":
        var = _sym_tex(params.get("variable", "x"))
        pt = _sym_tex(params.get("point", "0"))
        return [rf"\lim_{{{var} \to {pt}}} \left({inp}\right) = {joined_res}"]

    if op == "series":
        var = _sym_tex(params.get("variable", "x"))
        pt = _sym_tex(params.get("point", "0"))
        return [rf"\operatorname{{series}}_{{{var} \to {pt}}}\!\left({inp}\right) = {joined_res}"]

    if op == "summation":
        var = _sym_tex(params.get("variable", "n"))
        lo, hi = _sym_tex(params.get("lower", "0")), _sym_tex(params.get("upper", r"\infty"))
        return [rf"\sum_{{{var}={lo}}}^{{{hi}}} \left({inp}\right) = {joined_res}"]

    if op == "laplace_transform":
        v, tv = _sym_tex(params.get("variable", "t")), _sym_tex(params.get("transform_variable", "s"))
        return [rf"\mathcal{{L}}_{{{v} \to {tv}}}\!\left\{{{inp}\right\}} = {joined_res}"]
    if op == "inverse_laplace_transform":
        v, tv = _sym_tex(params.get("variable", "s")), _sym_tex(params.get("transform_variable", "t"))
        return [rf"\mathcal{{L}}^{{-1}}_{{{v} \to {tv}}}\!\left\{{{inp}\right\}} = {joined_res}"]
    if op == "fourier_transform":
        v, tv = _sym_tex(params.get("variable", "x")), _sym_tex(params.get("transform_variable", "k"))
        return [rf"\mathcal{{F}}_{{{v} \to {tv}}}\!\left\{{{inp}\right\}} = {joined_res}"]
    if op == "inverse_fourier_transform":
        v, tv = _sym_tex(params.get("variable", "k")), _sym_tex(params.get("transform_variable", "x"))
        return [rf"\mathcal{{F}}^{{-1}}_{{{v} \to {tv}}}\!\left\{{{inp}\right\}} = {joined_res}"]

    if op in {"gradient", "divergence", "curl", "laplacian"}:
        coord = COORD_ZH.get(params.get("coordinate_system", "cartesian"), "")
        sub = f"_{{{coord}}}" if coord else ""
        sym = {
            "gradient": rf"\nabla{sub}",
            "divergence": rf"\nabla{sub} \cdot",
            "curl": rf"\nabla{sub} \times",
            "laplacian": rf"\nabla^{{2}}{sub}",
        }[op]
        return [rf"{sym}\!\left({inp}\right) = {joined_res}"]

    if op == "determinant":
        return [rf"\det\!\left({inp}\right) = {joined_res}"]
    if op == "inverse":
        return [rf"\left({inp}\right)^{{-1}} = {joined_res}"]
    if op == "rank":
        return [rf"\operatorname{{rank}}\!\left({inp}\right) = {joined_res}"]
    if op == "matrix_exp":
        return [rf"\exp\!\left({inp}\right) = {joined_res}"]
    if op == "jacobian":
        return [rf"J\!\left({inp}\right) = {joined_res}"]
    if op == "hessian":
        return [rf"H\!\left({inp}\right) = {joined_res}"]
    if op == "matrix_diff":
        return [rf"\frac{{\partial}}{{\partial \mathbf{{X}}}}\!\left({inp}\right) = {joined_res}"]

    if op == "residue":
        var = _sym_tex(params.get("variable", "z"))
        pt = _sym_tex(params.get("point", "0"))
        return [rf"\operatorname{{Res}}_{{{var} = {pt}}}\!\left({inp}\right) = {joined_res}"]

    if op == "contour_integral":
        var = _sym_tex(params.get("variable", "z"))
        return [rf"\oint_{{C}} \left({inp}\right)\,d{var} = {joined_res}"]

    if op == "nintegrate":
        var = _sym_tex(params.get("variable", "x"))
        if params.get("contour") == "circle" or params.get("path") is not None:
            return [rf"\oint_{{C}} \left({inp}\right)\,d{var} \approx {joined_res}"]
        if "lower" in params and "upper" in params:
            lo, hi = _sym_tex(params["lower"]), _sym_tex(params["upper"])
            return [rf"\int_{{{lo}}}^{{{hi}}} \left({inp}\right)\,d{var} \approx {joined_res}"]
        return [rf"\int \left({inp}\right)\,d{var} \approx {joined_res}"]

    if op in {
        "solve",
        "solveset",
        "linsolve",
        "nonlinsolve",
        "nsolve",
        "dsolve",
        "pdsolve",
        "reduce_inequalities",
        "euler_equations",
        "lagrange_equations",
        "hamilton_equations",
        "singularities",
    }:
        return [rf"{inp} \Longrightarrow {joined_res}"]

    return results


def _escape_md_cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _escape_tex(text: str) -> str:
    replacements = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]
    result = str(text)
    for old, new in replacements:
        result = result.replace(old, new)
    return result


def _safe_identifier(name: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"{fallback}_{cleaned}"
    return cleaned


def _filter_steps(steps: list[dict], include_stale: bool, step_ids: list[str] | None) -> list[dict]:
    selected = steps
    if step_ids is not None:
        wanted = set(step_ids)
        missing = [sid for sid in step_ids if sid not in {s["id"] for s in steps}]
        if missing:
            raise ValueError(f"Unknown step_id(s) for export: {', '.join(missing)}")
        selected = [step for step in steps if step["id"] in wanted]
    if not include_stale:
        selected = [step for step in selected if not step.get("stale")]
    return selected


def _checks_by_step(checks: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for check in checks:
        sid = check.get("step_id")
        if sid:
            grouped.setdefault(sid, []).append(check)
    return grouped


def _effective_step_status(step: dict, step_checks: list[dict]) -> str:
    """Resolve branch-local status for calculation steps; uncomputed record_step entries remain unverified."""
    if step.get("kind") != "calculation":
        return "unverified"
    for check in reversed(step_checks):
        status = check.get("status")
        if status and status != "unresolved":
            return status
    if step_checks:
        return step_checks[-1].get("status", step.get("status", "computed"))
    return step.get("status", "computed")


def _format_step_ref(step_id: str, step_index: dict[str, int], *, markdown: bool = True) -> str:
    base_id, sep, part = step_id.partition(":")
    idx = step_index.get(base_id)
    if idx is not None:
        return f"第 {idx} 步" if not sep or part == "0" else f"第 {idx} 步（结果 {int(part) + 1}）"
    return f"`{step_id}`" if markdown else rf"\texttt{{{_escape_tex(step_id)}}}"


def _render_markdown(branch: dict, steps: list[dict], checks: list[dict]) -> str:
    ctx = branch["context"]
    by_step = _checks_by_step(checks)
    step_index = {step["id"]: idx for idx, step in enumerate(steps, start=1)}
    fork_note = f"，分叉自 `{branch['parent_branch']}`" if branch.get("parent_branch") else ""
    lines = [
        f"# {branch['problem']}",
        "",
        f"- **推导 ID**：`{branch['derivation_id']}`",
        f"- **分支**：`{branch['branch_id']}`（条件版本 `{branch['revision']}`{fork_note}）",
        f"- **导出时间**：`{datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        f"- **统计**：有效步骤 `{len(steps)}` 步｜核验记录 `{len(checks)}` 条",
        "",
    ]

    symbols = ctx.get("symbols", {})
    if symbols:
        lines.extend(
            [
                "## 符号与单位",
                "",
                "| 符号 | 类型 | 单位 | 性质 |",
                "| --- | --- | --- | --- |",
            ]
        )
        for name, spec in sorted(symbols.items()):
            kind_label = KIND_ZH.get(spec.get("kind", "symbol"), spec.get("kind", "symbol"))
            unit = spec.get("unit") or "-"
            props = _format_props_zh(spec.get("properties", {}))
            lines.append(
                f"| `{_escape_md_cell(name)}` | {kind_label} | `{_escape_md_cell(unit)}` | {_escape_md_cell(props)} |"
            )
        lines.append("")

    for heading, key in (
        ("结构化数学约束", "constraints"),
        ("物理假设", "assumptions"),
        ("边界条件", "boundary_conditions"),
    ):
        items = ctx.get(key, [])
        if items:
            lines.append(f"## {heading}")
            lines.append("")
            for item in items:
                lines.append(f"- `{item}`" if key == "constraints" else f"- {item}")
            lines.append("")

    lines.extend(["## 推导步骤", ""])
    if not steps:
        lines.extend(["_当前分支暂无有效步骤。_", ""])
    for idx, step in enumerate(steps, start=1):
        stale_tag = " `[已过期]`" if step.get("stale") else ""
        step_kind = step.get("operation") or step.get("kind", "step")
        lines.append(f"### 第 {idx} 步：{_label_op(step_kind)}（`{step['id']}`）{stale_tag}")
        lines.append("")
        if step.get("kind") == "calculation":
            req = step.get("request", {})
            out = step.get("output", {})
            combined_latex = _compose_step_equation_latex(step)
            if req.get("expression_id"):
                lines.append(f"- **引用来源**：{_format_step_ref(req['expression_id'], step_index)}")
            if req.get("expression"):
                lines.append(f"- **输入源码**：`{req['expression']}`")
            if req.get("parameters"):
                lines.append(
                    f"- **运算参数**：`{json.dumps(req['parameters'], ensure_ascii=False, sort_keys=True)}`"
                )
            expr_list = out.get("expressions", [])
            if combined_latex:
                lines.append("")
                for tex in combined_latex:
                    lines.append(f"$$\n{tex}\n$$")
                lines.append("")
            elif "value" in out:
                lines.append(f"- **计算结果**：`{json.dumps(out['value'], ensure_ascii=False)}`")
            if expr_list:
                expr_ids = out.get("expression_ids") or [f"{step['id']}:{i}" for i in range(len(expr_list))]
                lines.append(f"- **表达式引用 ID**：{', '.join(f'`{eid}`' for eid in expr_ids)}")
            domains = out.get("domain_requirements", [])
            if domains:
                lines.append(f"- **定义域要求**：{', '.join(f'`{d}`' for d in domains)}")
            if step.get("execution", {}).get("ok") is False:
                lines.append(f"- **执行错误**：`{step['execution'].get('message', '失败')}`")
        else:
            step_checks = by_step.get(step["id"], [])
            kind_zh = KIND_ZH.get(step.get("kind", "note"), step.get("kind", "note"))
            status_zh = _label_status(_effective_step_status(step, step_checks))
            lines.append(f"- **记录类型**：{kind_zh}（状态：`{status_zh}`）")
            lines.append(f"- **说明**：{step.get('description', '')}")
            if step.get("expression"):
                lines.append(f"- **关联表达式**：`{step['expression']}`")
            if step.get("depends_on"):
                refs = "、".join(_format_step_ref(d, step_index) for d in step["depends_on"])
                lines.append(f"- **依赖步骤**：{refs}")

        step_checks = by_step.get(step["id"], [])
        if step_checks:
            is_record = step.get("kind") != "calculation"
            check_label = "参考比对记录（未计算步骤）" if is_record else "核验结果"
            for check in step_checks:
                status = _label_status(check.get("status", "recorded"))
                method = _label_method(check.get("method", ""))
                detail = f"｜方法：{method}" if method else ""
                lines.append(f"- **{check_label}**（`{check['check_id']}`）：`{status}`{detail}")
                if check.get("reference_latex"):
                    lines.append(f"  - 参考公式：${check['reference_latex']}$")
                elif check.get("reference") is not None:
                    lines.append(f"  - 参考公式：`{check['reference']}`")
                if check.get("residual_latex"):
                    lines.append(f"  - 残差：${check['residual_latex']}$")
                elif "residual" in check:
                    lines.append(f"  - 残差：`{check['residual']}`")
                if "witness" in check:
                    lines.append(
                        f"  - 反例取值：`{json.dumps(check['witness'], ensure_ascii=False)}`"
                        f" → 两侧值 `{check.get('values')}`"
                    )
        lines.append("")

    comparisons = [c for c in checks if c.get("kind") == "branch_comparison"]
    if comparisons:
        lines.extend(["## 跨分支结果比对", ""])
        for comp in comparisons:
            status = _label_status(comp.get("status", ""))
            left_ref = _format_step_ref(comp.get("left_step", ""), step_index)
            right_ref = _format_step_ref(comp.get("right_step", ""), step_index)
            lines.append(
                f"- `{comp['check_id']}`：{left_ref} 对比 {right_ref} → "
                f"`{status}`" + (f"（残差：`{comp['residual']}`）" if "residual" in comp else "")
            )
        lines.append("")

    lines.append(
        "> _本报告由力学公式推导 MCP 插件原生导出。“计算完成”不等同于形式化证明，请结合各步骤核验状态与定义域要求审阅。_"
    )
    lines.append("")
    return "\n".join(lines)


def _render_latex(branch: dict, steps: list[dict], checks: list[dict], standalone: bool) -> str:
    ctx = branch["context"]
    by_step = _checks_by_step(checks)
    step_index = {step["id"]: idx for idx, step in enumerate(steps, start=1)}
    body: list[str] = []
    if standalone:
        body.extend(
            [
                r"\documentclass[11pt]{article}",
                r"\usepackage{ctex}",
                r"\usepackage{amsmath,amssymb,booktabs}",
                r"\usepackage[margin=1in]{geometry}",
                rf"\title{{{_escape_tex(branch['problem'])}}}",
                rf"\date{{推导 ID：\texttt{{{_escape_tex(branch['derivation_id'])}}}｜分支：\texttt{{{_escape_tex(branch['branch_id'])}}}}}",
                r"\begin{document}",
                r"\maketitle",
                "",
            ]
        )
    else:
        body.extend([rf"\section*{{{_escape_tex(branch['problem'])}}}", ""])

    symbols = ctx.get("symbols", {})
    if symbols:
        body.extend(
            [
                r"\subsection*{符号与单位}",
                r"\begin{tabular}{llll}",
                r"\toprule",
                r"符号 & 类型 & 单位 & 性质 \\",
                r"\midrule",
            ]
        )
        for name, spec in sorted(symbols.items()):
            kind_label = KIND_ZH.get(spec.get("kind", "symbol"), spec.get("kind", "symbol"))
            unit = spec.get("unit") or "-"
            props = _format_props_zh(spec.get("properties", {}))
            body.append(
                rf"\texttt{{{_escape_tex(name)}}} & {_escape_tex(kind_label)} & "
                rf"\texttt{{{_escape_tex(unit)}}} & {_escape_tex(props)} \\"
            )
        body.extend([r"\bottomrule", r"\end{tabular}", ""])

    for title, key in (
        ("结构化数学约束", "constraints"),
        ("物理假设", "assumptions"),
        ("边界条件", "boundary_conditions"),
    ):
        items = ctx.get(key, [])
        if items:
            body.extend([rf"\subsection*{{{title}}}", r"\begin{itemize}"])
            for item in items:
                body.append(rf"  \item {_escape_tex(item)}")
            body.extend([r"\end{itemize}", ""])

    body.append(r"\subsection*{推导步骤}")
    for idx, step in enumerate(steps, start=1):
        label = _label_op(step.get("operation") or step.get("kind", "step"))
        stale_note = " [已过期]" if step.get("stale") else ""
        body.append(
            rf"\paragraph{{第 {idx} 步：{_escape_tex(label)}（\texttt{{{_escape_tex(step['id'])}}}）{stale_note}}}"
        )
        if step.get("kind") == "calculation":
            out = step.get("output", {})
            combined_latex = _compose_step_equation_latex(step)
            if combined_latex:
                for tex in combined_latex:
                    body.extend([r"\[", tex, r"\]"])
            elif "value" in out:
                body.append(rf"结果：\texttt{{{_escape_tex(json.dumps(out['value'], ensure_ascii=False))}}}")
            domains = out.get("domain_requirements", [])
            if domains:
                joined = "，".join(rf"\texttt{{{_escape_tex(d)}}}" for d in domains)
                body.append(rf"定义域要求：{joined}。")
        else:
            body.append(_escape_tex(step.get("description", "")))
            if step.get("expression"):
                body.append(rf"\par 关联表达式：\texttt{{{_escape_tex(step['expression'])}}}")
            if step.get("depends_on"):
                refs = "、".join(_format_step_ref(d, step_index, markdown=False) for d in step["depends_on"])
                body.append(rf"\par 依赖步骤：{refs}")

        is_record = step.get("kind") != "calculation"
        tex_check_label = "参考比对记录（未计算步骤）" if is_record else "核验结果"
        for check in by_step.get(step["id"], []):
            status = _escape_tex(_label_status(check.get("status", "recorded")))
            method = _label_method(check.get("method", ""))
            method_part = rf"，方法：{_escape_tex(method)}" if method else ""
            residual_part = (
                rf"，残差 $= {check['residual_latex']}$"
                if check.get("residual_latex")
                else rf"，残差 $= \texttt{{{_escape_tex(check['residual'])}}}$"
                if "residual" in check
                else ""
            )
            body.append(
                rf"\par {tex_check_label}（\texttt{{{_escape_tex(check['check_id'])}}}）：{status}{method_part}{residual_part}。"
            )
        body.append("")

    comparisons = [c for c in checks if c.get("kind") == "branch_comparison"]
    if comparisons:
        body.extend([r"\subsection*{跨分支结果比对}", r"\begin{itemize}"])
        for comp in comparisons:
            status = _escape_tex(_label_status(comp.get("status", "")))
            left_ref = _format_step_ref(comp.get("left_step", ""), step_index, markdown=False)
            right_ref = _format_step_ref(comp.get("right_step", ""), step_index, markdown=False)
            body.append(
                rf"  \item \texttt{{{_escape_tex(comp['check_id'])}}}：{left_ref} 对比 {right_ref} $\rightarrow$ {status}"
            )
        body.extend([r"\end{itemize}", ""])

    if standalone:
        body.append(r"\end{document}")
    body.append("")
    return "\n".join(body)


def _render_json(branch: dict, steps: list[dict], checks: list[dict]) -> str:
    by_step = _checks_by_step(checks)
    enriched_steps = [
        {**step, "effective_status": _effective_step_status(step, by_step.get(step["id"], []))}
        for step in steps
    ]
    payload = {
        "api_version": API_VERSION,
        "exported_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "branch": branch,
        "steps": enriched_steps,
        "checks": checks,
        "summary": {
            "step_count": len(steps),
            "check_count": len(checks),
            "stale_steps": sum(1 for s in steps if s.get("stale")),
        },
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def _render_python(branch: dict, steps: list[dict], checks: list[dict]) -> str:
    ctx = branch["context"]
    by_step = _checks_by_step(checks)
    generated_funcs = sorted(
        {fn for step in steps for fn in step.get("output", {}).get("generated_functions", [])}
    )
    lines = [
        f'"""Auto-exported standalone symbolic derivation: {branch["problem"]}',
        "",
        f"Derivation ID: {branch['derivation_id']}",
        f"Branch: {branch['branch_id']} (revision {branch['revision']})",
        f"Exported At: {datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}",
        '"""',
        "",
        "import sympy as sp",
        "",
        f"SYMBOLS = {pprint.pformat(ctx.get('symbols', {}), sort_dicts=True)}",
        f"GENERATED_FUNCTIONS = {generated_funcs!r}",
        f"CONSTRAINTS = {ctx.get('constraints', [])!r}",
        f"ASSUMPTIONS = {ctx.get('assumptions', [])!r}",
        f"BOUNDARY_CONDITIONS = {ctx.get('boundary_conditions', [])!r}",
        "",
        "_LOCALS = {",
        "    name: (",
        "        sp.Function(name, **spec.get('properties', {}))",
        "        if spec.get('kind') == 'function'",
        "        else sp.Symbol(name, **spec.get('properties', {}))",
        "    )",
        "    for name, spec in SYMBOLS.items()",
        "}",
        "for _fn in GENERATED_FUNCTIONS:",
        "    _LOCALS.setdefault(_fn, sp.Function(_fn))",
        "",
    ]

    exported_entries: list[tuple[str, str, list[str]]] = []
    for idx, step in enumerate(steps, start=1):
        if step.get("kind") != "calculation":
            continue
        out = step.get("output", {})
        exprs = out.get("expressions", [])
        if not exprs:
            continue
        op = step.get("operation", "step")
        statuses = [c.get("status", "recorded") for c in by_step.get(step["id"], [])]
        status_note = ", ".join(statuses) if statuses else "computed_unverified"
        domains = out.get("domain_requirements", [])
        for expr_idx, expr_text in enumerate(exprs):
            suffix = "" if len(exprs) == 1 else f"_{expr_idx}"
            fn_name = _safe_identifier(f"step_{idx}_{op}{suffix}", "step")
            lines.extend(
                [
                    f"def {fn_name}():",
                    f'    """Step {step["id"]}:{expr_idx} ({op}) | status: {status_note}."""',
                    f"    # Domain requirements: {domains}",
                    f"    return sp.sympify({expr_text!r}, locals=_LOCALS)",
                    "",
                ]
            )
            exported_entries.append((f"{step['id']}:{expr_idx}", fn_name, domains))

    lines.append("STEPS = {")
    for key, fn_name, _ in exported_entries:
        lines.append(f"    {key!r}: {fn_name},")
    lines.extend(
        [
            "}",
            "",
            "",
            "def evaluate(step_key, substitutions=None, modules='math'):",
            '    """Numerically evaluate an exported step via sympy.lambdify."""',
            "    expr = STEPS[step_key]()",
            "    if isinstance(expr, sp.Equality):",
            "        expr = expr.rhs",
            "    subs = substitutions or {}",
            "    ordered = sorted(expr.free_symbols, key=str)",
            "    missing = [str(s) for s in ordered if str(s) not in subs]",
            "    if missing:",
            '        raise ValueError(f"Missing numeric values for symbols: {missing}")',
            "    fn = sp.lambdify(ordered, expr, modules=modules)",
            "    return fn(*[subs[str(s)] for s in ordered])",
            "",
        ]
    )
    return "\n".join(lines)


def render_export(
    branch: dict,
    steps: list[dict],
    checks: list[dict],
    fmt: str = "markdown",
    *,
    include_stale: bool = False,
    step_ids: list[str] | None = None,
    standalone: bool = True,
) -> tuple[str, list[dict]]:
    selected_steps = _filter_steps(steps, include_stale=include_stale, step_ids=step_ids)
    if fmt == "markdown":
        content = _render_markdown(branch, selected_steps, checks)
    elif fmt == "latex":
        content = _render_latex(branch, selected_steps, checks, standalone=standalone)
    elif fmt == "json":
        content = _render_json(branch, selected_steps, checks)
    elif fmt == "python":
        content = _render_python(branch, selected_steps, checks)
    else:
        raise ValueError(f"Unsupported export format: {fmt}")
    return content, selected_steps


def resolve_output_path(output_path: str, base_dir: Path) -> Path:
    path = Path(output_path)
    if not path.is_absolute():
        path = base_dir / "exports" / path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
