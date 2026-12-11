"""Public, versioned MCP request contracts."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from math_agent.parsing import ALLOWED_PROPERTIES, MAX_EXPRESSION_LENGTH

API_VERSION = "1"


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SymbolSpec(Request):
    unit: str | None = None
    properties: dict[str, bool] = Field(default_factory=dict)
    kind: Literal["symbol", "function"] = "symbol"

    @field_validator("properties")
    @classmethod
    def known_properties(cls, value):
        if not set(value) <= ALLOWED_PROPERTIES:
            raise ValueError(f"Unsupported symbol property; allowed: {sorted(ALLOWED_PROPERTIES)}")
        return value


class ContextRequest(Request):
    action: Literal["create", "get", "update", "fork"]
    derivation_id: str | None = None
    branch_id: str = Field(default="main", pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
    parent_branch_id: str = "main"
    expected_revision: int | None = Field(default=None, ge=0)
    problem: str | None = Field(default=None, max_length=32000)
    symbols: dict[str, SymbolSpec] | None = None
    constraints: list[str] | None = None
    assumptions: list[str] | None = None
    boundary_conditions: list[str] | None = None


class BranchRequest(Request):
    derivation_id: str
    branch_id: str = "main"


class MathRequest(BranchRequest):
    operation: Literal[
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
        "substitute",
        "evalf",
        "diff",
        "integrate",
        "series",
        "limit",
        "summation",
        "laplace_transform",
        "inverse_laplace_transform",
        "fourier_transform",
        "inverse_fourier_transform",
        "singularities",
        "residue",
        "contour_integral",
        "solve",
        "solveset",
        "linsolve",
        "nonlinsolve",
        "nsolve",
        "nintegrate",
        "reduce_inequalities",
        "dsolve",
        "pdsolve",
        "determinant",
        "inverse",
        "rank",
        "nullspace",
        "rref",
        "charpoly",
        "eigenvalues",
        "eigenvects",
        "matrix_exp",
        "jacobian",
        "hessian",
        "matrix_diff",
        "gradient",
        "divergence",
        "curl",
        "laplacian",
        "tensor_contract",
        "finite_diff_weights",
        "euler_equations",
        "lagrange_equations",
        "hamilton_equations",
        "dimensions",
        "pi_groups",
        "convert_units",
        "ask",
        "smt_check",
    ]
    expression: str | None = Field(
        default=None,
        max_length=MAX_EXPRESSION_LENGTH,
        description=(
            "Explicit Python/SymPy syntax (use * for multiplication, ** for power, Eq(lhs, rhs) for equations, "
            "diff(y(t), t) for derivatives; declare functions in derivation_context first)."
        ),
    )
    expression_id: str | None = Field(
        default=None,
        description="Reuse a previous symbolic_math output (e.g. 's_xxx:0') instead of retyping expression.",
    )
    expression_part: Literal["whole", "lhs", "rhs"] = "whole"
    parameters: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Operation-specific parameters. Common examples: "
            "diff={variable, order}; integrate={variable, lower, upper}; substitute={substitutions:{old:new}}; "
            "solve/linsolve/nonlinsolve/reduce_inequalities={variables:[...]} or {variable:'x'}; "
            "dsolve={ics:{'y(0)':'1'}}; series={variable, point, order}; limit={variable, point, direction}; "
            "singularities={variable, region}; residue={variable, point}; "
            "contour_integral={variable, contour}; nsolve={variable, initial} or {variable, all_poly_roots:true}; "
            "nintegrate={variable, lower, upper} or {variable, contour:'circle', center, radius}; "
            "smt_check={mode:'prove'|'sat'}; ask={predicate}; "
            "lagrange_equations={coordinates:[...], forces:[...], variable:'t'}; "
            "hamilton_equations={coordinates:[...], momenta:[...], variable:'t'}; "
            "tensor_contract={einsum:'ij,jk->ik'}."
        ),
    )


class RecordRequest(BranchRequest):
    kind: Literal["modeling", "approximation", "inference", "note"] = Field(
        description=(
            "ONLY for non-computational physical assumptions, modeling choices, or qualitative notes. "
            "NEVER use 'inference' to log algebraic manipulation, calculus, solving, or derivations — "
            "call symbolic_math + verify_step instead. Recorded steps are permanently UNVERIFIED."
        )
    )
    description: str = Field(min_length=1, max_length=16000)
    expression: str | None = Field(default=None, max_length=MAX_EXPRESSION_LENGTH)
    depends_on: list[str] = Field(default_factory=list, max_length=200)


class VerifyRequest(BranchRequest):
    step_id: str = Field(description="Step ID returned by symbolic_math to verify.")
    reference: str | None = Field(
        default=None,
        max_length=MAX_EXPRESSION_LENGTH,
        description="Optional explicit target expression/Eq to check residual == 0 against.",
    )


class ReadRequest(BranchRequest):
    step_id: str | None = None
    limit: int = Field(default=50, ge=1, le=500)


class CompareRequest(Request):
    derivation_id: str
    left_branch: str
    right_branch: str
    left_step_id: str
    right_step_id: str
    ignore_text_assumptions: bool = False
    check_solution_set: bool = False


class ExportRequest(BranchRequest):
    format: Literal["markdown", "latex", "json", "python"] = "markdown"
    output_path: str | None = Field(default=None, max_length=1024)
    include_stale: bool = False
    step_ids: list[str] | None = Field(default=None, max_length=500)
    standalone: bool = True
    include_content: bool = True
