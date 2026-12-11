"""Standard local stdio MCP server; no model client or API key is required."""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from math_agent.executor import Executor
from math_agent.models import (
    CompareRequest,
    ContextRequest,
    ExportRequest,
    MathRequest,
    ReadRequest,
    RecordRequest,
    VerifyRequest,
)
from math_agent.service import Service
from math_agent.storage import encoded

INSTRUCTIONS = """Mechanics and symbolic math derivation tools backed by SymPy, mpmath, Z3 and Pint.
Create a derivation context before calculating. Declare function symbols (kind=function), scalar/function
assumptions, units, structured mathematical constraints (e.g. "a > b"), and physical text conditions.
Use Eq(a,b), explicit multiplication, matrix/tensor helpers (dot, cross, sym_part, dev_part, invariants,
double_contraction, tensor_contract, .T), complex analysis (singularities, residue, contour_integral),
high-precision numerics (nsolve, nintegrate), analytical mechanics (lagrange_equations, hamilton_equations),
Z3 SMT checking (smt_check, ask), and coordinate_system (cartesian/cylindrical/spherical) for vector calculus.
Parallel child agents must fork separate branch_id values; no implicit current session exists.
Computed is not verified. Preserve all solution branches and domain requirements. Record modeling choices
as unverified steps. Verify pivotal formulas, keep unresolved results visible, and compare matching branches.
This server does not run an LLM or PDE/DNS simulation; the host controls delegation and explanation.
"""


def documentation_directory():
    for candidate in (
        Path(__file__).resolve().parent / "docs",
        Path(__file__).resolve().parents[2] / "docs",
    ):
        if candidate.is_dir():
            return candidate
    return None


def documentation_files():
    directory = documentation_directory()
    return sorted(directory.glob("*.md")) if directory else []


def documentation_reader(path):
    def read_document():
        return Path(path).read_text(encoding="utf-8")

    return read_document


def create_server(path=None, executor=None):
    database = (
        path
        or Path(os.environ.get("MATH_MCP_DATA_DIR", str(Path.cwd() / ".mechanics-mcp")))
        / "derivations.sqlite3"
    )
    executor = executor or Executor(
        max_workers=int(os.environ.get("MATH_MCP_WORKERS", "2")),
        timeout=float(os.environ.get("MATH_MCP_TIMEOUT", "30")),
    )
    service = Service(database, executor)

    @asynccontextmanager
    async def lifespan(_server):
        try:
            yield
        finally:
            await executor.close()

    server = MCPServer("mechanics", version="0.3.0", instructions=INSTRUCTIONS, lifespan=lifespan)

    for document in documentation_files():
        heading = document.read_text(encoding="utf-8").splitlines()[0].lstrip("# ").strip()
        server.resource(
            f"math-docs://{document.stem}",
            name=document.stem,
            title=heading,
            description=f"Server documentation: {document.name}",
            mime_type="text/markdown",
        )(documentation_reader(document))

    def checked(result):
        if result.get("ok") is False:
            raise ToolError(encoded(result))
        return result

    @server.tool()
    async def derivation_context(request: ContextRequest) -> dict:
        """Step 1: Create/get/update a problem context (symbols, functions with kind='function', units, constraints) or fork a branch."""
        return checked(service.context(request))

    @server.tool()
    async def symbolic_math(request: MathRequest) -> dict:
        """Step 2 (REQUIRED for all calculations): Execute a SymPy/mpmath/Z3/Pint math operation. Use this for EVERY algebraic, calculus, solving, residue/contour, dimensional, or SMT step—NEVER substitute record_step."""
        return checked(await service.math(request))

    @server.tool()
    async def record_step(request: RecordRequest) -> dict:
        """ONLY for non-computational physical modeling assumptions, approximations, or qualitative notes that SymPy cannot compute. NEVER use record_step to log algebraic/calculus derivations—all recorded steps stay permanently UNVERIFIED."""
        return checked(service.record(request))

    @server.tool()
    async def verify_step(request: VerifyRequest) -> dict:
        """Step 3 (REQUIRED before export): Verify a symbolic_math step via residual/reverse/Laurent/mpmath/Z3/dimensional checks or against an explicit reference expression."""
        return checked(await service.verify(request))

    @server.tool()
    async def read_derivation(request: ReadRequest) -> dict:
        """Read branch context, scoped steps, stale markers and recorded checks."""
        return checked(service.read(request))

    @server.tool()
    async def compare_derivations(request: CompareRequest) -> dict:
        """Compare two branch results after checking staleness and branch conditions."""
        return checked(await service.compare(request))

    @server.tool()
    async def export_derivation(request: ExportRequest) -> dict:
        """Step 4: Export a branch derivation report/code natively as markdown (default), latex, json, or python after computing with symbolic_math and verifying key steps with verify_step."""
        return checked(service.export(request))

    return server


def main():
    logging.basicConfig(level=logging.WARNING)
    create_server().run(transport="stdio")


if __name__ == "__main__":
    main()
