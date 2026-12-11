"""Use an installed Codex CLI as the host, with ephemeral MCP configuration.

This makes real model calls through the user's existing Codex authentication.
It never edits the user's Codex configuration. Golden answers are not supplied.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="M03,M07,M10,M14,M16,M18,M21,M23")
    parser.add_argument("--output", default="runs/codex-v1")
    parser.add_argument(
        "--prepare-only", action="store_true", help="Write public prompts/schema without invoking Codex"
    )
    args = parser.parse_args()
    selected = set(args.cases.split(","))
    cases = json.loads((ROOT / "benchmarks/cases.json").read_text(encoding="utf-8"))["cases"]
    public_cases = [
        {key: case[key] for key in ["id", "title", "question", "given_conditions"]}
        for case in cases
        if case["id"] in selected
    ]
    if len(public_cases) != len(selected):
        raise ValueError("Unknown or duplicate case IDs")
    directory = (ROOT / args.output).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    schema = {
        "type": "object",
        "properties": {
            "cases": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "case_id": {"type": "string"},
                        "formula": {"type": "string"},
                        "conditions": {"type": "array", "items": {"type": "string"}},
                        "step_ids": {"type": "array", "items": {"type": "string"}},
                        "status": {"type": "string", "enum": ["completed", "unresolved"]},
                    },
                    "required": ["case_id", "formula", "conditions", "step_ids", "status"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["cases"],
        "additionalProperties": False,
    }
    schema_path = directory / "output-schema.json"
    schema_path.write_text(json.dumps(schema), encoding="utf-8")
    prompt = """Evaluate the installed mechanics MCP plugin on these public mechanics derivation tasks.
Use ONLY mechanics MCP tools for mathematical computation and records. Do not read project files, source,
reference answers, or run shell/Python. Create separate derivation contexts for cases. Declare mathematical
function names with kind=function. All tool inputs use a request object. Preserve conditions and all roots.
Use verify_step on pivotal results; unresolved checks must stay visible. Do not equate computed with verified.
For M03, if subagents are available, delegate momentum integration and dissipation variation to two independent
children using distinct branch IDs under the SAME derivation, then compare returned flux steps. If delegation
is unavailable, perform the two paths yourself and state this in conditions. Do not ask for external input.
For every other case, exercise at least one relevant MCP operation; identify insufficient conditions honestly.
Return the requested JSON with final formulas, applicability conditions, actual archived step IDs and status.
Cases (no golden answers):\n""" + json.dumps(public_cases, ensure_ascii=False)
    (directory / "prompt.txt").write_text(prompt, encoding="utf-8")
    if args.prepare_only:
        print(
            json.dumps(
                {
                    "status": "prepared_not_evaluated",
                    "cases": [case["id"] for case in public_cases],
                    "output_directory": str(directory),
                }
            )
        )
        return 0
    codex = shutil.which("codex.cmd" if os.name == "nt" else "codex")
    if not codex:
        raise RuntimeError("Codex CLI is not installed")
    command = [
        codex,
        "exec",
        "--ignore-user-config",
        "--ephemeral",
        "--skip-git-repo-check",
        "--sandbox",
        "read-only",
        "--json",
        "--color",
        "never",
        "-C",
        str(ROOT),
        "--output-schema",
        str(schema_path),
        "-o",
        str(directory / "answer.json"),
    ]
    overrides = {
        "mcp_servers.mechanics.command": json.dumps(sys.executable.replace("\\", "/")),
        "mcp_servers.mechanics.args": '["-m","math_agent.server"]',
        "mcp_servers.mechanics.startup_timeout_sec": "60",
        "mcp_servers.mechanics.tool_timeout_sec": "45",
        "mcp_servers.mechanics.env": "{PYTHONPATH="
        + json.dumps(str(ROOT / "src").replace("\\", "/"))
        + ",MATH_MCP_DATA_DIR="
        + json.dumps(str(directory / "state").replace("\\", "/"))
        + "}",
    }
    for key, value in overrides.items():
        command.extend(["-c", key + "=" + value])
    command.append("-")
    with (
        (directory / "events.jsonl").open("w", encoding="utf-8") as stdout,
        (directory / "stderr.log").open("w", encoding="utf-8") as stderr,
    ):
        result = subprocess.run(
            command, input=prompt.encode("utf-8"), stdout=stdout, stderr=stderr, cwd=ROOT, check=False
        )
    print(json.dumps({"exit_code": result.returncode, "output_directory": str(directory)}, ensure_ascii=True))
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
