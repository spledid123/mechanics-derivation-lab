"""Persistent JSON-lines math worker; stdout is machine-readable only."""

import json
import sys

MAX_OUTPUT_CHARS = 2_000_000


def handle(payload):
    from math_agent.engine import calculate, compare, verify

    action = payload.get("action")
    if action == "calculate":
        return calculate(payload["request"], payload["context"])
    if action == "verify":
        return verify(payload["step"], payload.get("reference"))
    if action == "compare":
        return compare(
            payload["left"],
            payload["right"],
            payload["context"],
            check_solution_set=bool(payload.get("check_solution_set", False)),
        )
    raise ValueError("Unknown worker action")


def main():
    # Pre-import math engine once per persistent worker process.
    import math_agent.engine  # noqa: F401

    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    for raw_line in stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
            result = handle(payload)
            response = {"ok": True, "data": result}
        except Exception as error:  # noqa: BLE001 -- worker boundary serializes SymPy/Pint failures
            response = {
                "ok": False,
                "code": "calculation_error",
                "message": f"{type(error).__name__}: {error}"[:4000],
            }
        encoded = json.dumps(response, ensure_ascii=True)
        if len(encoded) > MAX_OUTPUT_CHARS:
            encoded = json.dumps(
                {"ok": False, "code": "output_limit", "message": "Result exceeds output budget"}
            )
        stdout.write((encoded + "\n").encode("ascii"))
        stdout.flush()


if __name__ == "__main__":
    main()
