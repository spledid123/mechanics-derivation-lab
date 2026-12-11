"""SQLite persistence with explicit derivation/branch scope and immutable steps."""

import hashlib
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def signature(context):
    return hashlib.sha256(encoded(context).encode()).hexdigest()


def math_signature(context):
    """Hash only mathematically operative context fields (symbols and constraints)."""
    core = {
        "symbols": context.get("symbols", {}),
        "constraints": context.get("constraints", []),
    }
    return hashlib.sha256(encoded(core).encode()).hexdigest()


def _normalize_context(context):
    return {
        "symbols": context.get("symbols", {}),
        "constraints": context.get("constraints", []),
        "assumptions": context.get("assumptions", []),
        "boundary_conditions": context.get("boundary_conditions", []),
    }


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS branches (
                    derivation_id TEXT, branch_id TEXT, problem TEXT NOT NULL,
                    context TEXT NOT NULL, revision INTEGER NOT NULL,
                    inherited TEXT NOT NULL, parent_branch TEXT,
                    PRIMARY KEY(derivation_id,branch_id));
                CREATE TABLE IF NOT EXISTS steps (
                    id TEXT PRIMARY KEY, derivation_id TEXT NOT NULL, branch_id TEXT NOT NULL,
                    context_signature TEXT NOT NULL, payload TEXT NOT NULL,
                    created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')));
                CREATE TABLE IF NOT EXISTS checks (
                    id TEXT PRIMARY KEY, derivation_id TEXT NOT NULL, branch_id TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')));
            """)

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def _decode_branch(row):
        result = dict(row)
        result["context"] = _normalize_context(json.loads(result["context"]))
        result["inherited"] = json.loads(result["inherited"])
        return result

    @staticmethod
    def _decode_step(row, branch_sig):
        payload = json.loads(row["payload"])
        payload.update(
            branch_id=row["branch_id"],
            created_at=row["created_at"],
            stale=row["context_signature"] != branch_sig,
        )
        return payload

    def branch(self, derivation_id, branch_id):
        with self.connection() as db:
            row = db.execute(
                "SELECT * FROM branches WHERE derivation_id=? AND branch_id=?", (derivation_id, branch_id)
            ).fetchone()
        if row is None:
            raise ValueError("Unknown derivation or branch")
        return self._decode_branch(row)

    def create(self, problem, context):
        derivation_id = "d_" + uuid.uuid4().hex
        normalized = _normalize_context(context)
        with self.connection() as db:
            db.execute(
                "INSERT INTO branches VALUES(?,?,?,?,?,?,?)",
                (derivation_id, "main", problem, encoded(normalized), 0, "[]", None),
            )
            row = db.execute(
                "SELECT * FROM branches WHERE derivation_id=? AND branch_id='main'", (derivation_id,)
            ).fetchone()
        return self._decode_branch(row)

    def update(self, branch, context, revision):
        if revision is None:
            raise ValueError("update requires expected_revision from derivation_context get")
        normalized = _normalize_context(context)
        with self.connection() as db:
            cursor = db.execute(
                """UPDATE branches SET context=?,revision=revision+1
                WHERE derivation_id=? AND branch_id=? AND revision=?""",
                (encoded(normalized), branch["derivation_id"], branch["branch_id"], revision),
            )
            if cursor.rowcount != 1:
                raise ValueError("Context revision conflict; read the branch and retry intentionally")
            row = db.execute(
                "SELECT * FROM branches WHERE derivation_id=? AND branch_id=?",
                (branch["derivation_id"], branch["branch_id"]),
            ).fetchone()
        return self._decode_branch(row)

    def fork(self, parent, branch_id):
        inherited = [step["id"] for step in self.steps(parent)]
        with self.connection() as db:
            try:
                db.execute(
                    "INSERT INTO branches VALUES(?,?,?,?,?,?,?)",
                    (
                        parent["derivation_id"],
                        branch_id,
                        parent["problem"],
                        encoded(parent["context"]),
                        0,
                        encoded(inherited),
                        parent["branch_id"],
                    ),
                )
            except sqlite3.IntegrityError as error:
                raise ValueError("Branch already exists") from error
            row = db.execute(
                "SELECT * FROM branches WHERE derivation_id=? AND branch_id=?",
                (parent["derivation_id"], branch_id),
            ).fetchone()
        return self._decode_branch(row)

    def append(self, branch, payload):
        step_id = "s_" + uuid.uuid4().hex
        step_payload = {
            **payload,
            "id": step_id,
            "context": branch["context"],
            "context_revision": branch["revision"],
        }
        output = step_payload.get("output")
        if isinstance(output, dict) and "expressions" in output:
            step_payload["output"] = {
                **output,
                "expression_ids": [f"{step_id}:{index}" for index, _ in enumerate(output["expressions"])],
            }
        step_sig = signature(branch["context"])
        created_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        with self.connection() as db:
            db.execute(
                "INSERT INTO steps(id,derivation_id,branch_id,context_signature,payload,created_at) VALUES(?,?,?,?,?,?)",
                (
                    step_id,
                    branch["derivation_id"],
                    branch["branch_id"],
                    step_sig,
                    encoded(step_payload),
                    created_at,
                ),
            )
            current_row = db.execute(
                "SELECT context FROM branches WHERE derivation_id=? AND branch_id=?",
                (branch["derivation_id"], branch["branch_id"]),
            ).fetchone()
        current_sig = signature(_normalize_context(json.loads(current_row["context"])))
        step_payload.update(
            branch_id=branch["branch_id"],
            created_at=created_at,
            stale=step_sig != current_sig,
        )
        return step_payload

    def step(self, branch, step_id):
        with self.connection() as db:
            row = db.execute(
                "SELECT * FROM steps WHERE id=? AND derivation_id=?", (step_id, branch["derivation_id"])
            ).fetchone()
        if row is None or (row["branch_id"] != branch["branch_id"] and step_id not in branch["inherited"]):
            raise ValueError("Step is not visible in this branch")
        return self._decode_step(row, signature(branch["context"]))

    def steps(self, branch):
        branch_sig = signature(branch["context"])
        inherited_ids = branch["inherited"]
        with self.connection() as db:
            rows_by_id = {}
            if inherited_ids:
                placeholders = ",".join("?" for _ in inherited_ids)
                for row in db.execute(
                    f"SELECT * FROM steps WHERE derivation_id=? AND id IN ({placeholders})",
                    [branch["derivation_id"], *inherited_ids],
                ):
                    rows_by_id[row["id"]] = row
            own_rows = db.execute(
                "SELECT * FROM steps WHERE derivation_id=? AND branch_id=? ORDER BY rowid",
                (branch["derivation_id"], branch["branch_id"]),
            ).fetchall()
        result = [
            self._decode_step(rows_by_id[key], branch_sig) for key in inherited_ids if key in rows_by_id
        ]
        result.extend(self._decode_step(row, branch_sig) for row in own_rows)
        return result

    def record_check(self, branch, result):
        check_id = "v_" + uuid.uuid4().hex
        with self.connection() as db:
            db.execute(
                "INSERT INTO checks(id,derivation_id,branch_id,payload) VALUES(?,?,?,?)",
                (check_id, branch["derivation_id"], branch["branch_id"], encoded(result)),
            )
        return {"check_id": check_id, **result}

    def set_step_status(self, branch, step_id, status):
        with self.connection() as db:
            row = db.execute(
                "SELECT payload FROM steps WHERE id=? AND derivation_id=? AND branch_id=?",
                (step_id, branch["derivation_id"], branch["branch_id"]),
            ).fetchone()
            if row is None:
                return
            payload = json.loads(row["payload"])
            payload["status"] = status
            db.execute("UPDATE steps SET payload=? WHERE id=?", (encoded(payload), step_id))

    def checks(self, branch):
        with self.connection() as db:
            return [
                dict(json.loads(row["payload"]), check_id=row["id"])
                for row in db.execute(
                    "SELECT id,payload FROM checks WHERE derivation_id=? AND branch_id=? ORDER BY rowid",
                    (branch["derivation_id"], branch["branch_id"]),
                )
            ]
