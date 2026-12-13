"""Shared, read-only PMCA request router."""

import hashlib
import json
import os
import re
import subprocess as sp
import sys
from pathlib import Path

from . import compute, policy

ROOT = Path(__file__).resolve().parent
MODEL = "lmstudio-community/Qwen4-35B-A3B-MLX-4bit"


def infer(tasks):
    port = int(os.environ.get("PMCA_PORT", "19259"))
    if not 1 <= port <= 65535:
        raise ValueError("PMCA_PORT")
    engine = ROOT / "engine"
    # Go caches compilation. Build a private binary once per source revision.
    src = (engine / "main.go").read_bytes() + (engine / "go.mod").read_bytes()
    cache = (
        Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        / "pmca-v2"
        / os.uname().machine
        / os.uname().sysname
    )
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    binary = cache / hashlib.sha256(src).hexdigest()
    if not binary.exists():
        import tempfile

        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            dest = Path(tmp) / "engine"
            sp.run(
                ["go", "build", "-trimpath", "-o", dest, "."],
                cwd=engine,
                check=True,
                timeout=120,
                capture_output=True,
                env={**os.environ, "GOWORK": "off"},
            )
            dest.replace(binary)
    try:
        data = sp.run(
            [binary, "v2", str(port)],
            input=json.dumps(tasks).encode(),
            capture_output=True,
            timeout=270,
            check=True,
            env={**os.environ, "PMCA_CHECK_PYTHON": sys.executable, "PMCA_CHECK_SCRIPT": str(ROOT / "verify.py")},
        ).stdout
    except (sp.TimeoutExpired, sp.CalledProcessError) as exc:
        data = (exc.stdout or b"").rpartition(b"\n")[0]
    return {r["ID"]: r for line in data.split(b"\n") if line for r in [json.loads(line)]}


def route(t):
    op = t.get("kind", "auto")
    q = t.get("q", "")
    if not isinstance(q, str) or len(q) > 65536:
        raise ValueError("invalid input")
    if op in ("auto", "ask"):
        expr = re.sub(r"^(?:calculate|compute|evaluate|what is)\s+", "", q.strip(), flags=re.I).rstrip("?").strip()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}|\d+(?:\.\d+){2,}(?:/\d+)?", q.strip()):
            op = "ask"
        elif re.fullmatch(r"[0-9.()+*/%×÷− \t-]+", expr) and re.search(r"\d", expr):
            op, q = "calc", expr
        elif re.fullmatch(
            r"(?:how many )?(?:cpu )?(?:threads|cores)(?: are available)?\??",
            expr,
            re.I,
        ):
            op, q = "threads", ""
        elif re.match(r"^(?:calculate|compute|evaluate)\s+[-+.(0-9]", q.strip(), re.I):
            raise ValueError("use a supported expression or a client tool")
        elif re.match(r"^\s*(?:write|implement|generate|create)\b", q, re.I) and (
            t.get("language") or policy.infer_language(q)
        ):
            op = "code"
        else:
            op = "ask"
    if "language" in t:
        lang = t["language"]
        if (
            op not in ("code", "validate")
            or not isinstance(lang, str)
            or not lang.strip()
            or len(lang) > 128
            or not lang.isprintable()
        ):
            raise ValueError("invalid programming language")
    extra = {
        "validate": {"language", "check", "tests"},
        "code": {"language", "check", "tests"},
        "calc": {"division"},
        "threads": {"pid"},
        "workers": {"jobs", "slots"},
    }
    if set(t) - {"kind", "id", "q"} - extra.get(op, set()):
        raise ValueError("unexpected arguments")
    if op in ("workers", "threads"):
        if q:
            raise ValueError("use structured parameters")
        if op == "threads":
            return op, compute.measure("local", t.get("pid"))
        return op, compute.workers("local", t["jobs"], t.get("slots"))
    if "q" not in t or (not q.strip() and op not in ("count", "sha256")):
        raise ValueError("empty request")
    if op == "validate":
        return op, policy.validate(t)
    if op == "calc":
        return op, compute.calculate(q, t.get("division", "floor"))
    if op == "sha256":
        return op, hashlib.sha256(q.encode()).hexdigest()
    if op == "count":
        return op, dict(
            characters=len(q),
            words=len(q.split()),
            lines=len(q.splitlines()),
            bytes=len(q.encode()),
        )
    if op == "code" and ("check" in t or "tests" in t):
        policy.plan(t)
    if op in ("ask", "text", "code"):
        return op, q
    raise ValueError("unsupported operation")


def read(stream):
    data = stream.read(524289)
    if len(data) > 524288:
        raise ValueError("request too large")
    payload = json.loads(data)
    tasks = payload if isinstance(payload, list) else [payload]
    if not 1 <= len(tasks) <= 32:
        raise ValueError("batch size")
    rows = []
    pending = []
    ids = set()
    for i, t in enumerate(tasks):
        if not isinstance(t, dict):
            raise ValueError("expected object")
        key = t.get("id", str(i))
        if not isinstance(key, str) or not key or key in ids or len(key) > 128:
            raise ValueError("invalid id")
        ids.add(key)
        row = dict(
            id=key,
            status="unverified",
            input_sha256=hashlib.sha256(json.dumps(t, sort_keys=True).encode()).hexdigest(),
        )
        rows.append(row)
        try:
            op, val = route(t)
            if op in ("ask", "text", "code"):
                task = dict(id=key, kind="general" if op == "ask" else op, q=val)
                if "language" in t:
                    task["language"] = t["language"].strip()
                if op == "code":
                    task.update(policy.plan(t))
                    if "check" not in task:
                        row["verification"] = {"mode": "skipped"}
                pending.append(task)
                row["kind"] = op
            else:
                row.update(kind=op, status="computed", value=val)
        except (
            ArithmeticError,
            ValueError,
            TypeError,
            SyntaxError,
            KeyError,
            OSError,
            RecursionError,
            sp.SubprocessError,
            IndexError,
            AttributeError,
        ) as exc:
            row["error"] = "invalid or unavailable tool input: " + type(exc).__name__
    if pending:
        try:
            results = infer(pending)
        except (OSError, sp.SubprocessError, ValueError, KeyError):
            results = {}
        for row in rows:
            if row.get("kind") not in ("ask", "text", "code"):
                continue
            r = results.get(row["id"])
            if r and r.get("Verification"):
                row["verification"] = r["Verification"]
            if not r or r.get("Error") or not r.get("Value"):
                row["error"] = (r or {}).get("Error") or "Qwen4 unavailable"
                continue
            row.update(
                status="candidate",
                value=r["Value"],
                model=MODEL,
                judged=bool(r["Judge"]),
                complete=sum(not c["Error"] for c in r["Calls"]),
            )
    return dict(version=2, records=rows, input_sha256=hashlib.sha256(data).hexdigest())
