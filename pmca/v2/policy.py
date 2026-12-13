"""Choose the strongest applicable local check before passing a task to the model."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

from . import verify


# Deployments can enable execution at launch. A request cannot grant permission.
def sandbox_enabled():
    return sys.platform == "linux" and os.environ.get("PMCA_ALLOW_TESTS") == "1"


def infer_language(q):
    fence = re.search(r"(?m)^~~~([\w+#.-]+)|^```([\w+#.-]+)", q)
    if fence:
        return fence[1] or fence[2]
    names = re.findall(r"(?<!\w)(?:C\+\+|C#|[a-zA-Z]+)(?!\w)", q)
    matches = {
        name
        for name in names
        if verify.runtime(name) in verify.SUPPORTED - {"dependencies"}
        and (len(name) > 2 or name in ("Go", "JS", "TS", "C", "R", "C#"))
    }
    return matches.pop() if len(matches) == 1 else ""


def plan(t):
    q = t["q"]
    label = t.get("language", "").strip() or infer_language(q)
    lang = verify.runtime(label)
    requested = t.get("check")
    local = t.get("kind") == "validate"
    if "check" in t and requested not in ("syntax", "compile", "test"):
        raise ValueError("invalid check")
    if "tests" in t:
        if requested not in (None, "test"):
            raise ValueError("tests require test mode")
        verify.validate_tests(t["tests"])
        requested = "test"
    if lang not in verify.SUPPORTED:
        if local or requested:
            raise ValueError("unsupported language")
        return {}
    if (
        not requested
        and not local
        and re.match(r"^\s*(?:review|explain|describe|compare|critique|audit|diff)\b", q, re.I)
    ):
        return {}
    mode = requested or "syntax"
    if not requested and sandbox_enabled():
        if (
            not local
            and lang in verify.RUNTIMES
            and re.search(
                r"\b(?:function|func|fn|def)\s+[\x60'\"]?(?!(?:that|to|which|for|taking|with)\b)[A-Za-z_]\w*", q
            )
        ):
            mode = "test"
        elif lang in verify.COMPILERS:
            mode = "compile"
    if mode in ("test", "compile"):
        if not sandbox_enabled() or lang not in (verify.RUNTIMES if mode == "test" else verify.COMPILERS):
            raise ValueError("sandbox check unavailable")
        if local and mode == "test" and "tests" not in t:
            raise ValueError("local tests require cases")
    result = dict(language=label, runtime=lang, check=mode)
    if "tests" in t:
        result["tests"] = json.dumps(t["tests"])
    return result


def validate(t):
    spec = plan(t)
    request = {**spec, "language": spec["runtime"], "options": [t["q"]]}
    proc = subprocess.run(
        [sys.executable, "-I", str(Path(verify.__file__))],
        input=json.dumps(request).encode(),
        capture_output=True,
        timeout=35,
        check=True,
    )
    result = json.loads(proc.stdout)
    if result["passed"] != [True]:
        raise ValueError("validation failed")
    return {"language": spec["runtime"], "check": spec["check"], "passed": True}
