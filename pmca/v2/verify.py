"""Deterministic checks on standalone model answers. Invoked by the Go engine."""

import graphlib
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from xml.etree import ElementTree

ALIASES = {
    "py": "python",
    "python3": "python",
    "golang": "go",
    "rs": "rust",
    "js": "javascript",
    "node": "javascript",
    "node.js": "javascript",
    "ts": "typescript",
    "jsx": "javascript",
    "c++": "cpp",
    "c#": "csharp",
    "sh": "bash",
    "shell": "bash",
    "yml": "yaml",
    "html5": "html",
    "sqlite": "sql",
    "postgresql": "sql",
    "mysql": "sql",
}
RUNTIMES = {"python", "go", "rust", "javascript"}
GRAMMARS = frozenset(
    """
    bash c cpp csharp css dart dockerfile elixir go graphql haskell hcl java javascript
    kotlin lua perl php r ruby rust scala sql swift terraform tsx typescript zig
""".split()
)
SUPPORTED = GRAMMARS | {"dependencies", "python", "json", "xml", "html", "toml", "yaml"}


def runtime(name):
    key = name.strip().lower()
    if key not in ALIASES:
        key = re.sub(r"\s*[\d.]+$", "", key).strip()
    return ALIASES.get(key, key)


def validate_tests(tests):
    if not isinstance(tests, dict) or set(tests) != {"function", "cases"}:
        raise ValueError("test specification")
    if not isinstance(tests["function"], str) or not re.fullmatch(r"[A-Za-z_]\w{0,79}", tests["function"], re.ASCII):
        raise ValueError("function name")
    cases = tests["cases"]
    if not isinstance(cases, list) or not 1 <= len(cases) <= 32:
        raise ValueError("case count")
    for case in cases:
        if not isinstance(case, dict) or set(case) != {"args", "expected"}:
            raise ValueError("test case")
        if not isinstance(case["args"], list) or len(case["args"]) > 12:
            raise ValueError("arguments")
        for value in [*case["args"], case["expected"]]:
            if type(value) is bool or (type(value) is int and abs(value) < 2**53):
                continue
            if not isinstance(value, str) or len(value) > 2048 or not value.isprintable():
                raise ValueError("unsupported literal")
    if len(json.dumps(tests)) > 32768:
        raise ValueError("test size")


def source(value):
    value = value.strip()
    fence = re.fullmatch(r"~~~[^\n]*\n(.*?)\n~~~|```[^\n]*\n(.*?)\n```", value, re.S)
    if fence:
        value = fence[1] or fence[2] or ""
    if not value.strip() or len(value) > 131072:
        raise ValueError("empty or oversized source")
    return value


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def dependencies(graph):
    if not isinstance(graph, dict) or not graph or len(graph) > 512:
        raise ValueError("expected a dependency map")
    for name, deps in graph.items():
        if (
            not name.strip()
            or not isinstance(deps, list)
            or any(not isinstance(d, str) or d not in graph for d in deps)
            or len(set(deps)) != len(deps)
        ):
            raise ValueError("invalid dependency")
    return list(graphlib.TopologicalSorter(graph).static_order())


def syntax(lang, code):
    if lang == "go" and not re.search(r"(?m)^\s*package\s+\w+", code):
        code = "package candidate\n" + code
    if lang == "python":
        compile(code, "<candidate>", "exec")
    elif lang in ("json", "dependencies"):

        def reject(token):
            raise ValueError(token)

        obj = json.loads(code, parse_constant=reject, object_pairs_hook=unique)
        if lang == "dependencies":
            dependencies(obj)
    elif lang == "toml":
        tomllib.loads(code)
    elif lang == "xml":
        ElementTree.fromstring(code)
    elif lang == "yaml":
        import yaml

        class Loader(yaml.SafeLoader):
            def construct_mapping(self, node, deep=False):
                self.flatten_mapping(node)
                return unique(self.construct_pairs(node, deep=deep))

        list(yaml.load_all(code, Loader=Loader))
    elif lang == "html":
        import html5lib

        parser = html5lib.HTMLParser(strict=True)
        if re.match(r"\s*(?:<!doctype|<html\b)", code, re.I):
            parser.parse(code)
        else:
            parser.parseFragment(code)
    elif lang in GRAMMARS:
        from tree_sitter_language_pack import get_parser

        if get_parser(lang).parse(code.encode()).root_node.has_error:
            raise ValueError("parse error")
    else:
        raise ValueError("unsupported language")


def program(lang, code, tests, marker):
    """Build a fixed test driver from data, never a model-supplied shell command."""

    def literal(value):
        return repr(value) if lang == "python" else json.dumps(value, ensure_ascii=False)

    calls = []
    for case in tests["cases"]:
        args = ", ".join(map(literal, case["args"]))
        calls.append(f"{tests['function']}({args})")
    if lang == "python":
        body = [f"print('{marker}' + _pmca_json.dumps({c}, ensure_ascii=False))" for c in calls]
        return code + "\nimport json as _pmca_json\n" + "\n".join(body), ["python3", "-I", "-S", "candidate"]
    if lang == "javascript":
        body = [f"console.log('{marker}' + JSON.stringify({c}));" for c in calls]
        return code + "\n;\n" + "\n".join(body), ["node", "candidate.mjs"]
    if lang == "go":
        if not re.search(r"(?m)^\s*package\s+\w+", code):
            code = "package main\n" + code
        # Go's println writes scalar values to stderr without importing packages.
        body = [f"pmcaPrint({c})" for c in calls]
        output = f"""
func pmcaPrint(v any) {{
    switch x := v.(type) {{
    case string: println("{marker}s" + x)
    case bool: print("{marker}b"); println(x)
    {"".join(f'case {k}: print("{marker}i"); println(x);' for k in "int int8 int16 int32 int64 uint uint8 uint16 uint32 uint64".split())}
    default: panic("unsupported result")
    }}
}}
"""
        return code + output + "\nfunc main(){\n" + "\n".join(body) + "\n}", ["go", "run", "candidate.go"]
    if lang == "rust":
        body = [f'println!("{marker}{{:?}}", {c});' for c in calls]
        return code + "\nfn main(){\n" + "\n".join(body) + "\n}", ["rustc", "--edition=2021", "candidate.rs"]
    raise ValueError("unsupported runtime")


def matches(lang, output, marker, tests):
    lines = [line[len(marker) :] for line in output.decode().split("\n") if line.startswith(marker)]
    if len(lines) != len(tests["cases"]):
        return False
    for raw, case in zip(lines, tests["cases"], strict=True):
        expected = case["expected"]
        if lang == "go":
            prefix = {str: "s", int: "i", bool: "b"}[type(expected)]
            value = expected if isinstance(expected, str) else json.dumps(expected)
            if raw != prefix + value:
                return False
        else:
            actual = json.loads(raw)
            if type(actual) is not type(expected) or actual != expected:
                return False
    return True


COMPILERS = {
    "c": ["gcc", "-fsyntax-only", "candidate.c"],
    "cpp": ["g++", "-std=c++20", "-fsyntax-only", "candidate.cpp"],
    "go": ["go", "build", "-o", "/tmp/app", "candidate.go"],
    "rust": ["rustc", "--edition=2021", "--crate-type=lib", "--emit=metadata", "candidate.rs"],
    "javascript": ["node", "--check", "candidate.mjs"],
    "bash": ["bash", "-n", "candidate.sh"],
}


def run_tests(lang, code, tests):
    if os.getenv("PMCA_ALLOW_TESTS") != "1" or sys.platform != "linux":
        return False
    marker = os.urandom(16).hex()
    if tests is None:
        data, argv = code, COMPILERS[lang]
        if lang == "go" and not re.search(r"(?m)^\s*package\s+\w+", code):
            data = "package candidate\n" + code
        elif (
            lang == "go" and re.search(r"(?m)^\s*package\s+main\b", code) and not re.search(r"\bfunc\s+main\s*\(", code)
        ):
            data = re.sub(r"(?m)^\s*package\s+main\b", "package candidate", code, count=1)
    else:
        data, argv = program(lang, code, tests, marker)
    # Only the immutable candidate file and system runtime are mounted.
    cmd = """
        /usr/bin/systemd-run --user --scope --quiet
        -p MemoryMax=1G -p TasksMax=64 -p RuntimeMaxSec=25s
        /usr/bin/bwrap --unshare-all --unshare-user --disable-userns
        --die-with-parent --new-session --cap-drop ALL --clearenv
        --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib
        --proc /proc --dev /dev --size 268435456 --tmpfs /tmp --chdir /tmp
        --setenv PATH /usr/bin --setenv HOME /tmp --setenv GOMAXPROCS 3
        --setenv GOPROXY off --setenv GOTOOLCHAIN local --setenv CGO_ENABLED 0
    """.split()
    if Path("/lib64").exists():
        cmd.extend(["--ro-bind", "/lib64", "/lib64"])
    with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryFile() as output:
        path = Path(folder) / argv[-1]
        path.write_text(data, encoding="utf-8")
        cmd += [
            "--ro-bind",
            str(path),
            "/tmp/" + path.name,
            "/usr/bin/prlimit",
            "--cpu=12",
            "--fsize=33554432",
            "--nofile=256",
            "--core=0",
            "--",
        ]
        if tests is not None and lang == "rust":
            argv = ["sh", "-c", "rustc --edition=2021 candidate.rs && ./candidate"]
        proc = subprocess.run(cmd + argv, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, timeout=28)
        output.seek(0)
        if proc.returncode != 0 or tests is None:
            return proc.returncode == 0
        raw = output.read(262145)
        return len(raw) <= 262144 and matches(lang, raw, marker, tests)


def check(request):
    lang = request["language"]
    mode = request["check"]
    tests = None
    if mode == "test":
        tests = json.loads(source(request["tests"]), object_pairs_hook=unique)
        validate_tests(tests)
    elif mode not in ("syntax", "compile"):
        raise ValueError("check mode")
    if mode != "syntax":
        binary = (
            COMPILERS[lang][0]
            if mode == "compile"
            else {"go": "go", "python": "python3", "rust": "rustc", "javascript": "node"}[lang]
        )
        if not all(os.access("/usr/bin/" + name, os.X_OK) for name in ("bwrap", "systemd-run", "prlimit", binary)):
            raise OSError("missing sandbox or compiler")
    passed = []
    for answer in request["options"]:
        try:
            code = source(answer)
            if mode == "syntax":
                syntax(lang, code)
                passed.append(True)
            else:
                passed.append(run_tests(lang, code, tests))
        except (ValueError, SyntaxError, RecursionError, ElementTree.ParseError):
            passed.append(False)
        except Exception as exc:
            # Third-party parsers use their own exceptions. Missing modules are setup errors.
            if type(exc).__module__.split(".")[0] not in {"yaml", "html5lib"}:
                raise
            passed.append(False)
    return {"passed": passed, "tests": tests}


if __name__ == "__main__":
    request = json.load(sys.stdin)
    if request["check"] == "syntax" and sys.platform == "linux":
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
        resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    print(json.dumps(check(request)))
