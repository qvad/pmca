import io
import json
import os
import sys
from unittest.mock import patch

import pytest

from pmca import v2
from pmca.v2 import policy, verify


def local(*items):
    with patch.object(v2, "infer", side_effect=AssertionError("unexpected model call")):
        return v2.read(io.BytesIO(json.dumps(items).encode()))["records"]


def test_numeric_routing():
    assert local(dict(q="calculate 3**4"))[0]["value"] == "81"
    rows = local(
        dict(kind="ask", q="what is 0.1 + 0.2?"),
        dict(q="1.5 × 4 ÷ 3"),
        dict(q="1/0"),
        dict(kind="calc", q="+".join(["1"] * 100)),
    )
    assert [r.get("value") for r in rows] == ["3/10", "2", None, None]
    assert all(r["status"] == "unverified" for r in rows[2:])


@pytest.mark.parametrize(
    ("lang", "good", "bad"),
    [
        ("dependencies", '{"app":["db"],"db":[]}', '{"app":["db"],"db":["app"]}'),
        ("dependencies", '{"app":[]}', '{"app":["missing"]}'),
        ("json", '{"a":1}', '{"a":1,"a":2}'),
        ("yaml", "a: 1", "a: 1\na: 2"),
        ("toml", "a = 1", "a = ["),
        ("python", "print(1)", "return 1"),
    ],
)
def test_local_validation(lang, good, bad):
    valid, invalid = local(*(dict(kind="validate", language=lang, q=q) for q in (good, bad)))
    assert valid["value"]["passed"] is True
    assert invalid["status"] == "unverified" and "value" not in invalid


def test_default_policy(monkeypatch):
    monkeypatch.setenv("PMCA_ALLOW_TESTS", "0")
    assert policy.plan(dict(kind="code", language="Python 3.12", q="write a function"))["check"] == "syntax"
    assert policy.plan(dict(kind="code", q="Build an HTML page"))["runtime"] == "html"
    assert not policy.plan(dict(kind="code", language="Go", q="Review this patch"))
    assert local(dict(kind="validate", q="1", language="go", check="compile"))[0]["status"] == "unverified"
    monkeypatch.setenv("PMCA_ALLOW_TESTS", "1")
    if sys.platform == "linux":
        assert policy.plan(dict(kind="code", q="Write a Rust function twice(x)"))["check"] == "test"
        assert policy.plan(dict(kind="code", language="Go", q="write a file"))["check"] == "compile"


@pytest.mark.skipif(sys.platform != "linux" or os.getenv("PMCA_ALLOW_TESTS") != "1", reason="sandbox disabled")
@pytest.mark.parametrize(
    ("lang", "good", "bad"),
    [
        ("go", "func add(a,b int) int {return a+b}", 'func x() int { return "bad" }'),
        ("rust", "fn add(x:i32)->i32{x+1}", 'fn x()->i32{"bad"}'),
        ("C++20", "int x = 42;", 'int x = "bad";'),
        ("c", "int x = 42;", "int x = unresolved;"),
        ("js", "let x = 2;", "let x; let x;"),
        ("bash", "echo hi", "if then"),
    ],
)
def test_native(lang, good, bad):
    valid, invalid = local(*(dict(kind="validate", language=lang, q=q) for q in (good, bad)))
    assert valid["value"]["check"] == "compile"
    assert invalid["status"] == "unverified"


@pytest.mark.parametrize("lang", sorted(verify.RUNTIMES))
def test_expected_value_stays_outside(lang):
    tests = {"function": "f", "cases": [{"args": [1], "expected": 12345678}]}
    src, _ = verify.program(lang, "", tests, "marker")
    assert "12345678" not in src
