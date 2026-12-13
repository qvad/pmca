import json
import os
import sys

import pytest

from pmca.v2 import route, verify

SAMPLES = {
    "dependencies": '{"app":["lib"],"lib":[]}',
    "bash": "echo hi",
    "c": "int x = 1;",
    "cpp": "int x = 1;",
    "csharp": "class X {}",
    "css": "p { color: red; }",
    "dart": "void main() {}",
    "dockerfile": "FROM scratch\n",
    "elixir": "x = 1",
    "go": "package main\nfunc main() {}\n",
    "graphql": "query { name }",
    "haskell": "x = 1\n",
    "hcl": 'name = "x"\n',
    "java": "class A {}",
    "javascript": "const x = 1;",
    "kotlin": "val a = 2\n",
    "lua": "local a = 1",
    "perl": "my $a = 1;",
    "php": "<?php echo 1;",
    "r": "x <- 1",
    "ruby": "x = 1",
    "rust": "fn main() {}",
    "scala": "object A {}",
    "sql": "SELECT 1;",
    "swift": "let x = 1",
    "terraform": 'variable "x" {}',
    "tsx": "const a = <p />;",
    "typescript": "const a: number = 1;",
    "zig": "const n = 1;",
    "html": "<p>Hello</p>",
    "json": '{"n":1}',
    "toml": "n = 1",
    "yaml": "n: 1",
    "python": "x = 1",
    "xml": "<root/>",
}


@pytest.mark.parametrize("lang", sorted(verify.SUPPORTED))
def test_grammar(lang):
    if lang in verify.GRAMMARS:
        pytest.importorskip("tree_sitter_language_pack")
    if lang == "html":
        pytest.importorskip("html5lib")
    verify.syntax(lang, SAMPLES[lang])


@pytest.mark.parametrize(
    ("lang", "bad"),
    [
        ("go", "package main\nfunc x( {"),
        ("rust", "fn main( {"),
        ("python", "def f(:"),
        ("javascript", "let = ;"),
        ("html", "<div></span>"),
        ("json", "NaN"),
        ("yaml", "k: ["),
        ("toml", "n ="),
        ("xml", "<root>"),
    ],
)
def test_syntax_filter(lang, bad):
    if lang in verify.GRAMMARS:
        pytest.importorskip("tree_sitter_language_pack")
    if lang == "html":
        pytest.importorskip("html5lib")
    result = verify.check(dict(language=lang, check="syntax", options=[bad, f"```{lang}\n{SAMPLES[lang]}\n```"]))
    assert result["passed"] == [False, True]


def test_execution_requires_local_consent(monkeypatch):
    monkeypatch.delenv("PMCA_ALLOW_TESTS", raising=False)
    with pytest.raises(ValueError):
        route(dict(kind="code", language="Go", q="test", check="test"))
    for args in ({"language": "unknown"}, {"tests": {}}, {"language": "JS", "tests": {}}, {"kind": "ask"}):
        with pytest.raises(ValueError):
            route({"kind": "code", "q": "demo", "check": "syntax", **args})


@pytest.mark.parametrize("value", [None, 1.5, 2**53, {}, [], "a\nb"])
def test_literal_limits(value):
    with pytest.raises(ValueError):
        verify.validate_tests(dict(function="f", cases=[dict(args=[], expected=value)]))


@pytest.mark.skipif(sys.platform != "linux" or os.getenv("PMCA_ALLOW_TESTS") != "1", reason="opt-in sandbox checks")
@pytest.mark.parametrize(
    ("lang", "code"),
    [
        ("python", "def twice(x): return x*2"),
        ("javascript", "function twice(x){return x*2;}"),
        ("go", "func twice(x int) int {return x*2}"),
        ("rust", "fn twice(x:i32)->i32{x*2}"),
    ],
)
def test_sandbox(lang, code):
    tests = dict(function="twice", cases=[dict(args=[3], expected=6), dict(args=[0], expected=0)])
    result = verify.check(
        dict(language=lang, check="test", tests=json.dumps(tests), options=[code, code.replace("*2", "+2")])
    )
    assert result["passed"] == [True, False]


@pytest.mark.skipif(sys.platform != "linux" or os.getenv("PMCA_ALLOW_TESTS") != "1", reason="opt-in sandbox checks")
def test_compact_arithmetic():
    tests = dict(function="calc", cases=[dict(args=["14 - 3/2"], expected=13), dict(args=["14-3/2"], expected=13)])
    good = "def calc(s):\n a,b=s.split('-'); x,y=b.split('/'); return int(a)-int(x)//int(y)"
    bad = good.replace("s.split('-')", "s.split(' - ')")
    assert verify.check(
        dict(language="python", check="test", tests=json.dumps(tests), options=[good, bad, "raise SystemExit(0)"])
    )["passed"] == [True, False, False]
