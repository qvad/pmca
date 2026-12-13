"""Use client-native tools without replacing existing permission hooks."""

import json
import os
import sys

from . import MODEL, ROOT


def setup():
    port = int(os.environ.get("PMCA_PORT", "19259"))
    if not 1 <= port <= 65535:
        raise ValueError("PMCA_PORT")
    url = f"http://127.0.0.1:{port}/v1"
    os.environ.update(PMCA_MODEL=MODEL, PMCA_URL=url, PMCA_ROOT=str(ROOT), PMCA_PYTHON=sys.executable)
    return url


def pi():
    setup()
    args = sys.argv[1:]
    flags = ["--extension", str(ROOT / "pi.ts"), "--append-system-prompt", str(ROOT / "GUIDE.md")]
    if not any(a.split("=")[0] in ("--model", "--provider", "--models") for a in args):
        flags.extend(["--provider", "pmca-local", "--model", MODEL])
    binary = os.environ.get("PMCA_PI_BIN", "pi")
    os.execvp(binary, [binary, *flags, *args])


def opencode():
    url = setup()
    cfg = json.loads(os.environ.get("OPENCODE_CONFIG_CONTENT") or "{}")
    for key, file in (("plugin", (ROOT / "opencode.ts").as_uri()), ("instructions", str(ROOT / "GUIDE.md"))):
        if file not in cfg.setdefault(key, []):
            cfg[key].append(file)
    cfg.setdefault("provider", {})["pmca-local"] = {
        "npm": "@ai-sdk/openai-compatible",
        "name": "PMCA",
        "options": {"baseURL": url, "apiKey": "local"},
        "models": {
            MODEL: {
                "name": "Qwen4",
                "reasoning": True,
                "tool_call": True,
                "temperature": True,
                "limit": {"context": 65536, "output": 8192},
                "options": {"reasoningEffort": "high", "temperature": 0},
            }
        },
    }
    cfg["model"] = cfg["small_model"] = "pmca-local/" + MODEL
    os.environ["OPENCODE_CONFIG_CONTENT"] = json.dumps(cfg)
    binary = os.environ.get("PMCA_OPENCODE_BIN", "opencode")
    os.execvp(binary, [binary, *sys.argv[1:]])
