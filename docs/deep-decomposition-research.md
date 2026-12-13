# Deep Decomposition for Local Code Generation

## System Architecture

### Cascade Flow

```
run() → cascade(root)
         │
         ├─ force_leaf? (depth > max, or project_mode && depth >= 1)
         │   │
         │   yes → _code_leaf()                    no → design_phase()
         │          │                                    │
         │          ├─ auto_fix_deterministic()           ├─ architect.generate_spec()
         │          ├─ static_analysis_gate()             ├─ architect.decompose()
         │          ├─ spec_coverage_check()              │    LEAF → mark as leaf
         │          ├─ calibrate_tests()                  │    subtasks → create children
         │          ├─ oracle_repair_tests()              │
         │          │                                    ├─ review child specs (!project_mode)
         │          ▼                                    │
         │    review_phase()                             ▼
         │      │                                  cascade(child) for each child
         │      ├─ smoke test (run_tests)                │
         │      │    pass → review + faking check        ▼
         │      │    fail → extract errors           integrate_phase()
         │      │                                      ├─ assemble snippets (project_mode)
         │      ├─ retry loop (max_retries)            ├─ run integration tests
         │      │    ├─ coder.fix() or .implement()    └─ verify integration
         │      │    ├─ auto_fix_deterministic()
         │      │    ├─ calibrate_tests()
         │      │    ├─ oracle_repair_tests()
         │      │    └─ spec_coverage_check()
         │      │
         │      └─ VERIFIED or FAILED
```

### File Structure

```
pmca/
├── cli.py                  # Click CLI: run, status, resume, models, setup, serve, rag-index, mcp
├── orchestrator.py         # Cascade controller (1221 lines)
├── agents/
│   ├── architect.py        # Spec generation + decomposition (166 lines)
│   ├── coder.py            # Code implementation + fix (219 lines)
│   ├── reviewer.py         # LLM verification (85 lines)
│   ├── watcher.py          # Test execution + deterministic repair (1348 lines)
│   └── tester.py           # Test generation agent
├── prompts/
│   ├── architect.py        # DESIGN_SPEC, DECOMPOSE, DECOMPOSE_PROJECT prompts
│   ├── coder.py            # IMPLEMENT, IMPLEMENT_SIMPLE, FIX, FIX_TESTS prompts
│   ├── reviewer.py         # VERIFY_SPEC, VERIFY_CODE, VERIFY_TESTS prompts
│   └── watcher.py          # SMOKE_TEST, FINAL_VERIFY prompts
├── api/
│   └── server.py           # OpenAI-compatible FastAPI server
├── tasks/
│   └── state.py            # TaskNode, TaskState, TaskResult dataclasses
├── models/
│   └── manager.py          # Ollama ModelManager with telemetry
└── config/
    ├── test_7b.yaml        # Qwen 7B (primary benchmark config)
    ├── test_14b.yaml       # Qwen 14B
    └── test_mixed.yaml     # DeepSeek 16B architect + Qwen 7B coder
```

### Agents

**ArchitectAgent** (`pmca/agents/architect.py`)
- `generate_spec()` — structured spec: Purpose, Interface, Dependencies, Acceptance Criteria, Robustness
- `decompose()` — decides LEAF vs subtasks; single class always → LEAF; multi-file uses DECOMPOSE_PROJECT_PROMPT with TARGET_FILE/EXPORTS/DEPENDS_ON metadata
- `extract_interface_from_code()` — AST-based, zero LLM tokens, extracts public signatures for sibling context

**CoderAgent** (`pmca/agents/coder.py`)
- `implement()` — routes by difficulty: "simple" → IMPLEMENT_SIMPLE_PROMPT (skip planning), "complex" → IMPLEMENT_PROMPT (ICoT: Specification + Idea)
- `implement_best_of_n()` — N candidates at varying temperatures (0.2, 0.35, 0.5, ...), pick best by test pass count
- `implement_with_tests()` — generate code that must pass provided tests
- `fix()` — alternating strategy: odd retries fix code, even retries fix tests; hash-based dedup forces test-fix when duplicate code detected; temperature escalation: 0.2 + retry * 0.1

**ReviewerAgent** (`pmca/agents/reviewer.py`)
- `verify_spec()` — check child spec aligns with parent (skipped in project_mode)
- `verify_code()` — check implementation matches specification
- `verify_tests()` — check test quality (skipped in project_mode)
- `verify_integration()` — verify all children integrate (skipped in project_mode)

**WatcherAgent** (`pmca/agents/watcher.py`) — largest agent, handles all deterministic repair
- `run_tests()` — execute pytest with `--showlocals`, parse pass/fail counts
- `extract_structured_errors()` — parse pytest output into TestError objects with local_variables
- `static_analysis_gate()` — ast.parse syntax check + API consistency lint → (blocking, informational) errors
- `auto_fix_deterministic()` — multi-pass chain (see below)
- `calibrate_tests()` — conservative: fix assertions within 25% or power-of-10 threshold
- `oracle_repair_tests()` — aggressive: trust non-zero/non-empty actual values as oracles
- `check_not_faked()` — LLM call: verify code isn't stubbed
- `spec_coverage_check()` — regex + AST: verify all names from spec are defined in code
- `final_verification()` — end-to-end LLM check

### Deterministic Repair Chain

Runs before LLM review (zero tokens) and after each fix retry:

```
auto_fix_deterministic()
  ├─ _fix_package_imports()           # from pkg.module → from module
  ├─ _fix_mutable_defaults()          # def f(x=[]) → def f(x=None)
  ├─ _fix_attr_method_shadowing()     # self.size → self._size when def size() exists
  ├─ ruff --fix                       # auto-format
  └─ KNOWN_IMPORTS injection          # add missing stdlib/typing imports

static_analysis_gate()
  ├─ ast.parse()                      # syntax check
  └─ _check_api_consistency()         # detect attr/method shadowing + mixed callsites
       ├─ Pass 1: scan impl files     # self.X attr vs def X() method in same class
       └─ Pass 2: scan test files     # obj.X access vs obj.X() call (_UsageVisitor)

spec_coverage_check()
  ├─ extract names from spec          # regex: backticks, PascalCase, "implement X"
  └─ check defined in workspace       # AST scan for class/function definitions

calibrate_tests()                     # conservative assertion repair
  ├─ run pytest, parse failures
  ├─ numeric: fix if within 25% or power-of-10 (skip sign flips)
  └─ string: fix case differences only

oracle_repair_tests()                 # aggressive assertion repair (2nd pass)
  ├─ run pytest, parse remaining failures
  ├─ numeric: trust actual if actual != 0
  └─ string: trust actual if not empty/whitespace
```

### Gate Telemetry

`_gate_stats` (defaultdict(int)) auto-tracks all deterministic repairs:

| Counter | What it counts |
|---------|---------------|
| `auto_fix` | Deterministic fixes in first pass |
| `auto_fix_retry` | Deterministic fixes after retries |
| `syntax_errors` | Blocking errors from static analysis |
| `interface_inconsistency` | Attr/method shadowing detected by API lint |
| `lint_issues` | Informational lint warnings |
| `spec_coverage_gaps` | Missing names injected back into spec |
| `calibrations` | Test assertions fixed (conservative, 1st pass) |
| `calibrations_retry` | Test assertions fixed (conservative, retry) |
| `oracle_repairs` | Test assertions fixed (aggressive oracle) |

### Key Design Decisions

**Difficulty Routing** — `Orchestrator._estimate_difficulty()` is a deterministic classifier (zero LLM cost). Heuristics: function/class count > 2, cross-file deps, algorithmic keywords, spec length > 500 chars. Simple tasks skip the planning section in IMPLEMENT_PROMPT, which avoids 7B "overthinking" degradation.

**ICoT over SCoT** — Replaced SEQUENCE/BRANCH/LOOP structured chain-of-thought with simpler Intention-based CoT (Specification + Idea). SCoT's rigid structure confused 7B models; ICoT lets them state the idea in natural language before coding.

**Single-Class LEAF Rule** — The decompose prompt forces LEAF output for any single-class spec, even with many methods. Over-decomposition (splitting a class into per-method subtasks) consistently broke the code — each subtask generated a separate file with its own class definition.

**Alternating Fix Strategy** — Odd retries (1,3,5...) fix code, even retries (2,4...) fix tests. This addresses the circular validation problem: when the coder generates both code and tests, sometimes the test assertions are wrong, not the code.

**Oracle Repair** — After conservative calibration (25% threshold), a second pass aggressively trusts actual values. Guards: skip if actual is 0 (likely code returns nothing) or empty string (likely code bug). This catches mismatches beyond calibration's reach — e.g., `assert balance == 150.0` when actual is `50.0` (correct).

**Attr/Method Shadowing Auto-Fix** — 7B models consistently generate `self.size = 0` alongside `def size(self)`. Directive error messages ("rename the attribute") are ignored by 7B. The deterministic fix renames `self.size` → `self._size` via regex after AST detection. This is the pattern that fixed linked_list from 4/6 to 6/6 probes.

### Project Mode (Multi-File)

Enabled when `max_depth > 1`. At depth 0: decompose into file modules using DECOMPOSE_PROJECT_PROMPT (each subtask = one .py file with TARGET_FILE/EXPORTS/DEPENDS_ON metadata). At depth >= 1: force leaf, implement single file. Assembly uses FileAssembler with Kahn's topological sort on dependency metadata. LLM spec review, test review, and integration review are all skipped (7B too unreliable for these meta-tasks).

---

## Research Findings — Implementation Status

| # | Technique | Source | Status |
|---|-----------|--------|--------|
| 1 | Test-First Generation | TiCoder (ICSE 2025), AlphaCodium, AgentCoder | **Implemented** — `TesterAgent`, `test_first` config, `implement_with_tests()` |
| 2 | Best-of-N Sampling | Top Pass (2024), Scalable Best-of-N (2025) | **Implemented** — `implement_best_of_n()`, configurable `best_of_n` |
| 3 | Debugging Decay — Fresh Start | Nature Sci Reports 2025 | **Implemented** — `fresh_start_after` config |
| 4 | ICoT Prompting | ACM TOSEM 2024 (adapted) | **Implemented** — replaced SCoT |
| 5 | Static Analysis Gate | ICSE 2025 static analysis feedback | **Implemented** — full chain |
| 6 | Property-Based / Metamorphic Testing | FSE 2025 | **Prompt guidance only** — full Hypothesis not done |
| 7 | Sub-Module Composition | CodeChain (ICLR 2024) | **Skipped** — single-class LEAF rule works better |

### Additionally Implemented (not in original research plan)

| Technique | Source | Status |
|-----------|--------|--------|
| Lesson Records | TraceCoder (ICSE 2025) | **Implemented** — `LessonRecord`, `extract_lesson()`, injected into fix prompts |
| Semgrep Autofix | — | **Implemented** — custom YAML rules for 7B anti-patterns |
| Cross-Execution Gate | ConVerTest (2024) | **Implemented** — N×1 test validation for best-of-N |
| Targeted Micro-Fix | — | **Implemented** — AST function extraction + surgical LLM fix |

---

## Phase 2: Next Steps

### Phase 2A: Deterministic Runtime Error Repair (zero tokens)

**Source**: CodeHalu (AAAI 2025), Preguss (2025), TraceFixer (2025)

Map common Python runtime errors to deterministic AST transformations. When a test fails with a traceback pointing to a specific line, apply a pattern-matched fix:

| Error Type | Pattern | Deterministic Fix |
|-----------|---------|-------------------|
| `TypeError: '<' not supported ... NoneType` | Sort/comparison with None | Wrap sort key: `key=lambda x: (x is None, x)` |
| `TypeError: ... NoneType has no attribute` | Attribute access on None | Inject `if obj is not None:` guard |
| `IndexError: list index out of range` | `data[0]` or `data[idx]` | Inject `if not data: return default` |
| `KeyError: 'X'` | `dict['X']` | Replace with `dict.get('X', default)` |
| `ZeroDivisionError` | `a / b` | Inject `if b == 0: raise ValueError(...)` |

This runs **before** the targeted micro-fix (which uses LLM) — a free pre-pass. Estimated impact: **+2-3 probes** (the None-handling and IndexError cases).

Implementation: `_fix_runtime_errors_deterministic(error: TestError, workspace: Path) -> int` in watcher.py. Parse traceback → find line → AST-match pattern → apply fix.

**Estimated effort**: Medium. **Impact**: High (directly addresses 4/6 remaining failures).

### Phase 2B: Defensive Guard Injection (zero tokens)

**Source**: Preguss (2025), NL2Contract (2025)

After code generation, before tests run: AST-walk all generated functions, find potential runtime error sites, inject guards proactively. Not error-driven — preventive.

Scan for:
- **Sort calls** with lambda keys → wrap key to handle None: `(v is None, v)`
- **`data[0]`** or **`data[-1]`** without preceding empty check → inject `if not data: return ...`
- **`raise KeyError`** or **`raise ValueError`** in methods whose spec says "return False/None if not found" → replace with return
- **Division** without zero guard → inject guard

This catches bugs before they ever manifest as test failures. Saves both LLM and test-execution budget.

**Estimated effort**: Medium. **Impact**: High (prevents bugs rather than fixing them post-hoc).

### Phase 2C: Type-Aware Edge Case Test Injection (zero tokens)

**Source**: EvalPlus (NeurIPS 2023/2025), LLM failure analysis (2025)

After the LLM generates tests, inject additional edge case assertions based on function signatures:

```
def f(items: list) → inject: f([]), f([None]), f([single_item])
def f(x: str)      → inject: f(""), f(" "), f(None)
def f(x: int)      → inject: f(0), f(-1), f(None)
def f(x: dict)     → inject: f({}), f({"key": None})
```

Extract types from AST (function annotations or `isinstance` checks in the body). Generate minimal test cases that exercise each edge case. Append to the test file.

These tests catch bugs early — if the code crashes on `f([])`, the deterministic repair chain has a clear error to work with.

**Estimated effort**: Medium. **Impact**: Medium (catches edge cases that LLM tests miss, but may also create false failures on intentionally non-handling code).

### Phase 2D: Lightweight Mutation Testing Gate (zero tokens)

**Source**: Meta Mutation-Guided Testing (FSE 2025), LLMLOOP (ICSME 2025)

After code passes all tests (just before VERIFIED), inject 5-10 AST mutations:
- Negate an `if` condition
- Swap `<` ↔ `<=`, `+` ↔ `-`
- Remove a `return` statement
- Change `True` ↔ `False`

Re-run tests for each mutant. If tests fail to catch >50% of mutants, flag the test suite as **weak** — don't declare VERIFIED yet. This prevents the "fake code" problem more reliably than the current LLM-based `check_not_faked`.

**Estimated effort**: Medium-high. **Impact**: Medium (improves test quality detection, reduces false VERIFIED).

### Phase 2E: Differential Testing for Best-of-N (zero tokens)

**Source**: Semantic Triangulation (2025), Ensemble Selection (2025)

Enhance `implement_best_of_n()`. Currently picks candidate by test pass count. Instead:
1. Extract function signatures from all N candidates
2. Generate 50 random type-compatible inputs
3. Run all candidates on those inputs
4. Pick the candidate whose outputs agree with the **majority** on the most inputs

This is fully deterministic after generation. Catches candidates that pass their own tests but disagree with the consensus.

**Estimated effort**: Medium. **Impact**: Medium (only when best_of_n > 1).

### Phase 2F: Grammar-Constrained Decoding (zero tokens)

**Source**: ICML 2025

Use Ollama's GBNF grammar support to guarantee syntactically valid Python output. Eliminates a class of syntax errors that currently consume retry budget.

For structured output (JSON specs, task decomposition), use JSON schema mode (already supported by Ollama). For code generation, define a grammar that ensures balanced delimiters and valid indentation.

**Estimated effort**: Low. **Impact**: Low-medium (syntax errors are already caught by `auto_fix_deterministic`).

### Phase 2G: Execution Trace Divergence (cheap LLM)

**Source**: TraceFixer (2025), Divergence-Driven Debugging (ICPC 2025)

When micro-fix fails: instrument the failing test with `sys.settrace()` to capture variable values at each line. Identify where `actual != expected` first occurs. Include this divergence point in the fix prompt:

> "At line 42, `balance` is -10 but should be 0. The preceding assignment `balance = balance - amount` did not check for overdraft."

This gives the 7B model much more targeted fix guidance than the current "here's the function + error" approach.

**Estimated effort**: High. **Impact**: Medium (improves micro-fix success rate on complex bugs).

### Priority Matrix

| ID | Technique | Tokens | Effort | Impact | Dependencies |
|----|-----------|--------|--------|--------|-------------|
| **2A** | Runtime error repair | 0 | Medium | **High** | None |
| **2B** | Defensive guard injection | 0 | Medium | **High** | None |
| **2C** | Edge case test injection | 0 | Medium | Medium | None |
| **2D** | Mutation testing gate | 0 | Medium-high | Medium | None |
| **2E** | Differential testing | 0 | Medium | Medium | best_of_n > 1 |
| **2F** | Grammar-constrained decoding | 0 | Low | Low-medium | Ollama GBNF support |
| **2G** | Execution trace divergence | ~100 | High | Medium | micro-fix |

**Recommended implementation order**: 2A → 2B → 2C → 2D (all zero-token, progressively harder). 2A+2B together should recover 3-4 of the remaining 6 probes.

---

## What's Left to Explore (unchanged)

### Infrastructure

- **Ollama Environment Optimization**: Flash attention, KV cache tuning, batch scheduling for best-of-N. Pure infrastructure, no code changes.
- **Speculative Decoding**: Pair 7B target with 0.5B draft model for 2x throughput (when Ollama supports it).

### Training-Time

- **LoRA Adapters**: Fine-tune on PMCA fix trajectories (need 500+ examples, Unsloth feasible on 16GB VRAM). Log all (prompt, code, error, fix) tuples.
- **Self-Correction RL** (CoCoS, 2025): Online RL that trains small models to maintain correct outputs while correcting incorrect ones. 35.8% improvement on MBPP with 1B models.
- **IFD Data Selection**: Use Instruction Following Difficulty scoring to select most informative training examples.

### Evaluation

- **ReasonFlux-Coder-7B** (CURE, NeurIPS 2025): RL-trained code+test co-evolution model. Drop-in evaluation candidate for Qwen-coder-7B.

### Low Priority / Skip

- **tree-sitter**: ast module handles Python fine.
- **LongCodeZip**: Contexts small enough at 4K.
- **Full PDB**: --showlocals sufficient.
- **Full OpenTelemetry**: JSON telemetry sufficient.
- **Full Hypothesis**: Prompt guidance covers 80% of value.

---

## References

- AlphaCodium: Flow Engineering for Code (arXiv:2401.08500)
- CodeChain: Modular Self-Revision (ICLR 2024, arXiv:2310.08992)
- Blueprint2Code: Multi-Agent Pipeline (Frontiers AI 2025)
- AgentCoder: Multi-Agent with Test Designer (arXiv:2312.13010)
- CODESIM: Simulation-Driven Debugging (NAACL 2025, arXiv:2502.05664)
- TiCoder: Test-Driven Interactive Code Gen (ICSE 2025, arXiv:2404.10100)
- SCoT: Structured Chain-of-Thought (ACM TOSEM 2024, arXiv:2305.06599)
- Debugging Decay Index (Nature Sci Reports 2025)
- Property-Based Testing for LLM Code (FSE 2025, arXiv:2506.18315)
- Qwen2.5-Coder Technical Report (arXiv:2409.12186)
- ClassEval: Class-Level Code Gen (ICSE 2024)
- CodeHalu: Code Hallucination Taxonomy (AAAI 2025, arXiv:2405.00253)
- AST Hallucination Detection & Correction (FORGE 2026, arXiv:2601.19106)
- LLMLOOP: Iterative Feedback Loops (ICSME 2025)
- NL2Contract: Spec-to-Contract Extraction (arXiv:2510.12702)
- Preguss: Runtime Error-Guided Specification (arXiv:2512.24594)
- EvalPlus: Type-Aware Mutation Testing (NeurIPS 2023, arXiv:2305.01210)
- CURE: Co-Evolving Coder and Tester via RL (NeurIPS 2025, arXiv:2506.03136)
- TestART: Template-Based Test Repair (arXiv:2408.03095)
- Semantic Triangulation for Code (arXiv:2511.12288)
- TraceFixer: Execution Trace-Driven Repair (arXiv:2304.12743)
- Divergence-Driven Debugging (ICPC 2025)
- CoCoS: Self-Correcting Small Models (arXiv:2505.23060)
- Grammar-Constrained Decoding (ICML 2025)
- Meta Mutation-Guided Test Generation (FSE 2025, arXiv:2501.12862)
- Static Analysis as Feedback Loop (arXiv:2508.14419)
