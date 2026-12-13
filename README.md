# PMCA v2

Portable Modular Coding Agent (PMCA) gives Pi, OpenCode and the command line a shared tool for code proposals, writing and local calculations. PMCA reads the text you supply. Your client controls project files and commands. You can enable isolated function tests separately.

## How v2 works

The Python router handles arithmetic, hashing and validation of supplied code locally. For tasks that need a model, the Go engine sends three requests to Qwen4 through Splash. One asks for a direct answer, one explores an alternative and one checks edge cases.

```mermaid
flowchart TD
    client["Pi, OpenCode or CLI"] --> router["Python router"]
    router -->|Local task| local["Calculate, inspect or validate input"]
    local -->|Success| computed["computed"]
    local -->|Failure| failed["unverified"]
    router -->|Model task| engine["Go engine requests three Qwen4 answers"]
    engine --> checks["Group identical answers and run applicable checks"]
    checks --> answers{"How many answers remain?"}
    answers -->|None| failed
    answers -->|One| candidate["candidate"]
    answers -->|Two or three| judge["Qwen4 judge"]
    judge -->|Valid choice| candidate
    judge -->|No valid choice after retry| failed
```

The engine discards incomplete answers and groups identical ones. For supported standalone code, PMCA checks each distinct answer before selection. Only answers that pass can reach the judge. The engine shuffles the remaining answers before asking Qwen4 to choose one. A single remaining answer skips the judge.

In a `candidate` record, `complete` counts complete solver answers before filtering. The `judged` flag tells you whether the judge chose the answer. Review the proposal and run your project's tests before using it.

## 85-task exam

A PMCA prototype passed 84 of 85 tasks (98.8%). Qwen4 alone passed 71 (83.5%). The prototype solved 14 more arithmetic and tracing tasks but passed one fewer Python coding task.

| Task | Qwen4 alone | PMCA prototype with Qwen4 |
| --- | ---: | ---: |
| Arithmetic | 26/30 | 30/30 |
| Predict Python output | 20/30 | 30/30 |
| Read tables | 10/10 | 10/10 |
| Answer questions about long documents | 3/3 | 3/3 |
| Write Python code | 12/12 | 11/12 |
| **Total** | **71/85** | **84/85** |

The baseline sent all 85 prompts to Qwen4. The prototype used specialized tools for all 73 noncoding tasks. Only the 12 coding tasks went to Qwen4. The judge and a simple vote passed the same 11 tasks.

Qwen4 alone took 2,183.95 seconds before grading, with up to three concurrent requests. The prototype used seven solver slots and one judge slot and took 25.75 seconds including grading. Both runs excluded model loading. The different workloads and concurrency limits prevent a direct speed comparison.

We tuned the prototype on this exam. The released v2 CLI does not include the prototype's specialized tools for multistep arithmetic, Python tracing, tables or documents. The 84/85 score applies only to the prototype on this fixed exam.

## Try a local calculation

On Linux or macOS, run these commands from the repository root with Python 3.11 or later.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
echo '{"kind":"calc","q":"(22+8)/4"}' | pmca v2
```

Look for `"status": "computed"` and `"value": "15/2"` in the first record. This calculation works offline without Go or a model.

## Connect Qwen4

Install Go 1.23 or later. PMCA builds and caches its Go engine on the first model request.

Run Splash with `lmstudio-community/Qwen4-35B-A3B-MLX-4bit` at `127.0.0.1:19259`. If you use a different local port, set `PMCA_PORT`. Check both endpoints if requests return `unverified`.

- `GET /status` must report `ready: true` and a value from 2 through 8 for `memory_plan.budget.concurrent_requests`.
- `GET /v1/models` must list the model ID above.

## Request code in any language

```sh
echo '{"kind":"code","language":"SQLite","q":"Напиши запрос, который возвращает число 42."}' | pmca v2
```

The prompt asks in Russian for a query that returns 42. The optional `language` field accepts a programming language, version or dialect such as `C++20`, `Rust` or `PostgreSQL 16`. PMCA passes the name you supply to the solvers and judge. The model uses the context in `q` if you omit the field. Quality varies by language.

Include relevant source in `q` and omit secrets. Specify the response language in the prompt if you want explanations in another language.

## Check code before selection

Use `validate` to check existing source without sending it to a model. Use `code` to generate and check a standalone file. Specify `language` so PMCA can choose a checker. For a prose review or a patch, use `ask`. If PMCA cannot identify a supported language for a code proposal, it reports `verification.mode` as `skipped`.

```sh
echo '{"kind":"validate","language":"json","q":"{\"port\":8080}"}' | pmca v2
echo '{"kind":"validate","language":"dependencies","q":"{\"api\":[\"db\"],\"db\":[]}"}' | pmca v2
```

For a software design, use `dependencies` with a JSON object mapping each component to the components it requires. PMCA rejects cycles, missing components and duplicate dependencies. To generate a graph, use `kind: "code"` with the same language. Check the architecture against your requirements separately.

### Syntax and document parsing

PMCA installs the parsers by default. It rejects duplicate keys in JSON and YAML. This example checks the syntax of each proposed YAML document.

```sh
echo '{"kind":"code","language":"yaml","q":"Write a YAML mapping with port 8080."}' | pmca v2
```

Syntax checks cover Bash, C, C++, C#, CSS, Dart, Dockerfile, Elixir, Go, GraphQL, Haskell, HCL, HTML, Java, JavaScript, JSON, Kotlin, Lua, Perl, PHP, Python, R, Ruby, Rust, Scala, SQL, Swift, Terraform, TOML, TSX, TypeScript, XML, YAML and Zig. Use the language names shown here without version numbers.

Parsing can catch malformed input. It cannot confirm that a program works, a configuration matches your schema or a page renders correctly. PMCA parses HTML documents and fragments without running scripts.

### Compiler checks and function tests on Linux

Set `PMCA_ALLOW_TESTS=1` when launching the CLI or client to enable sandboxed compilation and execution. You need a systemd user session, Bubblewrap with user namespaces, `prlimit` and the relevant tools in `/usr/bin`. Set the variable to `0` to keep automatic checks at the parser level.

With the sandbox enabled, PMCA uses Go build, Rust metadata compilation, GCC or G++ syntax and type checks, Node.js syntax checks and Bash parsing for the corresponding languages. You can request these checks with `"check":"compile"`. They cover standalone source, not a full project build.

For a named Python, Go, Rust or JavaScript function, PMCA can run input and output cases. Supplying `tests` selects this mode automatically. When the sandbox is enabled, PMCA also recognizes prompts such as `Write a Rust function twice(x)` and generates cases. Use `"check":"test"` to request function tests explicitly. With `validate`, supply your own cases.

```sh
PMCA_ALLOW_TESTS=1 pmca v2 <<'EOF'
{"kind":"code","language":"Python","check":"test","q":"Write calc(expr) for integer arithmetic with optional spaces. Division truncates toward zero.","tests":{"function":"calc","cases":[{"args":["14-3/2"],"expected":13},{"args":["1 + 2 * 3"],"expected":7}]}}
EOF
```

Use a standalone function with up to 12 positional arguments and a single return value. Arguments and results can be booleans, printable strings of up to 2,048 characters or integers in the JavaScript safe range. Supply 1 to 32 cases. If you omit `tests`, PMCA asks Qwen4 to generate cases from the task description without showing it the proposals. Inspect the generated expectations in `verification.tests` because they can be wrong.

For compilation and testing, PMCA runs each distinct answer in a separate sandbox with a read-only system tree, temporary storage, no network access and limits on time, memory and processes. It does not mount your project. If a requested check cannot run or no answer passes, the task returns `unverified`. When available, `verification.checked` and `verification.passed` count distinct answers.

## Use Pi or OpenCode

Install your preferred client separately and start it from the activated environment.

- For Pi, run `pmca-pi`.
- For OpenCode, run `npm install @opencode-ai/plugin` in your OpenCode configuration directory (usually `~/.config/opencode`), then run `pmca-opencode` from your project.

Both clients expose the `pmca` tool. The client decides when to call it. Pass one task directly or group independent tasks in a `tasks` array.

```json
{"tasks":[{"kind":"code","language":"Rust","q":"Write a function that doubles an i32 with checked arithmetic."},{"kind":"text","q":"Translate ‘checked arithmetic’ into Spanish."}]}
```

## Tasks and results

The CLI reads one JSON object or an array of 1 to 32 tasks from standard input. It returns a `records` array in request order. The client tool returns a single record or an array of records.

| Kind | Input | Operation |
| --- | --- | --- |
| `validate` | `q`, `language`, optional `check`, `tests` | Check existing source locally |
| `code` | `q`, optional `language`, `check`, `tests` | Propose or review code |
| `ask`, `text` | `q` | Answer a question or edit text |
| `calc` | `q` | Evaluate integer and decimal expressions with exact fractions |
| `count`, `sha256` | `q` | Count Unicode code points, whitespace-separated words, lines and UTF-8 bytes, or hash the UTF-8 text |
| `threads` | Optional `pid` | Inspect CPU limits or count live threads for a process |
| `workers` | `jobs`, optional `slots` | Estimate how many jobs to run in parallel |

CPU capacity estimates require macOS or Linux with cgroup v2. With `auto` (the default) or `ask`, PMCA recognizes simple arithmetic and some English CPU questions locally. For example, `0.1 + 0.2` returns `3/10`. Use `text` to pass literal text to the model. Other prompts can go to Qwen4. Choose an explicit local operation to avoid using the model server.

A record has status `computed` for a local result, `candidate` for a model answer or `unverified` for a failed task. The CLI exits with 2 for invalid request structure and 3 if any task failed. Successful records remain available when another task fails.

## Development

Install test dependencies with `python -m pip install -e '.[dev]'`. Run `python -m pytest` and `(cd pmca/v2/engine && go test ./...)`. The [legacy Python benchmark](benchmark/README.md) covers the earlier Ollama workflow.

## License

MIT
