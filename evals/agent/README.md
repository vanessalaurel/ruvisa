# Ruvisa agent eval — learn by building

You already have two scripts in `scripts/`:

| File | Role |
|------|------|
| `scripts/trace_agent.py` | One question → print every step → save JSON |
| `scripts/eval_agent.py` | Many questions → summary scores (older, SQLite-era docstring) |

This folder is **your** eval harness: small files, clear places for **you** to fill in, plus unit tests for the **grader** (no LLM).

## The idea (one sentence)

Each **task** is a question + what “good” looks like. You **run** the agent, **save the trace**, **grade** the trace with code, then **fix** the agent, prompt, tools, or DB.

## Files — who owns what

| File | You or scaffold? | Purpose |
|------|------------------|---------|
| `tasks.jsonl` | **You fill** | One JSON object per line = one exam question |
| `users.json` | **You fill** | Which Mongo `user_id` each task needs |
| `config.json` | Edit if needed | Model, grounded on/off, output folder |
| `hooks.py` | **You fill** | Extra checks only you care about (grounding, DB, etc.) |
| `grade.py` | Read + extend TODOs | Automatic scores (mostly done) |
| `run_one.py` | Run as-is | One task + trace + grade |
| `run_suite.py` | Run as-is | All tasks → `results/` |
| `verify_setup.py` | Run first | Mongo, catalog, test users |
| `tests/test_grade.py` | Read + add cases | Unit test the grader without Ollama |

## Step-by-step (do in order)

### Step 0 — Seed one test user (first time only)

Mongo has products but maybe no users. Create a small fake user + 2 face scans:

```bash
cd /Users/vanessalaurel/ruvisa
PYTHONPATH=. .venv/bin/python evals/agent/seed_eval_user.py
```

All starter tasks use `user_id` `ruvisa_eval_user`.

### Step 1 — Check the world is ready

```bash
PYTHONPATH=. .venv/bin/python evals/agent/verify_setup.py
```

Fix anything it prints (Mongo down, empty catalog). Catalog empty → `scripts/migrate_sqlite_to_mongo.py`.

### Step 2 — Trace one task (see the agent think)

```bash
export RUVISA_LLM_PROVIDER=ollama   # or groq
PYTHONPATH=. .venv/bin/python evals/agent/run_one.py --id Q1
```

Open the JSON under `evals/agent/results/traces/`. Read in order: `human` → `ai` (tool call?) → `tool` (data) → final `ai`.

Ask: **Did the final answer only use facts from the tool messages?**

### Step 3 — Understand the task file (`tasks.jsonl`)

Each line is one task. Fields:

- `id` — short name (`Q1`)
- `user_id` — must exist in Mongo with enough history
- `message` — what you send the agent
- `required_tools` — must be called (subset is OK for `recall`, use `require_all` in task if you add it)
- `forbidden_tools` — if any of these run, fail (e.g. `track_purchase` on read-only tasks)
- `writes_db` — if true, skip in CI or use a throwaway user
- `grounded` — `true` = tools on, `false` = ablation (no tools)

**Your job:** add 3 tasks you care about (compare products, routine under $80, etc.).

### Step 4 — Unit test the grader (no LLM)

```bash
PYTHONPATH=. .venv/bin/python -m pytest evals/agent/tests/test_grade.py -v
```

This teaches: **eval quality = grader quality**. Broken grader = fake pass/fail.

Add one test when you add a new rule in `hooks.py`.

### Step 5 — Fill `hooks.py` (your main learning)

Start with `check_products_mentioned_in_tool_output` (TODO in file).  
That catches: “called `recommend_products` but invented a different product in the reply.”

Run again:

```bash
PYTHONPATH=. .venv/bin/python evals/agent/run_one.py --id Q1
```

Check `grades` in the JSON for your new fields.

### Step 6 — Run the suite

```bash
PYTHONPATH=. .venv/bin/python evals/agent/run_suite.py
```

Open `evals/agent/results/latest_summary.json`.  
If every task passes, tasks are probably **too easy** (Parsewave would rewrite until ~10–30% pass rate).

### Step 7 — Fix loop

When a task fails, decide **where** it broke:

| Failure | Often fix |
|---------|-----------|
| Wrong / missing tool | `agent/prompts.py` tool policy |
| Tool error / empty catalog | Mongo migrate, `products` collection |
| Tool OK, answer wrong | prompt, or grounding check in `hooks.py` |
| Slow | smaller model, `RUVISA_LLM_REASONING=0`, fewer tools |
| Fake product names | force tool use, stronger grounding check |

## Relation to Parsewave

You are building a **mini RL env**: tasks + automatic reward (`grade.py`) + trajectory (`trace`).  
Improving the harness (harder tasks, honest graders) is the same job as their benchmark audits.

## Commands cheat sheet

```bash
PYTHONPATH=. .venv/bin/python evals/agent/verify_setup.py
PYTHONPATH=. .venv/bin/python evals/agent/run_one.py --id Q1
PYTHONPATH=. .venv/bin/python evals/agent/run_one.py --id Q1 --no-grade   # trace only
PYTHONPATH=. .venv/bin/python evals/agent/run_suite.py --ids Q1,Q3
PYTHONPATH=. .venv/bin/python -m pytest evals/agent/tests/ -v
```