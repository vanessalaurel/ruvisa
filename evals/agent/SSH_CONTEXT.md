# Context for the next Cursor chat (university SSH)

Read this file first. Vanessa is learning. Guide her. Do not rewrite the eval, the agent, or the database unless she explicitly asks you to write one function.

She wants to learn agent evaluation by doing it herself: run a task, read the trace, see where the agent is wrong, then fix the task, the grader, the prompt, or a tool.

## Who she is

Vanessa (VLH), Computer and Data Engineering, City University of Hong Kong, First Class Honours. She built Ruvisa alone (final-year project, IEEE BHI, HKSTP). She also worked on low-latency trading systems. She learns by building, then checking whether the thing actually works.

## What Ruvisa is

Ruvisa is a skincare shop with a face scan and one chat agent.

- One LangGraph ReAct agent in `agent/graph.py`. It is not a team of agents.
- The brain is an LLM. On the university server she wants Ollama, model `qwen3:8b`.
- The hands are tools. The in-app tools are the 9 functions in `agent/tools.py` (`ALL_TOOLS`): `recommend_products`, `recommend_routine`, `search_products`, `get_product_info`, `get_user_profile`, `compare_analyses`, `track_purchase`, `evaluate_outcomes`, `explain_recommendation`.
- Extra tools exist and are merged into the live chat: 5 research tools in `agent/research_tools.py`, 3 review tools in `agent/review_aggregator.py`, plus optional MCP. Leave those out of the eval until she finishes the in-app tools.
- The database is local MongoDB (`mongodb://localhost:27017`, database `ruvisa`). The app reads `.env` from the repo root, not from `backend/app/db/.env`.
- `recommend_products` already has an optional `brand` argument. If the user says Anua, the tool can return only Anua products. `agent/prompts.py` tells the agent to pass `brand` and then call `explain_recommendation`.

## What an agent is, in her words

A normal chatbot only talks. This agent talks and calls Python functions. One turn is: user message, model decides, tool runs and returns real catalog or user data, model writes the answer. That loop is called ReAct. A trace is the receipt of one turn. A hallucination here means the answer names a product that the tool did not return, or that is not in the catalog.

## The eval she is learning

The small harness is `evals/agent/`. It is on purpose smaller than LangSmith. She will use LangSmith later. Do not add LangSmith now.

| File | Who edits it |
|---|---|
| `tasks.jsonl` | She writes the exam questions |
| `hooks.py` | She writes extra pass/fail rules |
| `grade.py` | Already scores tool recall, forbidden tools, and a rough catalog-name check |
| `run_one.py` | Run one task |
| `run_suite.py` | Run every task except lines whose id starts with `TODO_` |
| `seed_eval_user.py` | Creates Mongo user `ruvisa_eval_user` and two face scans |
| `verify_setup.py` | Checks Mongo, the catalog, and that user |
| `tests/test_grade.py` | Tests the grader with no LLM |

Current tasks in `tasks.jsonl`:

- Q1: acne recommendation, must call `recommend_products`
- Q3: cheap pore products, must call `search_products`
- Q6: skin change, must call `compare_analyses`
- Q7: still a placeholder. She wants a task where the user asks for the best Anua product and an explanation. Required tools should be `recommend_products` and `explain_recommendation`. The message must actually ask for the explanation, or the model may skip the second tool. `required_tools` must be a JSON list of separate names, not one comma-joined string. The tool name is `search_products`, with an s.

`track_purchase` writes to the database. Do not put it in a task until she has a throwaway user and sets `writes_db` honestly.

A good eval, in the way she practiced it: the question is clear, the setup is fair, and the grader checks the real behavior. If the model passes every time, the task is too easy. A bad eval gives a point for the wrong reason, for example "a tool was called" when the answer ignored the tool result.

## How to teach her

1. Explain in plain language, one step at a time. She asked to be taught as if she had not studied agents before.
2. Let her edit `tasks.jsonl` and `hooks.py`. Show a correct JSON line, then let her type it.
3. When something fails, open the trace and ask which step is wrong before changing code.
4. Do not expand into MCP, research tools, orders, payments, or promotion until she asks. Those were parked on purpose.
5. Do not commit or push unless she asks.

## First session on the server

She must already have MongoDB with the product catalog, Ollama running, and `qwen3:8b` pulled. `ollama serve` fails with "address already in use" when the Ollama app is already running. That is fine.

From the repo root:

```bash
export RUVISA_LLM_PROVIDER=ollama
PYTHONPATH=. .venv/bin/python evals/agent/seed_eval_user.py
PYTHONPATH=. .venv/bin/python evals/agent/verify_setup.py
PYTHONPATH=. .venv/bin/python evals/agent/run_one.py --id Q1
```

Do not paste shell comments onto the same line. `run_one.py --id Q1  # recommend` makes argparse fail.

The run writes `evals/agent/results/traces/<id>_<time>.json`. Read it in this order: `tools_used`, the `tool` step (real data), the final answer, then `grades`.

If `run_one.py` raises `httpx.ConnectError`, Ollama is not reachable at `http://localhost:11434`. Check with `curl http://localhost:11434/api/tags`.

After Q1 makes sense, she should do Q3, then Q6, then write the Anua Q7 herself. When a grade fails, decide together whether the task, the prompt, the tool, or the grader is wrong.

## First message she can paste into the new chat

Read `evals/agent/SSH_CONTEXT.md` and guide me. I want to learn the in-app agent eval myself. Start by checking that Mongo and Ollama work, then help me run Q1 and read the trace. Do not write the tasks for me unless I ask.
