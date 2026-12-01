"""Unit tests for the grader — no Ollama, no Mongo."""
from evals.agent.grade import grade_hallucination, grade_task, grade_tool_selection


def test_tool_recall_partial():
    task = {"required_tools": ["a", "b"], "forbidden_tools": []}
    g = grade_tool_selection(["a"], task)
    assert g["tool_recall"] == 0.5
    assert g["tool_full_set"] is False


def test_forbidden_tool():
    task = {"required_tools": [], "forbidden_tools": ["track_purchase"]}
    g = grade_tool_selection(["track_purchase"], task)
    assert g["forbidden_tool_violation"] is True


def test_grade_task_passes_when_tools_match():
    task = {
        "id": "T1",
        "required_tools": ["search_products"],
        "forbidden_tools": [],
    }
    trace = {
        "tools_used": ["search_products"],
        "final_response": "Here are some options.",
        "latency_s": 1.0,
        "steps": [
            {"kind": "tool", "content_preview": "Product A Serum"},
        ],
    }
    out = grade_task(trace, task)
    assert out["passed"] is True


def test_hallucination_empty_response():
    h = grade_hallucination("No products here.")
    assert h["n_product_like_names"] == 0
    assert h["hallucination_rate"] is None