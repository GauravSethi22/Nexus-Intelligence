"""Scores for the live trace log and the gold text-to-SQL set."""

import json
from pathlib import Path

from evals.metrics import (
    execution_match,
    linking_scores,
    load_json_log,
    percentile,
    summarize_traces,
)
from evals.run_gold import fetch_rows, seed_sample_warehouse, connect


def test_percentile_midpoint():
    assert percentile([10, 20, 30, 40], 50) == 25
    assert percentile([100], 95) == 100
    assert percentile([], 50) is None


def test_summarize_live_metrics():
    traces = [
        {"route": "sql", "execution_time_ms": 100, "cache_hit": False, "sql_valid": True,
         "execution_success": True, "sql_attempts": 1, "trace_id": "a", "answered_after_sql_failure": False},
        {"route": "sql", "execution_time_ms": 300, "cache_hit": False, "sql_valid": True,
         "execution_success": False, "sql_attempts": 3, "trace_id": "b", "answered_after_sql_failure": True,
         "read_only_blocked": False},
        {"route": "cache", "execution_time_ms": 20, "cache_hit": True, "trace_id": "c"},
    ]
    summary = summarize_traces(traces, {"a": 1, "b": 0})
    assert summary["queries"] == 3
    assert summary["cache_hit_rate"] == 1 / 3
    assert summary["sql_validity_rate"] == 1
    assert summary["execution_error_rate"] == 0.5
    assert summary["self_correction_rate"] == 0.5
    assert summary["false_answer_rate"] == 0.5
    assert summary["thumbs_up_rate"] == 0.5
    assert summary["p50_latency_ms"] == 100


def test_linking_recall_and_precision():
    retrieved = [
        {"table": "customers", "columns": ["customer_id", "name", "region"]},
        {"table": "products", "columns": ["product_id"]},
    ]
    scores = linking_scores(
        ["customers", "orders"],
        ["customers.region", "orders.total_amount"],
        retrieved,
    )
    assert scores["table_recall"] == 0.5
    assert scores["column_recall"] == 0.5
    assert scores["linking_precision"] == 0.5


def test_execution_match_ignores_aliases_and_order():
    gold = [{"customer_count": 2}]
    candidate = [{"count": 2}]
    other = [{"count": 3}]
    assert execution_match(gold, candidate)
    assert not execution_match(gold, other)
    assert execution_match(
        [{"status": "completed", "order_count": 2}, {"status": "pending", "order_count": 1}],
        [{"n": 1, "status": "pending"}, {"n": 2, "status": "completed"}],
    )


def test_pretty_printed_log_still_loads(tmp_path: Path):
    path = tmp_path / "lineage_logs.jsonl"
    path.write_text(json.dumps({"query": "one", "route": "sql"}, indent=2) + "\n" + json.dumps({"query": "two"}) + "\n", encoding="utf-8")
    rows = load_json_log(path)
    assert [row["query"] for row in rows] == ["one", "two"]


def test_gold_sql_matches_itself_on_sample_warehouse():
    conn = connect()
    try:
        seed_sample_warehouse(conn)
        rows = fetch_rows(conn, "SELECT COUNT(*) AS customer_count FROM customers")
    finally:
        conn.close()
    assert execution_match(rows, [{"customer_count": rows[0]["customer_count"]}])
    assert int(list(rows[0].values())[0]) >= 1


def test_gold_file_has_the_expected_questions():
    questions = json.loads(Path("evals/gold_questions.json").read_text(encoding="utf-8"))
    assert len(questions) == 50
    assert all(item["gold_sql"].strip().lower().startswith("select") for item in questions)


def test_document_context_keeps_the_sentence_past_the_old_cutoff():
    from layers.layer6_storyteller import Storyteller

    handbook = (
        "Damage claims must be filed within 14 days. Priya Shah owns the claims queue. "
        "If a shipment is cancelled before pickup, the customer receives a full refund. "
        "Any single claim above 500 dollars needs written approval from Priya Shah."
    )
    assert len(handbook) > 180
    storyteller = Storyteller.__new__(Storyteller)
    formatted = storyteller._format_doc_context([
        {"content": handbook, "metadata": {"file_name": "harbor_claims_handbook.txt", "chunk_index": "0"}}
    ])
    assert "above 500 dollars" in formatted
    assert "Priya Shah" in formatted

    clipped = storyteller._clip_at_sentence(handbook, 80)
    assert clipped.endswith(".")
    assert "500" not in clipped or clipped.endswith("500.")
