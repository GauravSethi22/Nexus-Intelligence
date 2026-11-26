"""Scores from Chapter 4 of the text-to-SQL design notes.

Live metrics are computed from the append-only trace log. Correctness
metrics compare a candidate result with a gold SQL result, or compare
retrieved schema with the tables and columns a gold query needs.
"""

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence


DEFAULT_TRACE_PATH = Path("./data/lineage_logs.jsonl")
DEFAULT_FEEDBACK_PATH = Path("./data/feedback_events.jsonl")


def iter_json_objects(text: str) -> Iterable[Dict[str, Any]]:
    decoder = json.JSONDecoder()
    index = 0
    length = len(text)
    while index < length:
        while index < length and text[index].isspace():
            index += 1
        if index >= length:
            break
        try:
            obj, end = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            break
        if isinstance(obj, dict):
            yield obj
        index = end


def load_json_log(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return list(iter_json_objects(path.read_text(encoding="utf-8")))


def record_feedback(trace_id: str, feedback: Optional[int], path: Path = DEFAULT_FEEDBACK_PATH) -> None:
    """Append a thumbs event. 1 is up, 0 is down."""
    if not trace_id or feedback is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    event = {
        "trace_id": trace_id,
        "feedback": int(feedback),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event) + "\n")


def latest_feedback(events: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    latest: Dict[str, int] = {}
    for event in events:
        trace_id = event.get("trace_id")
        if trace_id is not None and event.get("feedback") is not None:
            latest[str(trace_id)] = int(event["feedback"])
    return latest


def percentile(values: Sequence[float], pct: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * (pct / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[low])
    weight = rank - low
    return float(ordered[low] + (ordered[high] - ordered[low]) * weight)


def _rate(numerator: int, denominator: int) -> Optional[float]:
    if denominator <= 0:
        return None
    return numerator / denominator


def summarize_traces(
    traces: Sequence[Dict[str, Any]],
    feedback_by_id: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Live metrics. Rates are None when that slice of traffic does not exist yet."""
    feedback_by_id = feedback_by_id or {}
    latencies = [
        float(trace["execution_time_ms"])
        for trace in traces
        if trace.get("execution_time_ms") not in (None, 0, 0.0)
    ]
    sql_traces = [trace for trace in traces if trace.get("route") in ("sql", "both")]
    validated = [trace for trace in sql_traces if trace.get("sql_valid") is not None]
    executed = [trace for trace in sql_traces if trace.get("execution_success") is not None]
    attempted = [trace for trace in sql_traces if int(trace.get("sql_attempts") or 0) > 0]
    corrected = [trace for trace in attempted if int(trace.get("sql_attempts") or 0) > 1]
    false_answers = [trace for trace in sql_traces if trace.get("answered_after_sql_failure")]
    blocked = [trace for trace in traces if trace.get("read_only_blocked")]
    cache_hits = [trace for trace in traces if trace.get("cache_hit")]

    thumbs = []
    for trace in traces:
        trace_id = trace.get("trace_id")
        if trace_id in feedback_by_id:
            thumbs.append(feedback_by_id[trace_id])

    return {
        "queries": len(traces),
        "p50_latency_ms": percentile(latencies, 50),
        "p95_latency_ms": percentile(latencies, 95),
        "cache_hit_rate": _rate(len(cache_hits), len(traces)),
        "sql_validity_rate": _rate(sum(1 for trace in validated if trace.get("sql_valid")), len(validated)),
        "execution_error_rate": _rate(
            sum(1 for trace in executed if not trace.get("execution_success")),
            len(executed),
        ),
        "self_correction_rate": _rate(len(corrected), len(attempted)),
        "answered_rate": _rate(len(sql_traces) - len(false_answers), len(sql_traces)),
        "false_answer_rate": _rate(len(false_answers), len(sql_traces)),
        "read_only_block_count": len(blocked),
        "thumbs_up_rate": _rate(sum(1 for value in thumbs if value == 1), len(thumbs)),
        "thumbs_count": len(thumbs),
    }


def linking_scores(
    gold_tables: Sequence[str],
    gold_columns: Sequence[str],
    retrieved: Sequence[Dict[str, Any]],
) -> Dict[str, Optional[float]]:
    """Schema-linking recall and precision against the gold query's tables and columns.

    gold_columns are qualified names such as "orders.total_amount".
    retrieved items are {"table": name, "columns": [column names]}.
    """
    gold_table_set = {name.lower() for name in gold_tables}
    retrieved_tables = {str(item.get("table", "")).lower() for item in retrieved if item.get("table")}
    retrieved_columns = set()
    for item in retrieved:
        table = str(item.get("table", "")).lower()
        for column in item.get("columns") or []:
            retrieved_columns.add(f"{table}.{str(column).lower()}")

    gold_column_set = {name.lower() for name in gold_columns}
    table_hits = gold_table_set & retrieved_tables
    column_hits = gold_column_set & retrieved_columns
    return {
        "table_recall": _rate(len(table_hits), len(gold_table_set)),
        "column_recall": _rate(len(column_hits), len(gold_column_set)),
        "linking_precision": _rate(len(table_hits), len(retrieved_tables)),
    }


def _norm(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return f"{float(value):.4f}"
    text = str(value).strip()
    try:
        return f"{float(text):.4f}"
    except ValueError:
        return text.lower()


def execution_match(gold_rows: Sequence[Dict[str, Any]], candidate_rows: Sequence[Dict[str, Any]]) -> bool:
    """True when both queries return the same multiset of row values."""
    def signature(rows: Sequence[Dict[str, Any]]) -> List[tuple]:
        # Sort values inside a row so a renamed or reordered column still matches.
        signed = [tuple(sorted(_norm(value) for value in row.values())) for row in rows]
        return sorted(signed)

    return signature(gold_rows) == signature(candidate_rows)
