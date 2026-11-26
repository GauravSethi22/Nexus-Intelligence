"""Score schema linking, and optionally generated SQL, against the gold set.

    python -m evals.run_gold
    python -m evals.run_gold --full --limit 3

The default run seeds the sample warehouse if those tables are empty, executes
each gold query against itself as a scorer check, and measures schema-linking
recall from the existing retriever. --full also asks the SQL engine to write
a query and scores execution accuracy against the gold result.
"""

import argparse
import json
import os
from pathlib import Path

import psycopg2
from dotenv import load_dotenv
from psycopg2.extras import RealDictCursor

from evals.metrics import execution_match, linking_scores
from layers.layer3_tag import TAGRetrieval, create_sample_schemas

load_dotenv(dotenv_path=".env")

GOLD_PATH = Path(__file__).with_name("gold_questions.json")
REPORT_PATH = Path("./data/gold_eval.json")
SEED_SQL = """
CREATE SCHEMA IF NOT EXISTS nexus_eval;
SET search_path TO nexus_eval;
CREATE TABLE IF NOT EXISTS customers (
    customer_id INTEGER PRIMARY KEY,
    name VARCHAR(255),
    email VARCHAR(255),
    region VARCHAR(100),
    created_at TIMESTAMP
);
CREATE TABLE IF NOT EXISTS orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER,
    order_date DATE,
    total_amount DECIMAL(10,2),
    status VARCHAR(50)
);
CREATE TABLE IF NOT EXISTS products (
    product_id INTEGER PRIMARY KEY,
    name VARCHAR(255),
    category VARCHAR(100),
    price DECIMAL(10,2),
    inventory_count INTEGER
);
"""
SEED_ROWS = """
INSERT INTO customers (customer_id, name, email, region, created_at) VALUES
    (1, 'Ava North', 'ava@example.com', 'North America', '2024-01-01'),
    (2, 'Ben South', 'ben@example.com', 'Europe', '2024-01-15'),
    (3, 'Cia West', 'cia@example.com', 'North America', '2024-02-01');
INSERT INTO orders (order_id, customer_id, order_date, total_amount, status) VALUES
    (1, 1, '2024-01-15', 100.00, 'completed'),
    (2, 1, '2024-02-01', 50.00, 'completed'),
    (3, 2, '2024-03-10', 80.00, 'cancelled'),
    (4, 3, '2024-04-01', 20.00, 'pending');
INSERT INTO products (product_id, name, category, price, inventory_count) VALUES
    (1, 'Headphones', 'Electronics', 49.99, 10),
    (2, 'Notebook', 'Office', 5.00, 100),
    (3, 'Camera', 'Electronics', 299.99, 4);
"""


def connect():
    return psycopg2.connect(
        host=os.getenv("DB_HOST", "127.0.0.1"),
        port=int(os.getenv("DB_PORT", "5433")),
        dbname=os.getenv("DB_NAME", "postgres"),
        user="postgres",
        password=os.getenv("POSTGRES_PASSWORD", "secret"),
        connect_timeout=5,
    )


def seed_sample_warehouse(conn) -> str:
    """Create the gold-set tables in nexus_eval. Leave every other schema alone."""
    with conn.cursor() as cursor:
        cursor.execute(SEED_SQL)
        cursor.execute("SET search_path TO nexus_eval")
        cursor.execute("SELECT COUNT(*) FROM customers")
        if cursor.fetchone()[0] == 0:
            cursor.execute(SEED_ROWS)
            conn.commit()
            return "seeded nexus_eval warehouse"
        conn.commit()
        return "nexus_eval warehouse already has rows"


def fetch_rows(conn, sql: str):
    with conn.cursor(cursor_factory=RealDictCursor) as cursor:
        cursor.execute("SET search_path TO nexus_eval")
        cursor.execute(sql)
        return [dict(row) for row in cursor.fetchall()]


def schema_context() -> str:
    return "\n\n".join(table.to_document() for table in create_sample_schemas())


def retrieved_from_tag(tag: TAGRetrieval, question: str):
    tables = tag.retrieve_schemas(question, top_k=5)
    return [
        {
            "table": table.table_name,
            "columns": [column["name"] for column in table.columns],
        }
        for table in tables
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Generate SQL and score execution accuracy")
    parser.add_argument("--limit", type=int, default=0, help="Score only the first N questions")
    parser.add_argument("--only", default="", help="Comma-separated question ids to rescore")
    parser.add_argument("--merge", action="store_true", help="Update those ids inside the existing report")
    args = parser.parse_args()

    questions = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    selected = {item.strip() for item in args.only.split(",") if item.strip()}
    if selected:
        questions = [item for item in questions if item["id"] in selected]
    elif args.limit:
        questions = questions[: args.limit]

    conn = connect()
    print(seed_sample_warehouse(conn), flush=True)
    tag = TAGRetrieval()
    tag.add_schemas(create_sample_schemas())
    engine = None
    context = ""
    if args.full:
        from layers.layer4_multi_agent_sql import MultiAgentSQLEngine
        # This key cannot call the Llama names in config, so score with a model it can.
        engine = MultiAgentSQLEngine(
            planner_model="openai/gpt-oss-120b",
            coder_model="openai/gpt-oss-120b",
            validator_model="openai/gpt-oss-20b",
        )
        context = schema_context()

    rows = []
    for item in questions:
        retrieved = retrieved_from_tag(tag, item["question"])
        scores = linking_scores(item["tables"], item["columns"], retrieved)
        record = {
            "id": item["id"],
            "question": item["question"],
            "table_recall": scores["table_recall"],
            "column_recall": scores["column_recall"],
            "linking_precision": scores["linking_precision"],
            "retrieved_tables": [entry["table"] for entry in retrieved],
        }
        line = (
            f"{item['id']} table_recall={scores['table_recall']:.2f} "
            f"column_recall={scores['column_recall']:.2f}"
        )

        if engine is not None:
            matched = False
            error = None
            generated_sql = None
            try:
                gold_rows = fetch_rows(conn, item["gold_sql"])
                result = engine.execute(item["question"], context)
                generated_sql = result.query
                if result.success and result.query:
                    matched = execution_match(gold_rows, fetch_rows(conn, result.query))
                elif result.validation_errors:
                    error = "; ".join(result.validation_errors)
            except Exception as exc:
                error = str(exc)
                line += f" execution_error={exc}"
            record.update({
                "execution_match": matched,
                "generated_sql": generated_sql,
                "error": error,
            })
            line += f" execution_match={matched}"
        rows.append(record)
        print(line, flush=True)

    if args.merge and REPORT_PATH.exists():
        previous = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        by_id = {row["id"]: row for row in previous.get("questions", [])}
        for row in rows:
            by_id[row["id"]] = row
        order = [item["id"] for item in json.loads(GOLD_PATH.read_text(encoding="utf-8"))]
        rows = [by_id[item_id] for item_id in order if item_id in by_id]

    count = len(rows) or 1
    report = {
        "n": len(rows),
        "full": bool(args.full),
        "model": "openai/gpt-oss-120b" if args.full else None,
        "table_recall": sum(row["table_recall"] or 0 for row in rows) / count,
        "column_recall": sum(row["column_recall"] or 0 for row in rows) / count,
        "linking_precision": sum(row["linking_precision"] or 0 for row in rows) / count,
        "questions": rows,
    }
    if args.full:
        report["execution_accuracy"] = sum(1 for row in rows if row.get("execution_match")) / count
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"schema_linking table_recall={report['table_recall']:.2f} "
        f"column_recall={report['column_recall']:.2f} "
        f"precision={report['linking_precision']:.2f} n={report['n']}",
        flush=True,
    )
    if args.full:
        print(f"execution_accuracy={report['execution_accuracy']:.2f} n={report['n']}", flush=True)
    print(f"wrote {REPORT_PATH}", flush=True)
    conn.close()


if __name__ == "__main__":
    main()
