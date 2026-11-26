"""Ingest the Harborline sample and run the 14 check questions."""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

load_dotenv(dotenv_path=".env")
os.environ["ADMIN_DB_USER"] = "postgres"
os.environ["ADMIN_DB_PASSWORD"] = os.environ.get("POSTGRES_PASSWORD", "")
os.environ["MONGO_URI"] = "mongodb://127.0.0.1:27017"

from main_pipeline import AIQuerySystem

ROOT = Path("sample_data")
EMAIL = "harbor.check@example.com"
SESSION = "harbor-check-session"
FILES = [
    "harbor_customers.csv",
    "harbor_shipments.csv",
    "harbor_employees.csv",
    "harbor_sla_policy.md",
    "harbor_claims_handbook.txt",
    "harbor_incident_sh104.txt",
]
DOCS = [
    "harbor_sla_policy.md",
    "harbor_claims_handbook.txt",
    "harbor_incident_sh104.txt",
]
CHECKS = [
    {
        "id": 1,
        "kind": "sql",
        "question": "How many customers are on the Priority plan?",
        "needles": ["3"],
    },
    {
        "id": 2,
        "kind": "sql",
        "question": "How many shipments does Northwind Market have, and what is their total freight in dollars?",
        "needles": ["4", "1430"],
    },
    {
        "id": 3,
        "kind": "sql",
        "question": "Which shipments are delayed, and what is the total freight of those delayed shipments?",
        "needles": ["sh-104", "sh-108", "sh-114", "1690"],
    },
    {
        "id": 4,
        "kind": "sql",
        "question": "How many shipments were cancelled?",
        "needles": ["2"],
    },
    {
        "id": 5,
        "kind": "sql",
        "question": "Who is the account manager for Solace Hotels, and which city is that employee based in?",
        "needles": ["omar hale", "portland"],
    },
    {
        "id": 6,
        "kind": "sql",
        "question": "What is the heaviest shipment, and which customer does it belong to?",
        "needles": ["sh-104", "northwind"],
    },
    {
        "id": 7,
        "kind": "rag",
        "question": "How many business days does Harborline promise for a Priority shipment and for a Standard shipment?",
        "needles": ["3", "6"],
    },
    {
        "id": 8,
        "kind": "rag",
        "question": "What refund does a customer get if a shipment is cancelled before pickup?",
        "needles": ["full"],
    },
    {
        "id": 9,
        "kind": "rag",
        "question": "Who must approve a claim above 500 dollars?",
        "needles": ["priya"],
    },
    {
        "id": 10,
        "kind": "rag",
        "question": "Why was shipment SH-104 delayed, and how many extra days did the freight sit?",
        "needles": ["snow", "two"],
    },
    {
        "id": 11,
        "kind": "both",
        "question": "Which delayed shipments belong to Priority customers, and what automatic credit does the policy give a late Priority shipment?",
        "needles": ["sh-104", "sh-108", "sh-114", "15"],
    },
    {
        "id": 12,
        "kind": "both",
        "question": "Northwind Market's shipment SH-104 is delayed. What credit did the incident note already approve, and who should tell the customer?",
        "needles": ["133.50", "maya"],
    },
    {
        "id": 13,
        "kind": "both",
        "question": "How many cancelled shipments are in the warehouse, and what does the claims handbook say about a cancellation before pickup?",
        "needles": ["2", "full"],
    },
    {
        "id": 14,
        "kind": "both",
        "question": "Which employee signs dangerous-goods forms for freight that starts in Denver, and how many Harborline employees are based in Denver?",
        "needles": ["jonah", "2"],
    },
]


class HarborCheck(AIQuerySystem):
    def _load_config(self, config_path):
        config = super()._load_config(config_path)
        config["chroma_persist_dir"] = "./data/chroma_harbor_check"
        return config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default="", help="Comma-separated question ids to run")
    parser.add_argument("--skip-upload", action="store_true")
    args = parser.parse_args()
    selected = {int(part) for part in args.questions.split(",") if part.strip()}

    system = HarborCheck(load_sample_schemas=False)
    system.cache = None
    system.router.model = "openai/gpt-oss-120b"
    system.sql_engine.planner_model = "openai/gpt-oss-120b"
    system.sql_engine.coder_model = "openai/gpt-oss-120b"
    system.sql_engine.validator_model = "openai/gpt-oss-20b"
    system.storyteller.model = "openai/gpt-oss-120b"

    uploads = []
    for name in FILES:
        if args.skip_upload:
            break
        result = system.upload_file(
            str(ROOT / name),
            original_file_name=name,
            user_email=EMAIL,
            session_id=SESSION,
        )
        uploads.append({
            "file": name,
            "success": result.get("success"),
            "message": result.get("message"),
            "table": result.get("table_name"),
            "rows": result.get("row_count"),
            "db_written": result.get("db_written"),
            "chunks": result.get("chunk_count"),
        })
        print(f"upload {name} success={result.get('success')} {result.get('message')}", flush=True)

    report = []
    for item in CHECKS:
        if selected and item["id"] not in selected:
            continue
        response = system.run_pipeline(
            user_query=item["question"],
            context_filter={"session_id": {"$in": [SESSION]}},
            authorized_docs=DOCS,
            user_email=EMAIL,
        )
        lineage = response.lineage
        answer = response.answer or ""
        folded = answer.lower()
        missing = [needle for needle in item["needles"] if needle not in folded]
        record = {
            "id": item["id"],
            "kind": item["kind"],
            "question": item["question"],
            "route": lineage.route,
            "passed": not missing,
            "missing": missing,
            "sql": lineage.sql_run,
            "error": response.execution_error,
            "answer": answer,
        }
        report.append(record)
        print(
            f"q{item['id']:02d} route={lineage.route} passed={record['passed']} missing={missing}",
            flush=True,
        )

    out = Path("data/harbor_check.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"uploads": uploads, "checks": report}, indent=2), encoding="utf-8")
    passed = sum(1 for row in report if row["passed"])
    print(f"passed {passed}/{len(report)} wrote {out}", flush=True)


if __name__ == "__main__":
    main()
