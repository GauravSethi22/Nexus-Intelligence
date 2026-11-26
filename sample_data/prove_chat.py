"""Upload the Harborline files and ask the two deploy-check questions."""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
load_dotenv(dotenv_path=".env")

from main_pipeline import AIQuerySystem

ROOT = Path("sample_data")
EMAIL = "harbor.check@example.com"
SESSION = "deploy-proof"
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
    ("tables", "How many customers are on the Priority plan?", ["harbor_customers.csv"], ["3"]),
    ("documents", "Who must approve a claim above 500 dollars?", ["harbor_claims_handbook.txt"], ["priya"]),
]


def main() -> None:
    system = AIQuerySystem(load_sample_schemas=False)
    system.cache = None
    for name in FILES:
        result = system.upload_file(
            str(ROOT / name),
            original_file_name=name,
            user_email=EMAIL,
            session_id=SESSION,
        )
        print(
            f"upload {name} success={result.get('success')} "
            f"db_written={result.get('db_written')} {result.get('message')}",
            flush=True,
        )
        if not result.get("success"):
            raise SystemExit(1)

    for kind, question, targets, needles in CHECKS:
        response = system.run_pipeline(
            user_query=question,
            context_filter={"session_id": {"$in": [SESSION]}},
            authorized_docs=DOCS,
            target_sources=targets,
            user_email=EMAIL,
        )
        answer = response.answer or ""
        missing = [needle for needle in needles if needle not in answer.lower()]
        print(
            f"{kind} route={response.lineage.route} missing={missing} answer={answer[:240]}",
            flush=True,
        )
        if missing:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
