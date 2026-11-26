""" Layer 6: Storyteller & Lineage Engine Natural language answers with full audit trail """

import json
import logging
import uuid
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict, fields
from datetime import datetime
from layers.groq_client import GroqClient, GROQ_MODELS
import os
from pathlib import Path


@dataclass
class LineageTrace:
    """Audit trail for every query execution."""
    query: str
    route: str
    sql_run: Optional[str]
    tables_used: List[str]
    schemas_retrieved: List[str]
    documents_retrieved: List[str]
    cache_hit: bool
    cache_similarity: Optional[float]
    execution_time_ms: float
    timestamp: str
    user_agent: Optional[str] = None
    trace_id: str = ""
    cache_ms: float = 0
    link_ms: float = 0
    sql_ms: float = 0
    execution_ms: float = 0
    storyteller_ms: float = 0
    sql_attempts: int = 0
    sql_valid: Optional[bool] = None
    single_read: Optional[bool] = None
    execution_success: Optional[bool] = None
    row_count: Optional[int] = None
    read_only_blocked: bool = False
    answered_after_sql_failure: bool = False
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    def to_log_line(self) -> str:
        """One compact JSON object for the append-only trace log."""
        return json.dumps(self.to_dict(), default=str)


def iter_json_objects(text: str):
    """Yield JSON values from a log that may be one object per line or pretty-printed."""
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
        yield obj
        index = end


class Storyteller:
    """
    Generates natural language answers from query results.
    Includes full lineage tracing for audit purposes.
    """

    SYSTEM_PROMPT = """You are an expert Enterprise Data Analyst and AI Storyteller.
    Your job is to provide highly readable, professional, and accurate answers based on the provided SQL Data and Document Context.

    CRITICAL FORMATTING RULES:
    1. NO GIANT HEADERS: Absolutely DO NOT use `#` (H1) or `##` (H2) markdown tags. They break the UI layout. Use `###` (H3) or simple `**Bold Text**` for section titles.
    2. CLEAN TABLES: Always format multiple database rows into a standard Markdown table. Never output raw dictionaries (e.g., studentid=1).
    3. BE CONCISE: Start directly with the answer. Skip generic filler phrases.
    4. If SQL Results are missing, do not write a SQL query. Say the tables could not be queried.

    CRITICAL ACCURACY RULES:
    1. When SQL Results contain rows, those rows are the answer. State the names and numbers from the rows. Do not replace them with a SQL script.
    2. Use the Document Context for definitions and policies. If a document gives a threshold, use that threshold. Do not swap revenue for collected payments.
    """

    FALLBACK_TEXT = "I do not have enough information in the current data to answer that."

    SECOND_PASS_SYSTEM_PROMPT = """You are Nexus Intelligence.
Use only the provided SQL Results and Document Context.
If document context exists and is relevant, provide a concise extractive answer from that context and cite source tags like (file_name#chunk_index).
Do not use external knowledge.
Only return this exact sentence if the context truly has no answer:
I do not have enough information in the current data to answer that.
"""

    USER_PROMPT = """
    ### User Question:
    {user_question}

    ### Database Schema / Structure Context:
    {schema_context}

    ### Executed SQL Query:
    {sql_query}

    ### SQL Results (Structured Data):
    {sql_results}

    ### Document Context (Unstructured Data):
    {doc_context}

    Answer the question strictly following the rules above.
    """

    def __init__(
        self,
        model: str = None,
        temperature: float = 0.3,
        max_sentences: int = 3,
        api_key: str = None,
        lineage_log_path: str = "./data/lineage_logs.jsonl"
    ):
        """
        Initialize the storyteller.

        Args:
            model: LLM model for generating answers (defaults to powerful Groq model)
            temperature: Sampling temperature
            max_sentences: Maximum sentences in answer
            api_key: Groq API key
            lineage_log_path: Path for lineage log file
        """
        self.model = model or GROQ_MODELS["powerful"]
        self.temperature = temperature
        self.max_sentences = max_sentences
        self.client = GroqClient(api_key=api_key)
        self.lineage_log_path = Path(lineage_log_path)

        # Ensure log directory exists
        self.lineage_log_path.parent.mkdir(parents=True, exist_ok=True)

        self.logger = logging.getLogger(__name__)

    def _format_sql_results(self, rows: List[Dict[str, Any]]) -> str:
        """Format SQL results for the prompt."""
        if not rows:
            return "No results found."

        display_rows = rows[:40]
        formatted = []

        for row in display_rows:
            row_str = ", ".join(f"{k}: {v}" for k, v in row.items())
            formatted.append(row_str)

        if len(rows) > len(display_rows):
            formatted.append(f"... and {len(rows) - len(display_rows)} more rows")

        return "\n".join(formatted)

    def _clip_at_sentence(self, text: str, limit: int) -> str:
        """Keep a long passage whole, and break on a sentence if it must be shortened."""
        text = (text or "").strip()
        if len(text) <= limit:
            return text
        window = text[:limit]
        cut = max(window.rfind(". "), window.rfind("? "), window.rfind("! "))
        if cut >= limit // 2:
            return window[:cut + 1].strip()
        space = window.rfind(" ")
        if space > 0:
            return window[:space].strip()
        return window

    # def _format_doc_context(self, docs: List[Dict[str, Any]]) -> str:
    #     """Format document context for the prompt."""
    #     if not docs:
    #         return "No document context available."

    #     formatted = []
    #     for i, doc in enumerate(docs[:5], 1):
    #         content = doc.get("content", "")[:500]  # Limit content
    #         formatted.append(f"[{i}] {content}")

    #     return "\n\n".join(formatted)

    def _format_doc_context(self, docs: List[Dict[str, Any]]) -> str:
        """Format document context for the prompt with source tags."""
        if not docs:
            return "No document context available."

        formatted = []
        for i, doc in enumerate(docs[:8], 1):
            content = self._clip_at_sentence(doc.get("content", ""), 4000)
            meta = doc.get("metadata", {}) or {}
            file_name = meta.get("file_name", "unknown")
            chunk_index = meta.get("chunk_index", "?")
            source_tag = f"{file_name}#{chunk_index}"
            formatted.append(f"[{i}] ({source_tag}) {content}")

        return "\n\n".join(formatted)

    def _generate_answer(
        self,
        prompt: str,
        system_message: str = None
    ) -> str:
        """Generate answer using Groq API."""
        messages = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat_completions_create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=500
        )

        return response["choices"][0]["message"]["content"]

    def _looks_like_fallback(self, answer: Optional[str]) -> bool:
        if not answer:
            return True
        text = answer.strip().lower()
        return self.FALLBACK_TEXT.lower() in text

    def _deterministic_sql_answer(self, sql_results: List[Dict[str, Any]], user_question: str = "") -> str:
        """Return a stable SQL-grounded answer when LLM fallback is triggered despite rows."""
        if not sql_results:
            return self.FALLBACK_TEXT

        sample = sql_results[0]
        cols = list(sample.keys())
        q = (user_question or "").lower()

        # Common case: one selected column (for example top IDs)
        if len(cols) == 1:
            col = cols[0]
            values = [str(r.get(col, "")) for r in sql_results[:10] if r.get(col) is not None]
            if values:
                if ("top" in q or "highest" in q) and ("people" in q or "customer" in q or "customers" in q):
                    if len(values) == 1:
                        return f"The top person is {values[0]}."
                    if len(values) == 2:
                        return f"The top people are {values[0]} and {values[1]}."
                    return f"The top {len(values)} people are {', '.join(values[:-1])}, and {values[-1]}."

                if len(values) == 1:
                    return f"Based on the query results, the top {col} is {values[0]}."
                if len(values) == 2:
                    return f"Based on the query results, the top {col} values are {values[0]} and {values[1]}."
                return f"Based on the query results, the top {col} values are {', '.join(values[:-1])}, and {values[-1]}."

        # Generic table-like summary for multi-column outputs
        lines = []
        for idx, row in enumerate(sql_results[:12], 1):
            row_txt = ", ".join(f"{k}={v}" for k, v in row.items())
            lines.append(f"{idx}. {row_txt}")

        preview = " ".join(lines)
        if len(sql_results) > 12:
            return (
                f"Based on the query results, I found {len(sql_results)} rows. "
                f"Here are the first 12: {preview}"
            )
        return f"Based on the query results, I found {len(sql_results)} rows: {preview}"

    def tell(
        self,
        user_question: str,
        sql_results: Optional[List[Dict[str, Any]]] = None,
        doc_context: Optional[List[Dict[str, Any]]] = None,
        route: str = "sql",
        schema_context: str = "",
        sql_query: str = ""
    ) -> str:
        """
        Generate a natural language answer with strict hallucination guardrails.
        """
        # Format the incoming data, providing safe fallback text if empty
        formatted_sql = self._format_sql_results(sql_results) if sql_results else "No SQL data retrieved or query failed."
        formatted_doc = self._format_doc_context(doc_context) if doc_context else "No document context retrieved."

        # Assemble the user prompt
        prompt = self.USER_PROMPT.format(
            user_question=user_question,
            schema_context=schema_context or "No schema available.",
            sql_query=sql_query or "No SQL executed.",
            sql_results=formatted_sql,
            doc_context=formatted_doc
        )

        try:
            answer = self._generate_answer(prompt=prompt, system_message=self.SYSTEM_PROMPT)
        except Exception as e:
            from layers.groq_client import QueryStopped
            if isinstance(e, QueryStopped):
                raise
            self.logger.warning(f"Answer generation failed: {e}")
            if sql_results:
                return self._deterministic_sql_answer(sql_results, user_question=user_question)
            return "The model service is busy. Wait a moment and try again."

        # If the model falls back despite having context, run a second pass optimized for extractive grounding.
        has_doc_context = bool(doc_context)
        has_sql_context = bool(sql_results)
        if self._looks_like_fallback(answer) and (has_doc_context or has_sql_context):
            try:
                answer_retry = self._generate_answer(
                    prompt=prompt,
                    system_message=self.SECOND_PASS_SYSTEM_PROMPT,
                )
                if answer_retry and answer_retry.strip():
                    answer = answer_retry
            except Exception as e:
                from layers.groq_client import QueryStopped
                if isinstance(e, QueryStopped):
                    raise
                self.logger.warning(f"Second-pass answer generation failed: {str(e)}")

        # Final safety: never show fallback when we already have SQL rows.
        if has_sql_context and self._looks_like_fallback(answer):
            return self._deterministic_sql_answer(sql_results or [], user_question=user_question)

        # A failed query must not be replaced with a SQL script from the notes.
        if not has_sql_context and self._looks_like_sql_script(answer):
            return "The tables could not be queried, so I cannot list those results."

        return answer

    def _looks_like_sql_script(self, answer: Optional[str]) -> bool:
        text = (answer or "").lower()
        return "select" in text and (" from " in text or text.strip().startswith("with"))

    def log_lineage(self, trace: LineageTrace) -> bool:
        """
        Log a lineage trace to file.

        Args:
            trace: LineageTrace object

        Returns:
            True if logged successfully
        """
        try:
            with open(self.lineage_log_path, "a", encoding="utf-8") as f:
                f.write(trace.to_log_line() + "\n")
            return True
        except Exception as e:
            self.logger.error(f"Failed to log lineage: {str(e)}")
            return False

    def get_lineage_logs(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Retrieve recent lineage logs."""
        logs = []
        if os.path.exists(self.lineage_log_path):
            try:
                with open(self.lineage_log_path, "r", encoding="utf-8") as f:
                    logs = list(iter_json_objects(f.read()))
            except Exception:
                logs = []
        return list(reversed(logs[-limit:]))

    def create_lineage(
        self,
        query: str,
        route: str,
        sql_query: Optional[str] = None,
        tables_used: Optional[List[str]] = None,
        schemas_retrieved: Optional[List[str]] = None,
        documents_retrieved: Optional[List[str]] = None,
        cache_hit: bool = False,
        cache_similarity: Optional[float] = None,
        execution_time_ms: float = 0,
        **metrics
    ) -> LineageTrace:
        """Create a lineage trace for the current query."""
        known = {item.name for item in fields(LineageTrace)}
        extra = {key: value for key, value in metrics.items() if key in known}
        extra.setdefault("trace_id", str(uuid.uuid4()))
        return LineageTrace(
            query=query,
            route=route,
            sql_run=sql_query,
            tables_used=tables_used or [],
            schemas_retrieved=schemas_retrieved or [],
            documents_retrieved=documents_retrieved or [],
            cache_hit=cache_hit,
            cache_similarity=cache_similarity,
            execution_time_ms=execution_time_ms,
            timestamp=datetime.utcnow().isoformat(),
            **extra
        )


@dataclass
class QueryResponse:
    """Complete response from the query system."""
    answer: str
    lineage: LineageTrace
    raw_results: Optional[List[Dict[str, Any]]] = None
    raw_docs: Optional[List[Dict[str, Any]]] = None
    execution_error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "answer": self.answer,
            "lineage": self.lineage.to_dict(),
            "raw_results": self.raw_results,
            "raw_docs": self.raw_docs,
            "execution_error": self.execution_error,
        }

    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=2)


# Factory function
def create_storyteller(config: Dict[str, Any]) -> Storyteller:
    """Create a Storyteller from configuration."""
    storyteller_config = config.get("storyteller", {})
    return Storyteller(
        model=storyteller_config.get("model", GROQ_MODELS["powerful"]),
        temperature=storyteller_config.get("temperature", 0.3),
        max_sentences=storyteller_config.get("max_sentences", 3),
        lineage_log_path=config.get("logging", {}).get("lineage_log_path", "./data/lineage_logs.jsonl")
    )


if __name__ == "__main__":
    # Example usage
    storyteller = Storyteller()

    # Example SQL results
    sql_results = [
        {"region": "North America", "total_revenue": 1500000, "order_count": 12500},
        {"region": "Europe", "total_revenue": 1200000, "order_count": 9800},
        {"region": "Asia Pacific", "total_revenue": 900000, "order_count": 7500}
    ]

    # Generate answer
    answer = storyteller.tell(
        user_question="Show me revenue by region",
        sql_results=sql_results,
        route="sql"
    )

    print("Storyteller Example:")
    print("-" * 50)
    print(f"Question: Show me revenue by region")
    print(f"Answer: {answer}")
    print()

    # Create and log lineage
    lineage = storyteller.create_lineage(
        query="Show me revenue by region",
        route="sql",
        sql_query="SELECT region, SUM(total_amount) FROM orders GROUP BY region",
        tables_used=["orders", "customers"],
        schemas_retrieved=["orders"],
        execution_time_ms=250
    )

    print(f"Lineage trace:")
    print(lineage.to_json())
