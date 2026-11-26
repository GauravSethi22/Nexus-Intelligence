"""
Layer 4: Multi-Agent SQL Engine
Three specialized agents: planner -> coder -> validator
FIX: LangGraph API updated - END imported from langgraph.graph correctly
FIX: create_sql_graph instantiates engine once, not per node call
FIX: sqlglot parse handles errors gracefully
"""

import json
import re
from typing import Dict, Any, List, Optional, TypedDict
from enum import Enum
from dataclasses import dataclass
from langgraph.graph import StateGraph, END
from layers.groq_client import GroqClient, GROQ_MODELS
import sqlglot
import os


class SQLState(TypedDict):
    user_query: str
    schema_context: str
    doc_context: str
    plan: str
    sql_query: str
    is_valid: bool
    validation_errors: List[str]
    tables_used: List[str]
    parameterized_query: str
    params: List[Any]


class AgentType(str, Enum):
    PLANNER = "planner"
    CODER = "coder"
    VALIDATOR = "validator"


@dataclass
class SQLResult:
    success: bool
    query: str
    parameterized_query: str
    params: List[Any]
    plan: str
    tables_used: List[str]
    validation_errors: List[str]
    message: str


DANGEROUS_KEYWORDS = ["DROP", "DELETE", "INSERT", "UPDATE", "ALTER", "TRUNCATE", "CREATE", "GRANT", "REVOKE"]

SEMANTIC_RULES = """
Business definitions. Apply these exactly. Do not invent a different formula.
- GMV is order_items.quantity * order_items.unit_price. Never use products.unit_price for GMV or revenue.
- Delivered sales, revenue, and customer spending mean GMV for orders whose order_status is Delivered.
- Do not treat Cancelled, Returned, or Processing orders as revenue or delivered sales.
- Collected payments are payments.amount where payment_status is Paid. Revenue and collected payments are different. Never answer a revenue question with payment amounts.
- Net revenue after excluding cancelled and returned orders is GMV for every status except Cancelled and Returned.
- Average order value is delivered sales divided by the number of delivered orders.
- Cancellation rate is the number of Cancelled orders divided by the number of orders.
- The customers who contribute to the top 20% of delivered sales are a cumulative group: rank customers by delivered sales descending, walk down the list, and stop once the running total reaches 20% of all delivered sales. Include the customer who crosses that line.
"""

PLANNER_PROMPT = """Database expert. You will receive a user question, a database schema, and relevant text extracted from Documents (Document Context).

CRITICAL INSTRUCTIONS:
1. NO GUESSING: Read the Document Context carefully to find the exact thresholds, numbers, or rules needed (e.g., if the policy says 75%, you MUST use 75%). Do NOT assume or invent standard thresholds like 80%.
2. Write a SHORT numbered plan (3 steps max) for the SQL query.
3. IGNORE any part of the question asking to summarize the document. Focus ONLY on data extraction.

Question: {user_query}
Document Context: {doc_context}
Definitions: {definitions}
Schema: {schema_context}
Plan:"""

CODER_PROMPT = """SQL expert. Write ONE complete raw PostgreSQL query only. No explanation, no markdown.
Use ONLY real tables and columns that appear in Schema. WITH clauses are allowed; their names are not tables.
Finish the statement. Do not stop in the middle of the query.

COLUMN RULES:
- Never select an id column unless the question asks for an id. Never select email unless the question asks for an email.
- Include the name and the measure the question is about. A category question about products returns name and price. A stock or inventory question returns name and inventory_count. A customer question returns the customer name, plus a total only when the question asks for a total, count, or how many.
- "List each" returns one raw row per record, with no GROUP BY and no SUM.
- If the document describes an order's worth or value, sum quantity * unit_price for each order, group by the order, and filter with HAVING. Do not test a single line, and do not group by product.
- If the question uses a label that is not a column, filter with the condition in the document. A registration or signup date uses the signup or registration column. Before a date means strictly earlier than that date. Do not swap in another column, such as a segment, when the document does not.
- Use the amount or date in the passage that answers the question. "Or more" means >=. Do not substitute a different round number, and do not add a status filter the document does not state.
- A question that asks which orders includes order_id.
- Use INNER JOIN. Do not keep customers or products that have no matching rows unless the question asks for ones with none.

CRITICAL INSTRUCTION: Apply the exact thresholds and variables found in the Document Context. Do NOT use default industry values. If the document says 75, use 75.

Question: {user_query}
Document Context: {doc_context}
Definitions: {definitions}
Plan: {plan}
Schema: {schema_context}
SQL:"""

class MultiAgentSQLEngine:
    def __init__(
        self,
        planner_model: str = None,
        coder_model: str = None,
        validator_model: str = None,
        temperature: float = 0.0,
        max_retries: int = 2,
        api_key: str = None
    ):
        self.planner_model = planner_model or GROQ_MODELS["powerful"]
        self.coder_model = coder_model or GROQ_MODELS["powerful"]
        self.validator_model = validator_model or GROQ_MODELS["fast"]
        self.temperature = temperature
        self.max_retries = max_retries
        self.client = GroqClient(api_key=api_key)

    def _call_llm(self, model: str, prompt: str, system_message: str = None, max_tokens: int = 512) -> str:
        messages = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": prompt})
        response = self.client.chat_completions_create(
            model=model, messages=messages, temperature=self.temperature, max_tokens=max_tokens
        )
        return response["choices"][0]["message"]["content"]

    def _definitions(self, user_query: str, schema_context: str) -> str:
        schema = (schema_context or "").lower()
        # These rules mention ecommerce columns. Applying them to another warehouse
        # makes the model filter on statuses that are not in that schema.
        if "order_items" not in schema and "payment_status" not in schema:
            return (
                "Use only tables and columns in the schema. "
                "Do not filter on Delivered, payments, or GMV unless those columns are in the schema. "
                "A total spent by each customer is the customer name and the sum of every order, with no status filter."
            )
        if re.search(
            r"\b(revenue|delivered sales|spending|spent|gmv|average order|cancellation|collected payment)\b",
            user_query or "",
            re.IGNORECASE,
        ):
            return SEMANTIC_RULES
        return (
            "Use the schema and the document. "
            "If the question uses a label that is not a column, apply the condition written in the document. "
            "A registration or signup date filters the signup or registration column, and before a date means strictly earlier. "
            "Do not replace that condition with another column, such as a segment, when the document does not use it. "
            "If the document gives a minimum order value, sum quantity * unit_price for each order, group by the order, and compare that sum with HAVING. "
            "Use the amount or date in the passage that answers the question. "
            "Do not filter order_status unless the question or the document names a status."
        )

    def planner_node(self, state: SQLState) -> SQLState:
        prompt = PLANNER_PROMPT.format(
            user_query=state["user_query"],
            schema_context=state["schema_context"],
            doc_context=state["doc_context"],
            definitions=self._definitions(state["user_query"], state["schema_context"]),
        )
        plan = self._call_llm(self.planner_model, prompt)
        return {**state, "plan": plan}

    def coder_node(self, state: SQLState) -> SQLState:
        prompt = CODER_PROMPT.format(
            user_query=state["user_query"],
            plan=state["plan"],
            schema_context=state["schema_context"],
            doc_context=state["doc_context"],
            definitions=self._definitions(state["user_query"], state["schema_context"]),
        )
        sql = self._call_llm(self.coder_model, prompt, max_tokens=900)
        # FIX: Strip markdown code blocks reliably
        sql = re.sub(r'```(?:sql)?', '', sql, flags=re.IGNORECASE).strip()
        sql = sql.strip('`').strip()
        return {**state, "sql_query": sql}

    def validator_node(self, state: SQLState) -> SQLState:
        errors = []
        tables_used = []

        # Check for dangerous keywords
        sql_upper = state["sql_query"].upper()
        for keyword in DANGEROUS_KEYWORDS:
            if re.search(r'\b' + keyword + r'\b', sql_upper):
                errors.append(f"Dangerous keyword found: {keyword}")

        # FIX: Wrap sqlglot parse in try/except with fallback
        try:
            parsed = sqlglot.parse_one(state["sql_query"], dialect="postgres")
            cte_names = set()
            if parsed:
                for cte in parsed.find_all(sqlglot.exp.CTE):
                    cte_name = (cte.alias_or_name or "").lower()
                    if cte_name:
                        cte_names.add(cte_name)
                tables_used = []
                for table in parsed.find_all(sqlglot.exp.Table):
                    table_name = table.name
                    if not table_name or table_name.lower() in cte_names:
                        continue
                    tables_used.append(table_name)

            allowed_tables = set(
                t.lower()
                for t in re.findall(r"Table:\s*([A-Za-z_][A-Za-z0-9_]*)", state["schema_context"] or "")
            )
            if allowed_tables and tables_used:
                for used in tables_used:
                    if used and used.lower() not in allowed_tables:
                        errors.append(
                            f"Unknown table referenced: {used}. Allowed tables: {sorted(allowed_tables)}"
                        )
        except Exception as e:
            # Don't block on parse errors - just log them
            errors.append(f"SQL syntax warning: {str(e)}")

        is_valid = len(errors) == 0
        return {
            **state,
            "is_valid": is_valid,
            "validation_errors": errors,
            "tables_used": tables_used,
            "parameterized_query": state["sql_query"],
            "params": []
        }

    def execute(self, user_query: str, schema_context: str, doc_context: str = "") -> SQLResult:
        state: SQLState = {
            "user_query": user_query,
            "schema_context": schema_context,
            "doc_context": doc_context,
            "plan": "",
            "sql_query": "",
            "is_valid": False,
            "validation_errors": [],
            "tables_used": [],
            "parameterized_query": "",
            "params": []
        }
        MAX_SCHEMA_CHARS = 6000
        if len(schema_context) > MAX_SCHEMA_CHARS:
            schema_context = schema_context[:MAX_SCHEMA_CHARS] + "\n... (truncated)"
        state["schema_context"] = schema_context

        state = self.planner_node(state) if len(user_query) > 400 else {
            **state,
            "plan": "Select only the requested columns and answer the question with one SELECT.",
        }

        for attempt in range(self.max_retries):
            state = self.coder_node(state)
            state = self.validator_node(state)
            if state["is_valid"]:
                break
            if any("Dangerous keyword" in err for err in state["validation_errors"]):
                break
            if attempt < self.max_retries - 1:
                state["schema_context"] += f"\n\nPrevious errors: {state['validation_errors']}. Fix the SQL."

        return SQLResult(
            success=state["is_valid"],
            query=state["sql_query"],
            parameterized_query=state["parameterized_query"],
            params=state["params"],
            plan=state["plan"],
            tables_used=state["tables_used"],
            validation_errors=state["validation_errors"],
            message="Query validated successfully" if state["is_valid"] else "Validation failed"
        )


def create_sql_graph():
    """
    FIX: Engine is instantiated once at graph creation, not per node call.
    """
    engine = MultiAgentSQLEngine()

    def planner_node(state: SQLState) -> SQLState:
        return engine.planner_node(state)

    def coder_node(state: SQLState) -> SQLState:
        return engine.coder_node(state)

    def validator_node(state: SQLState) -> SQLState:
        return engine.validator_node(state)

    def should_retry(state: SQLState) -> str:
        return END if state["is_valid"] else "coder"

    workflow = StateGraph(SQLState)
    workflow.add_node("planner", planner_node)
    workflow.add_node("coder", coder_node)
    workflow.add_node("validator", validator_node)
    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "coder")
    workflow.add_edge("coder", "validator")
    workflow.add_conditional_edges("validator", should_retry, {END: END, "coder": "coder"})
    return workflow.compile()


def create_sql_engine(config: Dict[str, Any]) -> MultiAgentSQLEngine:
    sql_config = config.get("multi_agent_sql", {})
    return MultiAgentSQLEngine(
        planner_model=sql_config.get("planner_model", GROQ_MODELS["powerful"]),
        coder_model=sql_config.get("coder_model", GROQ_MODELS["powerful"]),
        validator_model=sql_config.get("validator_model", GROQ_MODELS["fast"]),
        temperature=sql_config.get("temperature", 0.0),
        max_retries=sql_config.get("max_retries", 3)
    )
