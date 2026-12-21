"""Tool registry / allow-list for the agent.

Only tools listed here can be executed. This keeps tool execution safe.
The agent selects tools; the router selects the model (separate responsibilities).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from google.genai import types
from pydantic import BaseModel

from app.agent.tools import (
    CalculatorArgs,
    KnowledgeLookupArgs,
    OrderLookupArgs,
    calculator,
    knowledge_lookup,
    order_lookup,
)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[..., dict[str, Any]]


def get_tool_specs(orders_db_path: str) -> dict[str, ToolSpec]:
    """Return the allow-listed tools.

    orders_db_path is passed in so the order tool can use the configured DB path.
    """

    def _order_lookup(order_id: str) -> dict[str, Any]:
        return order_lookup(order_id=order_id, db_path=orders_db_path)

    return {
        "calculator": ToolSpec(
            name="calculator",
            description="Calculate a simple math expression using + - * / and parentheses.",
            args_model=CalculatorArgs,
            handler=lambda expression: calculator(expression=expression),
        ),
        "knowledge_lookup": ToolSpec(
            name="knowledge_lookup",
            description="Look up a short fact by topic from a small local knowledge file.",
            args_model=KnowledgeLookupArgs,
            handler=lambda topic: knowledge_lookup(topic=topic),
        ),
        "order_lookup": ToolSpec(
            name="order_lookup",
            description="Look up an order by order_id (format ORD1234) from the local orders database.",
            args_model=OrderLookupArgs,
            handler=_order_lookup,
        ),
    }


def build_tool_declarations(orders_db_path: str) -> list[types.FunctionDeclaration]:
    """Build Gemini function declarations (no Python callables)."""
    specs = get_tool_specs(orders_db_path)
    declarations: list[types.FunctionDeclaration] = []
    for spec in specs.values():
        declarations.append(
            types.FunctionDeclaration(
                name=spec.name,
                description=spec.description,
                parameters_json_schema=spec.args_model.model_json_schema(),
            )
        )
    return declarations
