"""Protocol interfaces for OrderPulse components."""

from collections.abc import AsyncIterator
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel


@runtime_checkable
class Predictor(Protocol):
    """Interface for delivery delay and SLA breach risk predictors."""

    async def predict(self, order: BaseModel) -> BaseModel:
        """Predict delivery delay and calibrated SLA breach probability."""
        ...


@runtime_checkable
class Retriever(Protocol):
    """Interface for hybrid policy document retrievers."""

    async def search(
        self,
        query: str,
        k: int = 5,
        filters: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k policy clauses matching the query."""
        ...


@runtime_checkable
class LLMClient(Protocol):
    """Interface for OpenAI-compatible or fallback LLM clients."""

    async def complete(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]] | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> Any:
        """Generate a completion or structured response."""
        ...

    def stream(
        self,
        messages: list[dict[str, str]],
    ) -> AsyncIterator[str]:
        """Stream text tokens asynchronously."""
        ...


@runtime_checkable
class ActionExecutor(Protocol):
    """Interface for executing resolution actions (Strategy pattern)."""

    async def execute(self, **kwargs: Any) -> dict[str, Any]:
        """Execute a specific resolution action and return result metadata."""
        ...
