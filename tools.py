"""Registry for callable tools used by agents."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass


@dataclass
class ToolResult:
    """Structured success or error returned by a tool execution."""

    success: bool
    output: object = None
    error: str | None = None


class ToolRegistry:
    """Store callable tools by name and execute them with named arguments."""

    def __init__(self) -> None:
        self._tools: dict[str, Callable[..., object]] = {}

    def register(self, name: str, tool: Callable[..., object]) -> None:
        """Register a callable under a tool name."""
        # TODO: Validate the name and register the callable.
        raise NotImplementedError

    def execute(self, name: str, parameters: Mapping[str, object]) -> ToolResult:
        """Execute a named tool and return its outcome."""
        # TODO: Resolve the tool, validate parameters, and return an outcome
        # for a successful call or a lookup, validation, or execution error.
        raise NotImplementedError
