"""Registry for callable tools used by agents."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import inspect
import re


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
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
            raise ValueError("Tool names must start with a letter and contain only letters, digits, or underscores")
        if not callable(tool):
            raise TypeError("tool must be callable")
        self._tools[name] = tool

    def execute(self, name: str, parameters: Mapping[str, object]) -> ToolResult:
        """Execute a named tool and return its outcome."""
        if name not in self._tools:
            return ToolResult(False, error=f"Unknown tool: {name}")
        if not isinstance(parameters, Mapping):
            return ToolResult(False, error="Tool parameters must be a mapping")
        try:
            signature = inspect.signature(self._tools[name])
            signature.bind(**dict(parameters))
            output = self._tools[name](**dict(parameters))
            return ToolResult(True, output=output)
        except TypeError as exc:
            return ToolResult(False, error=f"Invalid tool arguments: {exc}")
        except Exception as exc:
            return ToolResult(False, error=f"Tool execution failed: {exc}")
