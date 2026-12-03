from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol


class StrategySpec(Protocol):
    """Minimal duck-typed compilation strategy consumed by Backends without tight coupling."""

    ort_graph_opt: str
    execution_provider: str
    execution_mode: str
    intra_op_num_threads: int
    inter_op_num_threads: int
    enable_mem_pattern: bool


@dataclass(frozen=True, slots=True)
class BackendSkip:
    """Recorded skip metadata when a hardware backend is unavailable."""

    backend: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        return {"backend": self.backend, "reason": self.reason}


@dataclass(frozen=True, slots=True)
class CompiledModel:
    """Loaded backend session and resolved I/O signatures."""

    backend: str
    session: Any
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    providers: tuple[str, ...]


class Backend(ABC):
    """Abstract runtime backend contract supporting polymorphic strategy compilation."""

    name: str
    supports_fidelity_reference: bool = False

    @abstractmethod
    def available(self) -> tuple[bool, str | None]:
        """Return (True, None) or (False, skip reason)."""

    @abstractmethod
    def compile(self, model_bytes: bytes, *, graph_opt: str) -> CompiledModel:
        """Build an executable. Must raise if available() is False."""

    def compile_strategy(self, model_bytes: bytes, strategy: StrategySpec | Any) -> CompiledModel:
        """Compile a model using a multi-dimensional Strategy object (LSP polymorphic hook)."""
        return self.compile(model_bytes, graph_opt=strategy.ort_graph_opt)

    @abstractmethod
    def infer(self, compiled: CompiledModel, feeds: dict[str, Any]) -> list[Any]:
        """Run one inference."""


class BackendRegistry:
    """Extensible registry mapping backend names to factory callables (Open-Closed Principle)."""

    def __init__(self) -> None:
        self._factories: dict[str, Callable[[], Backend]] = {}

    def register(self, name: str, factory: Callable[[], Backend]) -> None:
        """Register or replace a backend factory by lowercase identifier."""
        self._factories[name.strip().lower()] = factory

    def get(self, name: str) -> Backend:
        """Instantiate a registered backend or raise ValueError if unknown."""
        key = name.strip().lower()
        factory = self._factories.get(key)
        if factory is None:
            raise ValueError(f"unknown backend {name!r}; registered={sorted(self._factories)}")
        return factory()

    def names(self) -> tuple[str, ...]:
        """Return registered backend names in sorted order."""
        return tuple(sorted(self._factories))
