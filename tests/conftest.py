"""Fixtures for all tests: no key or server from the environment, and a fake anthropic client.

aimm keeps nothing global: answers are cached only in a store the test gives.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Callable, Dict, List

import anthropic
import pytest

KEY = "sk-ant-test-" + "a1" * 24


def message(
    text: str = "Rating 4: Good match.", stop_reason: str = "end_turn", **usage: int
) -> Any:
    """What ``messages.create`` returns: a thinking block, then the answer."""
    return SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
        stop_reason=stop_reason,
        usage=SimpleNamespace(**usage) if usage else None,
    )


class FakeAnthropic:
    """``anthropic.Anthropic``: records how it was made and each request; answers from a list.

    An answer is a message or an exception to raise; then ``reply(request)``.
    """

    reply: Callable[[Dict[str, Any]], Any] = staticmethod(lambda request: message())

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.requests: List[Dict[str, Any]] = []
        self.answers: List[Any] = []
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        answer = self.answers.pop(0) if self.answers else type(self).reply(kwargs)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture(autouse=True)
def environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests set ANTHROPIC_API_KEY and ANTHROPIC_BASE_URL themselves."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)


@pytest.fixture(autouse=True)
def clients(monkeypatch: pytest.MonkeyPatch) -> List[FakeAnthropic]:
    """The clients the backends make, in order; none reaches the network."""
    made: List[FakeAnthropic] = []

    class Client(FakeAnthropic):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            made.append(self)

    monkeypatch.setattr(anthropic, "Anthropic", Client)
    return made


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """A photo download a test did not fake fails."""
    import requests  # type: ignore

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("tests must not use the network")

    monkeypatch.setattr(requests, "get", refuse)
