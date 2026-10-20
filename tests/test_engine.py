"""Anthropic through aimm's engine: a tenant's listings rated by Claude (faked) and notified."""

from __future__ import annotations

from typing import Any, Dict, List

import pytest
from ai_marketplace_monitor.engine import Engine, EngineOptions, MemorySource
from ai_marketplace_monitor.evaluations import NOTIFIED, REJECTED, iter_evaluations
from ai_marketplace_monitor.testing import (
    DemoChannel,
    DemoMarketplace,
    MemoryStore,
    demo_listing,
    install_demo_providers,
)

from aimm_anthropic import AnthropicBackend
from tests.conftest import KEY, FakeAnthropic, message

FAST: Dict[str, Any] = {
    "poll_interval": 0,
    "notify_settle": 0.005,
    "retry_delay": 0.005,
    "idle_wait": 0.02,
}


def rate(request: Dict[str, Any]) -> Any:
    """The Trek is a great match, anything else a poor one."""
    prompt = request["messages"][0]["content"]
    return message("Rating 5: Yes." if "Trek" in prompt else "Rating 2: No.")


@pytest.mark.parametrize(
    ("name", "section"),
    [("anthropic", {}), ("claude", {"provider": "anthropic", "model": "claude-opus-5-5"})],
)
async def test_a_tenant_is_rated_through_anthropic(
    monkeypatch: pytest.MonkeyPatch,
    clients: List[FakeAnthropic],
    name: str,
    section: Dict[str, Any],
) -> None:
    install_demo_providers(monkeypatch)
    monkeypatch.setattr(FakeAnthropic, "reply", staticmethod(rate))
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    source = MemorySource(
        {
            "marketplace": {"demo": {"search_city": "houston"}},
            "ai": {name: section},
            "notification": {"phone": {"type": "demo", "demo_token": "t"}},
        }
    )
    source.set(
        "alice", {"item": {"bike": {"search_phrases": "bike"}}, "user": {"demo_chat": "alice"}}
    )
    engine = Engine(source, EngineOptions(**FAST), store=MemoryStore())
    engine.open()
    assert engine.errors == {}
    for marketplace in engine.instances(DemoMarketplace):
        found = [demo_listing("1", "Trek road bike"), demo_listing("2", "Rusty bike")]
        marketplace.results = {"bike": found}
        for listing in found:
            marketplace.details[listing.id] = demo_listing(
                listing.id, listing.title, description="Good."
            )
    await engine.start()
    await engine.drain()

    [ai] = engine.instances(AnthropicBackend)
    assert ai.config.name == name
    requests_made = [r for client in clients for r in client.requests]
    assert len(requests_made) == 2
    assert {r["model"] for r in requests_made} == {section.get("model", "claude-sonnet-5-5")}
    records = {r.id: r.stage for r in iter_evaluations(engine.tenants["alice"].store)}
    assert records == {"1": NOTIFIED, "2": REJECTED}
    assert DemoChannel.sent_to == [("alice", "Found 1 new bike from demo")]
    await engine.stop()
