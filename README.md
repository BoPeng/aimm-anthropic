# aimm-anthropic

Anthropic's Claude for [AI Marketplace Monitor](https://github.com/BoPeng/aimm-core)
(aimm).

aimm searches marketplaces for the items you describe and has an AI rate each listing it
finds. This plugin lets Claude do the rating, through Anthropic's Messages API. It needs an [Anthropic API key](https://console.anthropic.com), which Anthropic bills by use; to rate with a Claude subscription instead, see [aimm-ai-subscription](https://github.com/BoPeng/aimm-ai-subscription).

## Install

```bash
pip install aimm-anthropic
```

## Documentation

Setup and options: **[aimm-anthropic on the AI Marketplace Monitor documentation](https://ai-marketplace-monitor.readthedocs.io/en/latest/modular/aimm-anthropic/index.html)**.

## Development

```bash
uv venv .venv
uv pip install -p .venv/bin/python --no-sources -e ../aimm-core -e . pytest pytest-asyncio mypy
.venv/bin/python -m pytest
```

The tests use no network: they fake the `anthropic` package's client.

## License

AGPL-3.0-or-later.
