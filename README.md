# aimm-anthropic

Anthropic's Claude for [AI Marketplace Monitor](https://github.com/BoPeng/ai-marketplace-monitor)
(aimm).

aimm searches marketplaces for the items you describe and has an AI rate each listing it
finds. This plugin lets Claude do the rating, through Anthropic's Messages API.

## Install

```bash
pip install aimm-anthropic
```

## Set up

Set your Anthropic API key as `ANTHROPIC_API_KEY`, and add a section:

```toml
[ai.anthropic]
# api_key = "${ANTHROPIC_API_KEY}"
model = "claude-sonnet-5-5"
```

A section of another name chooses Anthropic with `provider = "anthropic"`.

Requests go to `ANTHROPIC_BASE_URL` if it is set, else to Anthropic. A section can send them
elsewhere (a proxy, say) with `base_url`; it then sets its own `api_key`, so that the key in
the environment never goes to another server.

## Options

Besides the options of every `[ai.*]` section (`model`, `api_key`, `base_url`, `timeout`,
`max_retries`, `rate_limit`, `use_images`):

- `effort`: how much the model thinks before it answers: `low` (the default, enough to rate a
  listing), `medium`, `high`, `xhigh` or `max`. Set it to `""` for a model without effort,
  such as Claude Haiku 4.5.
- `max_tokens`: the longest answer in tokens, thinking included; 4096 by default.

aimm sends the listing's photo, shrunk to at most 400 pixels a side to keep its cost low.

## In the configure chat

With [aimm-configure](https://github.com/BoPeng/aimm-configure) installed, the chat's AI can
call `anthropic.list_models`: the models your key may use, with the `effort` levels each
takes and whether it takes images. It only reads, and fails if Anthropic refuses the key.

## Development

```bash
uv venv .venv
uv pip install -p .venv/bin/python --no-sources -e ../aimm -e . pytest pytest-asyncio mypy
.venv/bin/python -m pytest
```

The tests use no network: they fake the `anthropic` package's client.

## License

AGPL-3.0-or-later.
