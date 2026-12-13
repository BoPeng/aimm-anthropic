# aimm-anthropic

Anthropic's Claude for [AI Marketplace Monitor](https://github.com/BoPeng/aimm-core)
(aimm).

aimm searches marketplaces for the items you describe and has an AI rate each listing it
finds. This plugin lets Claude do the rating, through Anthropic's Messages API. It needs an [Anthropic API key](https://console.anthropic.com), which Anthropic bills by use; to rate with a Claude subscription instead, see [aimm-ai-subscription](https://github.com/BoPeng/aimm-ai-subscription).

## Install

```bash
pip install aimm-anthropic
```

## What it provides

- [AI service](ai.md): rate listings with Anthropic's Claude: API key setup, options, and what the configure chat can do for it
