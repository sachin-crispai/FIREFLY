# Models — FIREFLY

Best models available to this project's runner/coordinator and its NEON worker pool. The coordinator
(large-context Claude) holds integrity; cheaper tiers do the bulk work (LITHIUM budget routing).
Rates are $/1M tokens (input / output), approximate — real spend is $0 on subscription. The full,
authoritative inventory lives in the UBER repo (`registry/MODELS_INVENTORY.md`) and the upcoming
**BERYLLIUM** model+hardware matrix (`813-10-MODEL-MATRIX`).

## Hosted (agent CLIs)
| Provider | Model | Role | In | Out | Notes |
|---|---|---|---|---|---|
| Anthropic | **Opus 4.8** | coordinator / hardest reasoning | $15 | $75 | large context; project integrity |
| Anthropic | **Sonnet 4.6** | day-to-day build | $3 | $15 | strong, cheaper |
| Anthropic | **Haiku 4.5** | cheap bulk / mechanical | ~$1 | ~$5 | LITHIUM low tier |
| Anthropic | **Fable 5** | deepest / long-horizon | $10 | $50 | when justified |
| OpenAI | **codex (default)** | code edits/review | ~$5 | ~$15 | ChatGPT-acct = fixed model |
| Google | **gemini-2.5-pro** | reasoning | ~$1.25 | ~$5 | LITHIUM high tier |
| Google | **gemini-2.5-flash** | cheap/fast | ~$0.075 | ~$0.30 | LITHIUM low tier; no token telemetry |

## LITHIUM routing ladders (cheapest that fits → escalate)
- **gemini:** flash → pro
- **claude:** haiku → sonnet → opus
- **codex:** default (single tier on a ChatGPT account)

## Local (future — BERYLLIUM)
~1000s of HuggingFace/open models with a per-hardware fit/cost matrix for local inference. Not yet
inventoried; see `docs/MODEL-MATRIX.md` in the UBER repo.

> Pick the **cheapest model that fits** the task within budget; escalate only when the agent signals
> it needs a stronger model. Use Opus/Fable for coordination and the hard 10%, cheaper tiers for the rest.
