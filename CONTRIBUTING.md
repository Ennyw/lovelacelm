# Contributing

Thanks for your interest. LovelaceLM is a research project: small, honest and test-driven. Contributions of every size are welcome, from fixing a typo to fitting a bigger model.

## Ways to help

- **Try it and report back.** Run the emulator or the Preprod flow and open an issue with what happened.
- **Make it cheaper.** Every memory unit saved per step is room for a bigger model. See [`FINDINGS.md`](FINDINGS.md) for what has been tried.
- **Make it bigger.** Chaining several transactions per token is the main open idea (see "Where it can go" in the README).
- **Improve the tools.** The driver, the web page and the docs all have rough edges.

Issues labelled [`good first issue`](../../labels/good%20first%20issue) and [`help wanted`](../../labels/help%20wanted) are a good place to start. For anything larger, please open an issue to discuss the approach first.

## Setup

Requires Python 3.12 (NumPy; PyTorch only to retrain), Node.js 20+ and [Aiken](https://aiken-lang.org) v1.1.24.

```bash
cd onchain_ai && aiken check -m "llm_model.{..}"          # contract tests (also in wordpiece/onchain_ai)
cd web && python golden.py && node test_model.mjs          # browser step vs Python reference
cd driver && npm install && node lovelace.mjs emulate "romeo: " 4
node lovelace.mjs cheat                                    # every known attack must be rejected
```

## Rules for changes

- **Exactness is the point.** The contracts, the Python integer model and the JavaScript port must agree bit for bit. If you change one, change the others and show the tests passing.
- **Never edit generated files by hand.** `onchain_ai/lib/llm_model.ak` and `plutus.json` come from the generators in `model/` and from `aiken build`. CI checks that `plutus.json` matches the source.
- **Contract changes need an attack.** If you change a validator, add the cheat it stops to `driver/cheats.mjs`.
- **Report costs.** If a change touches on-chain code, include the before and after memory and CPU units from `aiken check`.
- **Preprod only.** Never put mainnet keys, real ADA or secrets in issues, logs or commits. Wallet files (`wallet.secret.json`) are git-ignored; keep it that way.
- **Keep it readable.** Small pull requests with a clear description get reviewed fastest.

By contributing you agree that your work is released under the [MIT licence](LICENSE).
