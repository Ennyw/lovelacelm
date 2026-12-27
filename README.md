# LovelaceLM

[![CI](https://github.com/Ennyw/lovelacelm/actions/workflows/ci.yml/badge.svg)](https://github.com/Ennyw/lovelacelm/actions/workflows/ci.yml) [![MIT licence](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE) ![Network: Cardano Preprod](https://img.shields.io/badge/network-Cardano%20Preprod-0033ad.svg)

Language models whose every word is checked by Cardano. Two versions:

- **[LovelaceLM ZK](zk/)** (new): 1.6 million weights, trained on children's stories. The weights are published on-chain; the model runs off-chain, and every 14 words come with a zero-knowledge proof that a Plutus contract verifies on-chain before they join the story.
- **LovelaceLM** (the original): about 30k weights, trained on Shakespeare. Weights **and** inference run on-chain, every multiplication, with no proof shortcut. One token per transaction.

[![Watch the film](media/zk-film.jpg)](media/zk-film.mp4)

> once upon a time, there was a little dragon who loved shiny coins. he was so happy, he would sit on a bush and drink milk from the sunset. one day, he decided to send the bubble to the ground. the bush was so strong that it could get rid of fights. the bull wanted to fill it with the paint, but the blocks were too heavy. the blocks fell down and broke.
>
> LovelaceLM ZK on Cardano Preprod, every word proven. [The transactions](zk/README.md#proof-on-preprod).

The original wrote *romeo: nor men, and come:*. The ZK version has about 100 times the weights of the letter model, because the chain checks a proof instead of redoing the maths: a step uses a quarter of one transaction's CPU budget. Both are small, and both can be re-checked by anyone: the original with [`verify`](#try-it), which re-runs the model over every step of a story, the ZK version with [`zk/check_preprod.py`](zk/README.md#check-it-yourself), which replays every word from the chain. The ZK version's keys are test-only; see [its limits](zk/README.md#honest-limits). ([The original's film](media/launch-film.mp4).)

The rest of this page is about the original. The ZK version is documented in [`zk/`](zk/).

## How it works

| | Where | What |
|---|---|---|
| Training | Off-chain | Minutes of PyTorch, then int8 weights with integer-only activations, so a contract can compute them exactly. |
| Weights | On-chain | Inline datums, each authenticated by a one-shot token and locked forever in an always-fail vault. |
| Inference | On-chain | Each step transaction spends the current state (text plus KV cache) and must produce the next one. Two Plutus V3 contracts split the forward pass: `brain` (attention) and `cop` (MLP, output layer, sampling). |

Sampling uses temperature 0.8 in exact integers, seeded by the ID of the transaction that created the state being spent. The contracts match the Python integer reference bit for bit.

## Try it

**Check the proof yourself (no setup).** Open any transaction in the table below on a Preprod explorer. The model's state, and the word it added, are in the output datum. That shows what a story says. To know that the model wrote it, re-run every step (no wallet needed):

```bash
cd driver && npm ci && node lovelace.mjs verify 33f387bc7fb559abedd76a95b9dc9531ff2ab5ebc72b4c6b03ca390241da899c
```

`read` instead of `verify` prints the story without re-checking it. For the word-piece model, use `wordpiece/driver`.

**Run it locally (5 minutes).**

```bash
git clone https://github.com/Ennyw/lovelacelm && cd lovelacelm
cd onchain_ai && aiken check -m "llm_model.{..}"     # the contracts reproduce the model exactly
cd ../driver && npm install && node lovelace.mjs emulate "romeo: " 8   # 8 steps with real script evaluation
```

**Write with a Preprod wallet.** The site in [`web/`](web/) lets anyone with a Preprod wallet (Lace, Eternl and others) press **Write the next word**. Their browser computes the same step the chain will check, their wallet signs one transaction (about 2.2 test ADA), and the word appears once a block confirms it. Anyone can also start a new story.

Run it locally:

```bash
cd web && npm install && npm run build     # builds into site/
node serve_site.mjs                        # local preview at http://127.0.0.1:48213, with the chain relay
```

`site/` is the deployable folder: static files plus [`site/api/koios.js`](site/api/koios.js), a small allow-listed relay to the free Koios API (browsers can't call Koios directly). No keys, no database, no user data.

### Open its head

![The model part-way through a line, with lines to the pieces it is looking back at, its odds for the next piece, and its neurons](media/open-its-head.png)

The site also runs the word-piece model in your browser, with the lid off. You see which earlier pieces each attention head is looking at, all 128 neurons, and the real odds of every next piece. Tap a piece it didn't choose and the story goes down that road instead. No wallet, and nothing is sent.

Press *Hear it think* and each step plays its neurons. Every neuron has its own note, louder the harder it fires, over a bass note that's firm when the model is sure and faint when it's guessing.

It uses the same integer arithmetic as the contracts. `node test_thought.mjs` in `web/` checks that, given the same random numbers, it writes the same words as the reference model.

## Proof on Preprod

| | Letter model | Word-piece model |
|---|---|---|
| Vocabulary | 39 characters | 256 word-pieces (≈2 characters each) |
| Parameters | 15,808 | ≈30,000 |
| Heaviest step, share of mainnet tx memory (version 1) | ≈47% | ≈86% |
| Deployment | 10 transactions | 14 transactions |
| Generation | 33 transactions | 33 transactions |
| Output | *romeo: nor men, and come: / will ti* | *romeo: / have me so i knowing upon quicking the earls; / take her both* |
| First and last step | [2b54606f…](https://preprod.cardanoscan.io/transaction/2b54606f05ad2a7c2eec9a925e654ee96873dbe696565ddf6a8b5826d2ea0a32), [33f387bc…](https://preprod.cardanoscan.io/transaction/33f387bc7fb559abedd76a95b9dc9531ff2ab5ebc72b4c6b03ca390241da899c) | [59e094fd…](https://preprod.cardanoscan.io/transaction/59e094fdca424699797a35c61c55613abcbe3640214b881f6a6b935bd8154c8a), [6f951708…](https://preprod.cardanoscan.io/transaction/6f951708b883e25c1a765dbffc95a39cf96fc474b957d939b1a91d091864e0f9) |

Every transaction is listed in [`runs/`](runs/). Nothing has been audited or run on mainnet.

**The contracts on Preprod are version 1, and they have holes.** A review on 26 December 2026 found ways to put a story on chain that the model did not write, and to take back ADA a story holds. The contracts in this repository are version 2, which closes them. `node lovelace.mjs cheat` runs 13 attacks against them in the emulator, and CI requires a contract to reject every one; version 1 lets 6 through. Version 2 is not deployed yet. Until it is, trust a story only after `verify`. [What was wrong and how it was fixed](FINDINGS.md#version-1-holes-and-version-2-26-dec-2026).

## What limits it

Per-transaction compute: 16.5M memory units on mainnet. Size (16 KB per tx) and script size (16 KB per contract) are manageable. Three things made it fit:

- **Each layer is one big-integer multiplication** (Kronecker substitution), so cost scales with outputs, not inputs.
- **Weights are stored as ≤1 KB byte strings**, because Plutus Data caps integers at 64 bytes.
- **Sampling skips blocks of 16 candidates**, cutting the worst case from 256 steps to 32.

Every measurement, including dead ends, is in [`FINDINGS.md`](FINDINGS.md).

## Where it can go

A block holds about 4.4× one transaction's compute, so splitting each token across 3–4 chained transactions in one block would allow a model about 4× larger at the same speed. Ouroboros Leios (CIP-164) raises network throughput rather than the per-transaction budget; more throughput means more room to spread each token over more transactions. How far that goes depends on parameters that aren't set yet.

## Known limitations

- **Grindable randomness:** whoever submits a step can try many transaction IDs to steer the next pick.
- **Locked deposits:** the vault never releases its storage deposits (about 450 test ADA per deployment), and a finished story keeps its deposit (45 test ADA) forever.
- **Trusted deployment:** whoever deploys could mint a second copy of a weight token and put different weights behind it. Anyone can check the weights on chain, but the contracts don't.
- **Fees:** about 2.2 test ADA per word-piece on Preprod.
- **Quality:** what you'd expect from 30k parameters.

## Contributing

Ideas, measurements and fixes are all welcome, especially anything that cuts the cost per step or makes room for a bigger model. Start with [`CONTRIBUTING.md`](CONTRIBUTING.md) and the issues labelled [good first issue](https://github.com/Ennyw/lovelacelm/labels/good%20first%20issue). For security problems, see [`SECURITY.md`](SECURITY.md).

## Repository

```
model/, onchain_ai/, driver/   letter model: training + integer model, Aiken contracts, Lucid driver
wordpiece/                     the same for the 256-word-piece model (plus model/bpe.py)
web/                           the wallet site: chain.js (transactions), model.js (the step in JS), tests
site/                          deployable output: built page, relay function, media, run data
runs/                          logs of every Preprod and emulator run
bench/                         early cost benchmarks
zk/                            LovelaceLM ZK: training, circuit, contract, Preprod driver
media/                         the films
FINDINGS.md                    measurements and decisions, in order
```

The live contracts are `lib/llm_model.ak` (generated by `gen_aiken_live.py`) and `validators/lovelace_live.ak` (written by hand). The other `gen_aiken_*.py`, `patch_*.py` and `lib/lovelace_*.ak` files are earlier designs kept so the measurements in `FINDINGS.md` can be reproduced.

## Reproduce

Requires Python 3.12 (PyTorch, NumPy), Node.js 20+ and Aiken v1.1.x.

```bash
cd model && python train.py && python intmodel.py && python gen_aiken_live.py   # train, quantise, generate contracts
cd ../onchain_ai && aiken check -m "llm_model.{..}" && aiken build              # exact-match tests, compile
cd ../driver && npm install
node lovelace.mjs emulate "romeo: " 32      # full run on a local emulator
node lovelace.mjs cheat "romeo: "           # 13 attacks; fails unless a contract rejects each one
node lovelace.mjs wallet                    # Preprod test wallet (fund it from the faucet)
node lovelace.mjs deploy && node lovelace.mjs start "romeo: " && node lovelace.mjs step 32
```

**What reproduces exactly.** The trained weights are committed (`model/weights.json`, `wordpiece/model/weights.json`). From them, quantisation, contract generation and `aiken build` give byte-identical contracts; CI checks this on every push. The Preprod deployments are version 1: check out commit `bc64c82` to rebuild those exact script hashes. Retraining from scratch gives a model of the same quality but different weights, because floating-point training differs slightly across machines and library versions, and new weights mean new contracts. To verify the deployed model, start from the committed weights; to make your own, retrain and deploy it.

The word-piece version works the same way inside `wordpiece/` (run `python bpe.py 256` first). For the site, `node web/test_model.mjs` checks the JavaScript step against the Python reference (`python web/golden.py` records it), and `node web/test_chain.mjs list` reads the live stories.

Test wallets live in `*/driver/wallet.secret.json`, which is git-ignored. Never send real ADA to them.

## Licence

MIT. See [`LICENSE`](LICENSE).
