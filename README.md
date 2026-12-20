# LovelaceLM

A tiny language model whose weights **and** inference live entirely on Cardano. Every token it writes is one transaction: two Plutus V3 contracts run the model's full forward pass while the network validates the transaction, and they reject any step that doesn't match what the model computes.

**It's a bad writer, and that's not the point.** It has about 16k to 30k parameters and a 1-layer transformer trained for a few minutes on Shakespeare, so it writes things like *"romeo: nor men, and come: will…"*. The point is that it runs on-chain: no oracle, no off-chain server and no proof shortcut, and anyone can re-check every token it has ever written.

## Status

| | Letter model (v1) | Word-piece model |
|---|---|---|
| Vocabulary | 39 characters | 256 word-pieces (≈2 characters each) |
| Parameters | 15,808 | ≈30,000 |
| Validation loss (nats/char, integer model) | 1.837 | 1.69 |
| Heaviest step, share of a mainnet transaction's memory | ≈38% | ≈85% |
| Contract sizes (brain / cop) | 13.4 KB / 14.6 KB | 14.6 KB / 15.3 KB |
| Emulator (real script evaluation) | ✅ 32 steps, cheat tests rejected | ✅ 32 steps at mainnet limits, cheat tests rejected |
| Preprod | ✅ deployed, 32-step generation complete | ✅ deployed; generation in progress |

Nothing has been audited. It has only been run on Preprod (Cardano's test network) and in the emulator, never on mainnet.

## Weights or inference? Both

- **Training is off-chain.** A normal PyTorch run of a few minutes. The weights are then quantised to int8 with integer-only activations, a lookup-table softmax and integer RMSNorm, so a smart contract can compute them exactly.
- **The weights are on-chain.** They're stored as inline datums (6 for v1, 10 for word-pieces). Each one is authenticated by a one-shot token and locked forever in an always-fail vault contract, so nobody can swap the model.
- **Inference is on-chain.** Each step transaction spends the current state (text so far plus an 8 KB KV cache) and must produce the next state. Two contracts split the forward pass because it doesn't fit in one script's 16 KB size limit:
  - **brain:** embedding, KV-cache update, attention and output projection. It also mints a generation token, which can only be minted from an empty-memory genesis state. That proves a text descends from this model.
  - **cop:** MLP, output layer and sampling. It checks that the claimed next token is exactly the one the model picks.

Sampling uses temperature 0.8 in exact integers. The random seed is the first 4 bytes of the ID of the transaction that created the state being spent, so anyone can recompute every pick.

The on-chain results match the Python integer reference bit for bit, in the `aiken check` tests and in full emulator runs.

## Proof on Preprod

**Letter model (v1).** Deployed in 10 transactions, then a 33-transaction generation (a start plus 32 steps). Prompt `romeo: `; the contracts wrote **"romeo: nor men, and come:\nwill ti"**.
- First step: [2b54606f…](https://preprod.cardanoscan.io/transaction/2b54606f05ad2a7c2eec9a925e654ee96873dbe696565ddf6a8b5826d2ea0a32)
- Last step: [33f387bc…](https://preprod.cardanoscan.io/transaction/33f387bc7fb559abedd76a95b9dc9531ff2ab5ebc72b4c6b03ca390241da899c)
- Every step: [`runs/letter_preprod_generate.txt`](runs/letter_preprod_generate.txt)

**Word-piece model.** Deployed in 14 transactions ([`runs/wordpiece_preprod_deploy.txt`](runs/wordpiece_preprod_deploy.txt), [`wordpiece/driver/deployment.json`](wordpiece/driver/deployment.json)), for example [the cop contract](https://preprod.cardanoscan.io/transaction/f25651b2cd3aa45e9f5c9afa1efaf99bdae04a257781d8859c80f61065fff51e). Its generation is running on Preprod now; links will be added when it completes.

A one-page visual explainer with every Preprod link is in [`explainer.html`](explainer.html). Download it and open it in a browser.

Full run logs are in [`runs/`](runs/). [`driver/deployment.json`](driver/deployment.json) lists every deployment transaction for the letter model.

## What limits it

Cardano has three limits, and only one of them matters here:

| Limit | Per transaction | Per block (~20 s) | Does it bite? |
|---|---|---|---|
| Size | 16 KB | 88 KB | Hardly. A step transaction is ≤10 KB, and the weights are read as reference inputs, not copied in. |
| Script size | 16 KB per stored contract | n/a | It forces the model into two contracts. Both fit. |
| **Compute (memory units)** | **16.5M mainnet / 17.5M Preprod** | **72M mainnet** | **Yes. This is the ceiling.** |

The main tricks that made it fit:
- **Each layer is one big-integer multiplication** (Kronecker substitution): weights and inputs are packed into 4-byte slots. Cost then scales with output neurons, while fan-in is almost free.
- **Weights are stored as ≤1 KB byte strings.** Plutus Data can't hold integers over 64 bytes, and byte-to-integer conversion costs grow quadratically with size.
- **Sampling skips whole blocks of 16 candidates.** Without it, the word-piece model's worst case (walking all 256 options) blew the budget.

See [`FINDINGS.md`](FINDINGS.md) for every measurement, including dead ends.

## Where it can go

The model is small because one transaction's compute is small, not because the idea doesn't scale. Two paths:

1. **Chain several transactions per token inside one block.** A block allows about 4.4× the compute of one transaction (72M vs 16.5M memory units). Splitting each token's forward pass across 3–4 chained transactions in the same block would allow a model about 4× larger (wider, or 2–3 layers) at the same speed of about one token per block. That costs about 4× the fees.
2. **Higher network throughput.** Ouroboros Leios is Cardano's throughput upgrade, merged as CIP-164 in January 2026 and running on a public testnet since mid-2026. It's planned for a 2026 hard fork, subject to governance, with throughput raised step by step. Leios increases how many transactions the network processes per second; it doesn't by itself raise the per-transaction script budget. For this project, more throughput means more steps per second and room to spread each token over more transactions, so larger models become practical. How much larger depends on the final parameters, which aren't set yet.

## Known weaknesses

- **Grindable randomness.** Whoever submits a step can try many transaction IDs to nudge the next pick. Fine for a demo, not fair randomness.
- **Deposits are locked forever.** The weights and contracts sit in an always-fail vault, so their storage deposits (about 450 tADA per deployment on Preprod) never come back. On mainnet that would be real ADA.
- **Fees.** On mainnet, roughly 0.75–1.6 ADA per generated token, estimated from measured execution units.
- **It's a toy model.** Its quality is roughly what you'd expect from a 1-layer, 30k-parameter model.

## Repository layout

```
model/            letter model: training, integer model, contract generator, off-chain step mirror
onchain_ai/       Aiken project for the letter model (lib/llm_model.ak is generated)
driver/           deploy / generate / cheat-test driver (Lucid Evolution + Koios, Preprod or emulator)
wordpiece/        the same three parts for the 256-word-piece model, plus model/bpe.py
bench/            early cost benchmarks (naive loops, packed layers, primitives); run from the repo root
runs/             logs of emulator and Preprod runs
FINDINGS.md       measurements and decisions, in order
```

## Reproduce

Requirements: Python 3.12 with PyTorch and NumPy, Node.js 20+, and Aiken v1.1.x.

```bash
cd model && python train.py && python intmodel.py && python gen_aiken_live.py   # train, quantise, generate contracts
cd ../onchain_ai && aiken check -m "llm_model.{..}" && aiken build              # exact-match tests + costs, compile
cd ../driver && npm install
node lovelace.mjs emulate "romeo: " 32     # full run on a local emulator (real script evaluation)
node lovelace.mjs cheat "romeo: "          # cheat attempts, all must be rejected
node lovelace.mjs wallet                   # Preprod: creates a test wallet (fund it from the faucet)
node lovelace.mjs deploy && node lovelace.mjs start "romeo: " && node lovelace.mjs step 32
```

Retraining changes the weights, so the contract hashes and outputs change too. Set `LOVELACE_PY` if your Python isn't on `PATH`. The word-piece version works the same way inside `wordpiece/`, run `python bpe.py 256` first.

The driver keeps its test wallet in `driver/wallet.secret.json`, which is git-ignored. Never send real ADA to it.
