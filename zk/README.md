# LovelaceLM ZK

The same idea as LovelaceLM, with about 100 times the weights of the letter model (55 times the word-piece one). The model runs off-chain, and every 14 words it writes come with a Groth16 proof that this exact model, with these exact weights, chose them. A Plutus V3 contract checks each proof on Cardano before the words are added to the story.

| | LovelaceLM | LovelaceLM ZK |
|---|---|---|
| Weights | 15,808 (letters) to ~30,000 (word-pieces) | 1,643,776 |
| Trained on | Shakespeare, minutes | TinyStories, about an hour on a GTX 1050 Ti |
| Where the maths runs | On-chain, every multiplication | Off-chain, then proven |
| Words per transaction | 1 letter or word-piece | 14 word-pieces |
| On-chain cost per step | up to ~85% of a transaction | 25.9% of the CPU budget, 1.1% of memory (measured on Preprod) |
| Proof time | none | about 55 s per 14 words on a mid-range PC |
| Output | *romeo: nor men, and come:* | *once upon a time, there was a little dragon who loved shiny coins.* (prompt) *he was so happy, he would sit on a bush and drink milk from the sunset.* |

## How it works

**A model shaped for proofs.** In a proof, multiplying by a weight and adding are almost free; rounding, comparisons and lookups are what cost. So each of the 5 layers rounds exactly once (an RMS norm), and the rest is plain polynomials:

- a gated MLP with no activation function: `W2 (A z * B z)`
- linear attention with a fading memory per head (`S ← S - S/2^j + k vᵀ`, `out = q S`), instead of softmax over every earlier word, so each word costs the same however long the story is
- each word is picked in two steps, one of 32 groups and then one of its 32 words, so 64 scores instead of 1,024

Weights are 6-bit integers. The integer model the circuit proves scores the same as the float model it came from (held-out loss 1.658 vs 1.659 per token).

**One proof per 14 words.** The circuit (written straight to R1CS from Python, no circom) reads the last word, then checks 14 times over that the model's memory updated correctly and the next word is what the model picks with that transaction's dice. 1,017,882 constraints, just under 2^20. Its five public inputs are the words, the dice, which words were a given prompt, and Poseidon fingerprints of the model's memory before and after.

**The contract** (2.6 KB, [`aiken/validators/story.ak`](aiken/validators/story.ak)) holds the story in an inline datum: the text, how much the model has read, and the memory fingerprint. Each step must extend the text by the proven words, take the dice from the ID of the transaction that created the story output it spends, keep the story token, and carry a proof that passes against the verifying key. One story per transaction, so a story token can't escape with another story's output.

**The weights** are published once as transaction metadata (label 1764), in 83 transactions of 15 KB, about 70 test ADA in fees and nothing locked. They're constants in the circuit, so the keys only accept proofs of this model (given an honest key setup; see the limits below). Their fingerprint is blake2b-256 over the blake2b-256 of each chunk, `382227ee86fcb4a7c604179c12df580bb950b95c59ae0cb11d07325cb9c65028`. It's recorded in the contract's source as a comment for reference; nothing on-chain checks it.

## Proof on Preprod

Everything below is on Cardano Preprod, checked by the network. Full log: [`runs/zk_preprod.txt`](../runs/zk_preprod.txt).

> once upon a time, there was a little dragon who loved shiny coins. he was so happy, he would sit on a bush and drink milk from the sunset. one day, he decided to send the bubble to the ground. the bush was so strong that it could get rid of fights. the bull wanted to fill it with the paint, but the blocks were too heavy. the blocks fell down and broke. the little bug was so sad. the spider had to

The first sentence is the prompt (the first proof reads it in); the rest was written by the model, 14 word-pieces per proof. Each step transaction was accepted by the network only after the contract verified its proof.

| | Transaction |
|---|---|
| Contract (reference script) | [48f77297…](https://preprod.cardanoscan.io/transaction/48f77297d21220fc1fcdf2932b15bab06b664d85e3310bcc2a8a69dde057bf46) |
| Story start | [bbb46094…](https://preprod.cardanoscan.io/transaction/bbb46094514584c11ad1692f0c97c7513f45fe78082a90be7859ada0beb588a2) |
| Proof 1 | [14222ad7…](https://preprod.cardanoscan.io/transaction/14222ad7dc21b93663fa95f67450e39429448edfc7a4841fd64f36040177cb54) |
| Proof 2 | [4ace526a…](https://preprod.cardanoscan.io/transaction/4ace526a3aea3d9a46dba27a0463b41264ff9eb6662fd19fd186359a4baf83b1) |
| Proof 3 | [ee2bea09…](https://preprod.cardanoscan.io/transaction/ee2bea096f7fec816de3ad72fdca6e0fe576215fbab1752d60781aa56e064006) |
| Proof 4 | [78206c1b…](https://preprod.cardanoscan.io/transaction/78206c1bcac55d177fb4a2fff80d9677bd4122aea26135ce61d525495a8d4611) |
| Proof 5 | [2d3fc5f7…](https://preprod.cardanoscan.io/transaction/2d3fc5f724641b53a9a3316c6e791121fa57e3462c9c4e4d99a5ca11f542afbc) |
| Proof 6 | [b1740962…](https://preprod.cardanoscan.io/transaction/b174096265e0e1ad737317fd1c679af686efb00dcc10ac60965dceec6d89bd2d) |
| Proof 7 | [c7478495…](https://preprod.cardanoscan.io/transaction/c74784958f5a346c1a44efe198bc2aa2daec4b1f7dad86e010621e5c6b6d3087) |
| Proof 8 | [ba5d760d…](https://preprod.cardanoscan.io/transaction/ba5d760dc5bbd590489cdfe11ac973e9654dea57ffa94a9af03e7875ba3b36a5) |
| Proof 9 | [cf0fd1b1…](https://preprod.cardanoscan.io/transaction/cf0fd1b1cfc1abbf8a0313516be7619e9d7eaba8e1e2601d4376380d4a1eda50) |

- **Weights:** 83 metadata transactions (70 test ADA in fees, nothing locked), listed in the log. [`verify_weights.py`](verify_weights.py) downloads them back from the chain and checks all 1,643,776 against the model; they match.
- **Each step:** 1.0–1.2 KB and 0.44 test ADA. The heaviest step used 2,585,108,852 CPU steps (25.9% of a transaction's limit) and 184,450 memory units (1.1%), as recorded on chain. Each proof took about 54 s to make on a mid-range PC.

### Check it yourself

You don't need the proving key or a wallet, only Python and an internet connection:

```bash
cd zk && pip install numpy tokenizers
python verify_weights.py deployment.json   # downloads the 83 weight transactions; checks they equal the committed model
python check_preprod.py                    # replays every step from the chain and checks each word against the model
```

`check_preprod.py` reads each step from Preprod: that it ran this contract and the network marked it valid, the story before and after, and which transaction it spent. It then reruns the model with the dice the contract takes from that transaction's ID, and checks the new words, the read count and the memory fingerprints match what the chain stored. Its output on this run ends `ALL STEPS MATCH THE MODEL`; give it wrong dice and it reports a mismatch.

## Try it

```bash
cd zk && npm install
pip install torch numpy tokenizers
python test.py honest && python test.py cheat      # the circuit accepts the model and rejects cheats, about 20 s each
cd aiken && aiken check                             # the contract against real proofs and fake transactions
```

Making proofs needs the proving key (1.7 GB, not in the repo). `final.sh` rebuilds it, and everything after it, from the committed `quant.npz` (about 45 minutes and 11 GB of memory; it needs `work/pot20.ptau` from `node mkptau.mjs 20 work/pot20.ptau`). Your key will differ from mine, so it won't verify the Preprod proofs; it proves the same model. With a key, `node zk.mjs emulate "<prompt>"` runs the whole flow on Lucid's local emulator.

## Honest limits

- **Test-only keys.** One person (me) ran the setup, so I could forge proofs. A real deployment needs a multi-party ceremony.
- **The contract doesn't read the weights.** It trusts the verifying key to stand for them. To check, rebuild the circuit from the published weights and compare keys, which with a one-person setup still means trusting the setup.
- **The prompt isn't marked.** The datum holds one text, and the contract accepts a prompt of any length, so the last datum alone doesn't show which words were given and which the model wrote. The start transaction does; `check_preprod.py` prints it.
- **Grindable dice.** Whoever submits a step can try many transactions to steer it, as in LovelaceLM.
- **Cheats were tested, not attacked.** The circuit tests reject 14 kinds of cheat and the contract tests reject forged proofs and bad transactions, but no one has tried to break it on Preprod.
- **Not audited.** Prototype circuit and contract.
- **It's still small.** It writes like a sleepy five-year-old: fluent sentences, wandering plot.

## What limits it

Not the chain: a step uses a quarter of one transaction. The limit is the PC that makes the proofs. Key setup needs about 11 GB of memory at 2^20 constraints, and snarkjs takes about 4 s a word. More memory or a GPU prover should allow a bigger model; we haven't tried.
