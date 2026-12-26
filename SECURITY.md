# Security

LovelaceLM is unaudited research code that runs on Cardano's Preprod test network. Do not deploy it to mainnet or lock real funds with it.

If you find a way to make the contracts accept a token the model did not compute, or to take funds locked by them, please report it privately through [GitHub's private vulnerability reporting](../../security/advisories/new) rather than a public issue. Known weaknesses, such as grindable randomness, are listed in the README. The holes in version 1 of the contracts, which is what runs on Preprod, are in [`FINDINGS.md`](FINDINGS.md#version-1-holes-and-version-2-26-dec-2026).
