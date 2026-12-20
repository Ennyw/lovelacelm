#!/bin/bash
# Everything after training: integer model, checks, circuit, keys, a story of proofs, contract tests.
# Needs: python with numpy and tokenizers (plus torch to quantise from final.pt); node with npm install done; aiken (AIKEN=path);
# work/pot20.ptau from: node mkptau.mjs 20 work/pot20.ptau  (test-only: one person knows its secret)
set -e; cd "$(dirname "$0")"; export CUDA_VISIBLE_DEVICES= WORK=${WORK:-work/story}
PY=${PY:-python}; S="node --max-old-space-size=12000 node_modules/snarkjs/build/cli.cjs"; K=work
t() { echo "== $1 at $(date +%T)"; }
if [ -f final.pt ]; then t quantise; $PY intmodel.py final.pt; else echo "no final.pt: using the committed quant.npz"; fi
for p in 0 1 2 3 4 5; do $PY intmodel.py check $p 6 & done; [ -f final.pt ] && $PY floatcheck.py final.pt & wait
$PY -c "import json; a=[json.load(open(f'check{i}.json')) for i in range(6)]; print('integer loss', round(sum(x[0] for x in a)/sum(x[1] for x in a),4))"
t tests; for m in honest prompt cheat; do $PY test.py $m > t_$m.txt 2>&1 & done; wait; cat t_*.txt | cut -c1-120; ! grep -q "ACCEPTED\|Error" t_*.txt
t circuit; $PY build.py $K/final.r1cs
t setup; $S groth16 setup $K/final.r1cs $K/pot20.ptau $K/final0.zkey > /dev/null
t contribute; $S zkey contribute $K/final0.zkey $K/final.zkey -n=test -e="$(head -c 32 /dev/urandom | base64)" > /dev/null; rm $K/final0.zkey
$S zkey export verificationkey $K/final.zkey $K/final.vk.json | tail -1
t story; $PY story.py 8 "once upon a time, there was a little dragon who loved shiny coins."
t prove; node --max-old-space-size=12000 prove_story.mjs $K/final.zkey $K/final.vk.json $WORK
t contract; $PY gen_contract.py $K/final.vk.json; $PY units.py aiken
t done
