// Every way we know to make the contracts accept something the model did not write, or give up funds they hold.
// Shared by both drivers (`node lovelace.mjs cheat`). Each attack is a complete transaction, or a chain of them, on
// the local emulator. It counts as rejected only if a contract refused it: any other error fails the run, so a
// broken test can't pass as a rejected cheat.
//
// h is the driver's toolbox: { lucid, s, refs, ada, prompt, Data, Constr, scriptFrom, hashOf, addressOf, unitOf,
//   brainDatum, readBrain, genesis, nextBrain, start, step, submit, wrongToken }

// a contract refusing a transaction, as Lucid reports it from its local script evaluation
const refusedByContract = (e) => /failed script execution/i.test(String(e?.message ?? e));

export async function runCheats(h) {
  const { lucid, s, refs, ada, Data } = h;
  const inline = (b) => ({ kind: "inline", value: h.brainDatum(b) });
  const holding = (lovelace) => ({ lovelace, [s.brainUnit]: 1n });
  const stories = () => lucid.utxosAtWithUnit(s.brainAddr, s.brainUnit);
  const cops = () => lucid.utxosAt(s.copAddr);
  const begin = async (prompt) => {
    const tx = await h.submit(await h.start(h.genesis(prompt)), `start ${JSON.stringify(prompt)}`);
    return (await stories()).find((u) => u.txHash === tx);
  };
  const honestNext = (u) => h.nextBrain(h.readBrain(u.datum), u.txHash);

  // a script that accepts everything, for the attacks that bring their own
  const yes = h.scriptFrom("450101002499"), yesAddr = h.addressOf(yes), yesUnit = h.unitOf(h.hashOf(yes));

  // run a story to the end of its prompt, so the next token is the model's own choice
  let story = await begin(h.prompt);
  while (h.readBrain(story.datum).pos + 1 < h.readBrain(story.datum).prompt.length / 2) {
    const [cop] = await cops(), next = honestNext(story);
    const tx = await h.submit(await h.step(cop, story, next), "read the prompt");
    story = (await stories()).find((u) => u.txHash === tx);
  }
  const [cop] = await cops(), honest = honestNext(story);
  const early = await begin(h.prompt), twin = await begin(h.prompt);
  await h.submit(await lucid.newTx().pay.ToAddressWithData(yesAddr, { kind: "inline", value: Data.void() }, { lovelace: 5n * ada }).complete(), "a script that says yes");
  const [yesUtxo] = await lucid.utxosAt(yesAddr);
  const spend = (us, cop) => lucid.newTx().collectFrom(us, Data.to(0n)).collectFrom([cop], Data.void()).readFrom(refs);
  const me = await lucid.wallet().address();

  const cheats = {
    "wrong next token": () => h.step(cop, story, h.wrongToken(h.readBrain(story.datum), honest)),
    "tampered memory": () => h.step(cop, story, { ...honest, cache: { ...honest.cache, k0: "00" + honest.cache.k0.slice(2) } }),
    "edited text": () => h.step(cop, story, { ...honest, text: Buffer.from("hacked").toString("hex") }),
    "swapped checker mid-story": () => h.step(cop, story, { ...honest, cop: h.hashOf(yes) }),
    "story deposit skimmed": () => spend([story], cop)
      .pay.ToContract(s.brainAddr, inline(honest), holding(story.assets.lovelace - 5n * ada))
      .pay.ToAddress(s.copAddr, { lovelace: cop.assets.lovelace }).complete(),
    "checker's deposit skimmed": () => spend([story], cop)
      .pay.ToContract(s.brainAddr, inline(honest), holding(story.assets.lovelace))
      .pay.ToAddress(s.copAddr, { lovelace: cop.assets.lovelace - ada }).complete(),
    "story that brings its own checker": () => h.start({ ...h.genesis(h.prompt), cop: h.hashOf(yes) }),
    "story that starts half-written": () => h.start({ ...h.genesis(h.prompt), pos: 5 }),
    "two stories in one step, one of them unchecked": () => {
      // cop used to check only the first story it found, so lie in whichever story comes second
      const [first, second] = [story, early].sort((a, b) => (a.txHash < b.txHash ? -1 : 1));
      const lie = h.wrongToken(h.readBrain(second.datum), honestNext(second));
      return lucid.newTx().collectFrom([first], Data.to(0n)).collectFrom([second], Data.to(1n)).collectFrom([cop], Data.void()).readFrom(refs)
        .pay.ToContract(s.brainAddr, inline(honestNext(first)), holding(first.assets.lovelace))
        .pay.ToContract(s.brainAddr, inline(lie), holding(second.assets.lovelace))
        .pay.ToAddress(s.copAddr, { lovelace: cop.assets.lovelace }).complete();
    },
    "twin stories merged to free a token": () => spend([early, twin], cop)
      .pay.ToContract(s.brainAddr, inline(honestNext(early)), holding(early.assets.lovelace))
      .pay.ToAddress(me, holding(5n * ada))
      .pay.ToAddress(s.copAddr, { lovelace: cop.assets.lovelace }).complete(),
    "new story started in the same step as a decoy": () => {
      // the decoy's first token is the one cop expects, and it comes first in the outputs
      const b = h.readBrain(early.datum), next = honestNext(early), lie = h.wrongToken(b, next);
      const decoy = h.genesisFrom(next.tok);
      return lucid.newTx().collectFrom([early], Data.to(1n)).collectFrom([cop], Data.void()).readFrom(refs).mintAssets({ [s.brainUnit]: 1n }, Data.to(0n))
        .pay.ToContract(s.brainAddr, inline(decoy), holding(45n * ada))
        .pay.ToContract(s.brainAddr, inline(lie), holding(early.assets.lovelace))
        .pay.ToAddress(s.copAddr, { lovelace: cop.assets.lovelace }).complete();
    },
    "look-alike token from another script": async () => {
      // cop recognises a story by its shape, so offer it a fake one that is honest while the real one lies
      const lie = h.wrongToken(h.readBrain(story.datum), honest);
      const fakeTx = await h.submit(await lucid.newTx().mintAssets({ [yesUnit]: 1n }, Data.void()).attach.MintingPolicy(yes)
        .pay.ToContract(yesAddr, { kind: "inline", value: story.datum }, { lovelace: 45n * ada, [yesUnit]: 1n }).complete(), "a look-alike story");
      const fake = (await lucid.utxosAtWithUnit(yesAddr, yesUnit)).find((u) => u.txHash === fakeTx);
      const answer = h.nextBrain(h.readBrain(fake.datum), fake.txHash);
      return spend([story], cop).collectFrom([fake], Data.void()).attach.SpendingValidator(yes)
        .pay.ToContract(s.brainAddr, inline(lie), holding(story.assets.lovelace))
        .pay.ToContract(yesAddr, inline(answer), { lovelace: fake.assets.lovelace, [yesUnit]: 1n })
        .pay.ToAddress(s.copAddr, { lovelace: cop.assets.lovelace }).complete();
    },
    "checker left out": () => lucid.newTx().collectFrom([story], Data.to(0n)).collectFrom([yesUtxo], Data.void()).attach.SpendingValidator(yes).readFrom(refs)
      .pay.ToContract(s.brainAddr, inline(h.wrongToken(h.readBrain(story.datum), honest)), holding(story.assets.lovelace)).complete(),
  };

  const problems = [];
  for (const [name, attack] of Object.entries(cheats)) {
    try { await attack(); problems.push(name); console.log(`  CHEAT ACCEPTED (bad!): ${name}`); }
    catch (e) {
      if (refusedByContract(e)) console.log(`  rejected as expected: ${name}`);
      else { problems.push(name); console.log(`  TEST BROKEN, no contract refused it: ${name}: ${String(e?.message ?? e).slice(0, 300)}`); }
      if (process.env.WHY) console.log("     ", String(e?.message ?? e).replace(/\s+/g, " ").slice(0, 400));
    }
  }
  await h.step(cop, story, honest);
  console.log("  honest step still accepted");
  if (problems.length) throw new Error(`${problems.length} of ${Object.keys(cheats).length} cheats were not rejected by a contract: ${problems.join("; ")}`);
  console.log(`  all ${Object.keys(cheats).length} cheats rejected by the contracts`);
  return story.txHash;
}
