"""Builds runs.json for the demo site from the Preprod generation logs. Run again when a run finishes."""
import json, re, os
HERE = os.path.dirname(os.path.abspath(__file__))
def parse(path, name, blurb):
    start, steps, prev = None, [], None
    for line in open(path, encoding="utf-8"):
        m = re.search(r'start generation "(.*?)": .*/transaction/([0-9a-f]{64})', line)
        if m: start = {"prompt": json.loads('"' + m.group(1) + '"'), "tx": m.group(2)}; prev = ""; continue
        m = re.search(r'step (\d+) -> "(.*)": .*/transaction/([0-9a-f]{64})', line)
        if m:
            text = json.loads('"' + m.group(2) + '"')
            steps.append({"piece": text[len(prev):], "tx": m.group(3), "reading": start["prompt"].startswith(text)}); prev = text
    return {"name": name, "blurb": blurb, "prompt": start["prompt"], "start": start["tx"], "steps": steps}
runs = [
    parse(os.path.join(HERE, "..", "runs", "letter_preprod_generate.txt"), "Letter model", "Writes one letter per transaction. 28 letters of vocabulary, 15,808 weights."),
    parse(os.path.join(HERE, "..", "runs", "wordpiece_preprod_generate.txt"), "Word-piece model", "Writes one word-piece per transaction: about two letters each. 256 pieces of vocabulary."),
]
json.dump(runs, open(os.path.join(HERE, "runs.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for r in runs: print(r["name"], len(r["steps"]), "steps:", repr("".join(s["piece"] for s in r["steps"])))
