"""aiken check, with each test as a share of mainnet's per-transaction limits: units.py dir"""
import json, os, subprocess, sys
r = subprocess.run([os.environ.get("AIKEN", "aiken"), "check"], cwd=sys.argv[1], capture_output=True)
t = (r.stdout + r.stderr).decode("utf-8", "ignore")
try:
    d, _ = json.JSONDecoder().raw_decode(t[t.index("{\n"):])
    for m in d["modules"]:
        for x in m["tests"]:
            u = x["execution_units"]
            print(f"{x['status']:5}{x['title']:28} mem {u['mem']:>9,} ({u['mem']/165000:.1f}%)  cpu {u['cpu']:>13,} ({u['cpu']/1e8:.1f}%)")
except ValueError:
    print(t[-2500:])
