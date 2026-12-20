"""Poseidon (x^5, t=5, 8 full + 60 partial rounds) over the BLS12-381 scalar field, parameters from the
reference Grain LFSR. Run directly to check it against the published test vector in vectors.txt."""
P = 0x73eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001
T, RF, RP, N = 5, 8, 60, 255


def _params():
    bits = [int(b) for b in f"{1:02b}{0:04b}{N:012b}{T:012b}{RF:010b}{RP:010b}" + "1" * 30]

    def raw():
        b = bits[62] ^ bits[51] ^ bits[38] ^ bits[23] ^ bits[13] ^ bits[0]
        bits.pop(0); bits.append(b)
        return b
    for _ in range(160):
        raw()

    def out():
        while True:
            a, b = raw(), raw()
            if a:
                return b
    num = lambda: int("".join(str(out()) for _ in range(N)), 2)
    rc = []
    while len(rc) < (RF + RP) * T:
        v = num()
        if v < P:
            rc.append(v)
    while True:
        xs = [num() % P for _ in range(2 * T)]
        if len(set(xs)) == 2 * T and all((x + y) % P for x in xs[:T] for y in xs[T:]):
            break
    return rc, [[pow(x + y, -1, P) for y in xs[T:]] for x in xs[:T]]


RC, MDS = _params()


def permute(s):
    s = list(s)
    for r in range(RF + RP):
        s = [(v + RC[r * T + i]) % P for i, v in enumerate(s)]
        full = r < RF // 2 or r >= RF // 2 + RP
        s = [pow(v, 5, P) if full or i == 0 else v for i, v in enumerate(s)]
        s = [sum(m * v for m, v in zip(row, s)) % P for row in MDS]
    return s


def hash4(xs):
    """fixed-length hash of four field elements: the capacity slot starts at 0"""
    return permute([0] + list(xs))[1]


if __name__ == "__main__":
    import re
    t = open("vectors.txt").read()
    sec = t[t.index("poseidonperm_x5_255_5"):]
    hx = [int(h, 16) for h in re.findall(r"0x[0-9a-fA-F]{40,}", sec)][:10]
    assert permute(hx[:5]) == hx[5:], "does not match the published vector"
    print("Poseidon matches the published test vector")
