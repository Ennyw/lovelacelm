# Benchmarks for transformer pieces: softmax (LUT) + attention weighted sum, RMSNorm, KV-cache update.
import random, math
random.seed(11)
P, D = 32, 16          # positions in context, head dim
out = ['''use aiken/builtin

// forces values to be computed at runtime (prevents compile-time constant folding)
fn rt(x: a, n: Int) -> a {
  if n == 0 {
    x
  } else {
    rt(x, n - 1)
  }
}

fn coeff(pb: ByteArray, idx: Int) -> Int {
  builtin.bytearray_to_integer(False, builtin.slice_bytearray(idx * 4, 4, pb))
}

fn max_of(xs: List<Int>, m: Int) -> Int {
  when xs is {
    [] -> m
    [x, ..rest] -> if x > m { max_of(rest, x) } else { max_of(rest, m) }
  }
}

// exp lookup: lut[d] ~ 255 * exp(-d / 16), d clamped to 0..255
fn exps(xs: List<Int>, m: Int, lut: ByteArray, acc: Int, sum: Int, slot: Int) -> Pair<Int, Int> {
  when xs is {
    [] -> Pair(acc, sum)
    [x, ..rest] -> {
      let d = m - x
      let e = builtin.index_bytearray(lut, if d > 255 { 255 } else { d })
      exps(rest, m, lut, acc * slot + e, sum + e, slot)
    }
  }
}

fn outs(pb: ByteArray, d: Int, dims: Int, base: Int, corr: Int, sum: Int) -> List<Int> {
  if d == dims {
    []
  } else {
    [( coeff(pb, base + d) - corr ) / sum, ..outs(pb, d + 1, dims, base, corr, sum)]
  }
}

// attention for one head: softmax(scores) weighted sum over V (row-major pos x dims, slots hold v+128)
pub fn attend(scores: List<Int>, v: ByteArray, lut: ByteArray, positions: Int, dims: Int) -> List<Int> {
  let m = max_of(scores, -1000000000)
  let shift = 4294967296
  let stride = pow(shift, dims)
  let Pair(b, sum) = exps(scores, m, lut, 0, 0, stride)
  let a = builtin.bytearray_to_integer(False, v)
  let pb = builtin.integer_to_bytearray(False, ( 2 * ( positions - 1 ) * dims + dims ) * 4, a * b)
  outs(pb, 0, dims, ( positions - 1 ) * dims, 128 * sum, sum)
}

fn pow(b: Int, e: Int) -> Int {
  if e == 0 {
    1
  } else {
    b * pow(b, e - 1)
  }
}

fn sumsq(xs: List<Int>, acc: Int) -> Int {
  when xs is {
    [] -> acc
    [x, ..rest] -> sumsq(rest, acc + x * x)
  }
}

fn isqrt_go(n: Int, x: Int) -> Int {
  let y = ( x + n / x ) / 2
  if y >= x {
    x
  } else {
    isqrt_go(n, y)
  }
}

fn isqrt(n: Int) -> Int {
  if n < 2 {
    n
  } else {
    isqrt_go(n, n)
  }
}

fn scale(xs: List<Int>, num: Int, den: Int) -> List<Int> {
  when xs is {
    [] -> []
    [x, ..rest] -> [x * num / den, ..scale(rest, num, den)]
  }
}

// RMSNorm with fixed gain: y = x * 64 / rms(x)
pub fn rmsnorm(xs: List<Int>, n: Int) -> List<Int> {
  let rms = isqrt(sumsq(xs, 0) / n) + 1
  scale(xs, 64, rms)
}

// sliding-window cache: drop oldest row, append newest row (rows of `row_bytes`)
pub fn cache_push(cache: ByteArray, row: ByteArray, row_bytes: Int) -> ByteArray {
  builtin.append_bytearray(builtin.slice_bytearray(row_bytes, builtin.length_of_bytearray(cache) - row_bytes, cache), row)
}
''']
lut = [int(round(255 * math.exp(-d / 16))) for d in range(256)]
def lst(xs): return '[' + ', '.join(str(x) for x in xs) + ']'
def slots(vals): return '#"' + b''.join((x).to_bytes(4, 'little') for x in vals).hex() + '"'
# attention test
scores = [random.randint(-300, 300) for _ in range(P)]
V = [[random.randint(-128, 127) for _ in range(D)] for _ in range(P)]
m = max(scores)
e = [lut[min(m - s, 255)] for s in scores]
ssum = sum(e)
ref = [ (sum(e[p] * (V[p][d] + 128) for p in range(P)) - 128 * ssum) // ssum for d in range(D)]
vbytes = slots([V[p][d] + 128 for p in range(P) for d in range(D)])
lutb = '#"' + bytes(lut).hex() + '"'
out.append(f'''test attend_32x16() {{
  attend(rt({lst(scores)}, 1), rt({vbytes}, 1), rt({lutb}, 1), {P}, {D}) == {lst(ref)}
}}
''')
# rmsnorm test (32 values)
xs = [random.randint(-127, 127) for _ in range(32)]
rms = math.isqrt(sum(x * x for x in xs) // 32) + 1
ref = [x * 64 // rms for x in xs]
out.append(f'''test rmsnorm_32() {{
  rmsnorm(rt({lst(xs)}, 1), 32) == {lst(ref)}
}}
''')
# cache push: 32 rows x 16 slots x 4 bytes = 2048 bytes per head-matrix
cache = bytes(random.randrange(256) for _ in range(P * D * 4))
row = bytes(random.randrange(256) for _ in range(D * 4))
newc = cache[D * 4:] + row
out.append(f'''test cache_push_2kb() {{
  cache_push(rt(#"{cache.hex()}", 1), rt(#"{row.hex()}", 1), {D * 4}) == #"{newc.hex()}"
}}
''')
open('onchain_ai/lib/parts.ak', 'w', encoding='utf-8').write('\n'.join(out))
print('ok')
