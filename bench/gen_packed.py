# Packed ("Kronecker substitution") matvec: one big-integer multiply per layer.
import random
random.seed(7)
K = 4  # bytes per coefficient slot (32 bits)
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

fn relu_q(v: Int) -> Int {
  if v < 0 {
    0
  } else {
    let q = v / 64
    if q > 127 {
      127
    } else {
      q
    }
  }
}

// collect row outputs, repacking them (reversed order) as next layer input
fn collect(pb: ByteArray, r: Int, rows: Int, cols: Int, corr: Int, acc: Int, sumx: Int) -> Pair<Int, Int> {
  if r == rows {
    Pair(acc, sumx)
  } else {
    let q = relu_q(coeff(pb, r * cols + cols - 1) - corr)
    collect(pb, r + 1, rows, cols, corr, acc * 4294967296 + q, sumx + q)
  }
}

// weights: little-endian 4-byte slots holding (w + 128); input: packed int b plus sum of inputs
pub fn layer(weights: ByteArray, rows: Int, cols: Int, input: Pair<Int, Int>) -> Pair<Int, Int> {
  let Pair(b, sumx) = input
  let a = builtin.bytearray_to_integer(False, weights)
  let p = a * b
  let pb = builtin.integer_to_bytearray(False, ( rows * cols + cols ) * 4, p)
  collect(pb, 0, rows, cols, 128 * sumx, 0, 0)
}
''']
def relu_q(v):
    return 0 if v < 0 else min(v // 64, 127)
def wbytes(W, rows, cols):
    b = bytearray()
    for r in range(rows):
        for c in range(cols):
            b += (W[r][c] + 128).to_bytes(K, 'little')
    return '#"' + b.hex() + '"'
def pack(xs):
    v = 0
    for x in xs: v = v * 2**32 + x
    return v
def ref_layer(W, xs):
    return [relu_q(sum(w * x for w, x in zip(row, xs))) for row in W]
def rand_w(rows, cols): return [[random.randint(-128, 127) for _ in range(cols)] for _ in range(rows)]
def mk_single(rows, cols):
    W = rand_w(rows, cols); xs = [random.randint(0, 127) for _ in range(cols)]
    ys = ref_layer(W, xs)
    out.append(f'''test packed_{rows}x{cols}() {{
  layer(rt({wbytes(W, rows, cols)}, 1), {rows}, {cols}, rt(Pair({pack(xs)}, {sum(xs)}), 1)) == Pair({pack(ys)}, {sum(ys)})
}}
''')
for rc in [(16, 16), (32, 32), (16, 64), (64, 16), (24, 80)]:
    mk_single(*rc)
# two-layer MLP 16 -> 64 -> 16  (with realistic small weights so activations stay non-trivial)
W1 = rand_w(64, 16); W2 = rand_w(16, 64); xs = [random.randint(0, 127) for _ in range(16)]
h = ref_layer(W1, xs); ys = ref_layer(W2, h)
out.append(f'''test packed_mlp_16_64_16() {{
  layer(rt({wbytes(W2, 16, 64)}, 1), 16, 64, layer(rt({wbytes(W1, 64, 16)}, 1), 64, 16, rt(Pair({pack(xs)}, {sum(xs)}), 1))) == Pair({pack(ys)}, {sum(ys)})
}}
''')
open('onchain_ai/lib/packed.ak', 'w', encoding='utf-8').write('\n'.join(out))
print('ok')
