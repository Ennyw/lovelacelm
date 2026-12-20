# Generates Aiken benchmark tests with random int8 weights and checks results.
import random
random.seed(42)
out = []
out.append('''use aiken/builtin

// weight stored as unsigned byte, offset by 128 => int8
fn w(weights: ByteArray, i: Int) -> Int {
  builtin.index_bytearray(weights, i) - 128
}

fn dot(weights: ByteArray, offset: Int, xs: List<Int>, acc: Int) -> Int {
  when xs is {
    [] -> acc
    [x, ..rest] -> dot(weights, offset + 1, rest, acc + x * w(weights, offset))
  }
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

// rows x cols matrix (row-major) times vector xs (length cols)
fn matvec(weights: ByteArray, row: Int, rows: Int, cols: Int, xs: List<Int>) -> List<Int> {
  if row == rows {
    []
  } else {
    [relu_q(dot(weights, row * cols, xs, 0)), ..matvec(weights, row + 1, rows, cols, xs)]
  }
}

test baseline() {
  True
}
''')
def hexw(ws): return '#"' + ''.join('%02x' % (x + 128) for x in ws) + '"'
def lst(xs): return '[' + ', '.join(str(x) for x in xs) + ']'
for n in [16, 64, 256]:
    ws = [random.randint(-128, 127) for _ in range(n)]
    xs = [random.randint(0, 127) for _ in range(n)]
    exp = sum(a * b for a, b in zip(ws, xs))
    out.append(f'test dot_{n}() {{\n  dot({hexw(ws)}, 0, {lst(xs)}, 0) == {exp}\n}}\n')
def relu_q(v):
    if v < 0: return 0
    q = v // 64
    return min(q, 127)
for rows, cols in [(16, 16), (32, 32), (64, 16), (16, 64)]:
    ws = [random.randint(-128, 127) for _ in range(rows * cols)]
    xs = [random.randint(0, 127) for _ in range(cols)]
    exp = [relu_q(sum(ws[r * cols + c] * xs[c] for c in range(cols))) for r in range(rows)]
    out.append(f'test matvec_{rows}x{cols}() {{\n  matvec({hexw(ws)}, 0, {rows}, {cols}, {lst(xs)}) == {lst(exp)}\n}}\n')
open('onchain_ai/lib/costs.ak', 'w', encoding='utf-8').write('\n'.join(out))
print('written')
