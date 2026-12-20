// LovelaceLM v1 live contracts.
//
// brain  : spend = half A of a step (embedding, KV cache, attention); mint = the generation token,
//          which can only be minted with an empty-memory genesis state, so every on-chain
//          generation provably descends from the real model.
// cop    : spend = half B of a step (MLP + output layer); checks the next character chosen.
// vault  : always fails; holds weight chunks and reference scripts permanently.
// wtokens: one-shot policy authenticating the weight chunks.
use aiken/builtin
use aiken/collection/dict
use aiken/collection/list
use cardano/address.{Script}
use cardano/assets.{PolicyId}
use cardano/transaction.{InlineDatum, Input, OutputReference, Transaction}
use llm_meta.{a_names, alphabet, b_names, ctx, vocab}
use llm_model.{State, WeightsA, WeightsB, empty, step_a, step_b}

pub type Brain {
  cache: State,
  pos: Int,
  tok: Int,
  prompt: ByteArray,
  text: ByteArray,
  ys: List<Int>,
  cop: ByteArray,
}

const thread_name: ByteArray = "brain"

// concatenate the field lists of the weight chunks (in name order) into one record value
fn load_weights(refs: List<Input>, wpolicy: PolicyId, names: List<ByteArray>) -> Data {
  let fields =
    list.foldr(
      names,
      [],
      fn(name, acc) {
        expect Some(inp) =
          list.find(
            refs,
            fn(i) { assets.quantity_of(i.output.value, wpolicy, name) == 1 },
          )
        expect InlineDatum(d) = inp.output.datum
        expect fs: List<Data> = d
        list.concat(fs, acc)
      },
    )
  builtin.constr_data(0, fields)
}

fn valid_prompt(p: ByteArray, i: Int, n: Int) -> Bool {
  if i == n {
    True
  } else {
    builtin.index_bytearray(p, i) < vocab && valid_prompt(p, i + 1, n)
  }
}

validator brain(wpolicy: PolicyId) {
  spend(
    datum: Option<Brain>,
    out_idx: Int,
    own_ref: OutputReference,
    self: Transaction,
  ) {
    expect Some(d) = datum
    expect Some(own) = transaction.find_input(self.inputs, own_ref)
    expect Script(own_hash) = own.output.address.payment_credential
    expect Some(out) = list.at(self.outputs, out_idx)
    expect InlineDatum(nd_data) = out.datum
    expect nd: Brain = nd_data
    expect wa: WeightsA = load_weights(self.reference_inputs, wpolicy, a_names)
    let Pair(ys, cache2) = step_a(wa, d.cache, d.tok, d.pos)
    and {
      d.pos < ctx,
      out.address == own.output.address,
      assets.quantity_of(out.value, own_hash, thread_name) == 1,
      nd.cache == cache2,
      nd.ys == ys,
      nd.pos == d.pos + 1,
      nd.prompt == d.prompt,
      nd.cop == d.cop,
      nd.tok >= 0,
      nd.tok < vocab,
      nd.text == builtin.append_bytearray(
        d.text,
        builtin.slice_bytearray(nd.tok, 1, alphabet),
      ),
      list.any(
        self.inputs,
        fn(i) { i.output.address.payment_credential == Script(d.cop) },
      ),
    }
  }

  mint(out_idx: Int, policy_id: PolicyId, self: Transaction) {
    when dict.to_pairs(assets.tokens(self.mint, policy_id)) is {
      [Pair(name, 1)] -> {
        expect name == thread_name
        expect Some(out) = list.at(self.outputs, out_idx)
        expect InlineDatum(nd_data) = out.datum
        expect nd: Brain = nd_data
        let n = builtin.length_of_bytearray(nd.prompt)
        and {
          out.address.payment_credential == Script(policy_id),
          assets.quantity_of(out.value, policy_id, thread_name) == 1,
          nd.pos == 0,
          nd.cache == empty(),
          nd.ys == [],
          n >= 1,
          n <= ctx,
          valid_prompt(nd.prompt, 0, n),
          nd.tok == builtin.index_bytearray(nd.prompt, 0),
          nd.text == builtin.slice_bytearray(nd.tok, 1, alphabet),
        }
      }
      // burning a finished generation token is always allowed
      [Pair(_, q)] -> q < 0
      _ -> False
    }
  }

  else(_) {
    fail
  }
}

validator cop(brain_hash: ByteArray, wpolicy: PolicyId) {
  spend(
    _datum: Option<Data>,
    _redeemer: Data,
    own_ref: OutputReference,
    self: Transaction,
  ) {
    expect Some(own) = transaction.find_input(self.inputs, own_ref)
    expect Some(sin) =
      list.find(
        self.inputs,
        fn(i) { assets.quantity_of(i.output.value, brain_hash, thread_name) == 1 },
      )
    expect Some(sout) =
      list.find(
        self.outputs,
        fn(o) { assets.quantity_of(o.value, brain_hash, thread_name) == 1 },
      )
    expect InlineDatum(dd) = sin.output.datum
    expect d: Brain = dd
    expect InlineDatum(ndd) = sout.datum
    expect nd: Brain = ndd
    let expected =
      if d.pos + 1 < builtin.length_of_bytearray(d.prompt) {
        // still reading the prompt: the next character is forced
        builtin.index_bytearray(d.prompt, d.pos + 1)
      } else {
        expect wb: WeightsB =
          load_weights(self.reference_inputs, wpolicy, b_names)
        step_b(wb, nd.ys, builtin.bytearray_to_integer(True, builtin.slice_bytearray(0, 4, sin.output_reference.transaction_id)))
      }
    and {
      nd.tok == expected,
      sout.address.payment_credential == Script(brain_hash),
      list.any(self.outputs, fn(o) { o.address == own.output.address }),
    }
  }

  else(_) {
    fail
  }
}

validator vault {
  spend(_d: Option<Data>, _r: Data, _o: OutputReference, _t: Transaction) {
    False
  }

  else(_) {
    fail
  }
}

validator wtokens(seed: OutputReference) {
  mint(_r: Data, _p: PolicyId, self: Transaction) {
    list.any(self.inputs, fn(i) { i.output_reference == seed })
  }

  else(_) {
    fail
  }
}
