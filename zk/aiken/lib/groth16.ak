// Generated. Groth16 over BLS12-381 with this model's verifying key. Not audited.
use aiken/builtin

pub type Proof { a: ByteArray, b: ByteArray, c: ByteArray }

const alpha: G1Element = #<Bls12_381, G1>"a353b1a5337f109fb131ceb064dca1f52a7b5eb5ec390cde303cbde92776f0b909e169369f86f91d9beb0275cc4e74c4"
const beta: G2Element = #<Bls12_381, G2>"91e400e89ebc07af0dc209739777a051252c35bd90ec1655311c13d44a60c0cb698b263b636f0c4d08dfd16ef53d217f006fc93f6bfd1f2a9e6881beb8c04e4a833e386fd772b6e5288911f01aff067b800a6b0217944846160dce50cdfd874c"
const gamma: G2Element = #<Bls12_381, G2>"93e02b6052719f607dacd3a088274f65596bd0d09920b61ab5da61bbdc7f5049334cf11213945d57e5ac7d055d042b7e024aa2b2f08f0a91260805272dc51051c6e47ad4fa403b02b4510b647ae3d1770bac0326a805bbefd48056c8c121bdb8"
const delta: G2Element = #<Bls12_381, G2>"a1595f4ef8749757d1986d946a6bc23567c15426b7a5c01d0f184f67fc5b9705ef97bcac4c29cf820a581757093f88450169432fbee0c97c58d688a417e9fa76adbdef35f6e675b5c4369df6712cfdcc1238ed4b413499726492ce9190d1ce61"
const ic0: G1Element = #<Bls12_381, G1>"89059be07c99ac0bcf2dca10f129f4c71fc97e9385ae4e9d2e652e6abccd7d52d302c7b0dd229e37cc2946ec498c2652"
const ic1: G1Element = #<Bls12_381, G1>"a8220f0e7022b9bd2f4cfa87a4292fad9b0dad324f1351129127c353ac03cde4862949cc69f094e6922ae7a97995bed1"
const ic2: G1Element = #<Bls12_381, G1>"b406369adc8d169e9d4de10217c46929994de0fc01061ee4c04e28e0142172afd45e71517cd7cd2fa802b79303adf959"
const ic3: G1Element = #<Bls12_381, G1>"94f3a414d7fec62ed2221f9ba7ce86fef92d5356f6cea1a13b81e4afc1a191aab05936b79414b737cc0d8fc5b1f58bce"
const ic4: G1Element = #<Bls12_381, G1>"9424187a5e8376d8ee278c52d5ebd8ae0c5b354fa5032ed0949b458af18c553af3c1b8f9efc5e00142212430e2896361"
const ic5: G1Element = #<Bls12_381, G1>"ad1ea1c40b0e86c2c74e0ab7bf963f3193aa9fa5c849186622f3385ff24c3c66fcf124b6b73762776cc7cbf8ccf339e7"

pub fn verify(p: Proof, x0: Int, x1: Int, x2: Int, x3: Int, x4: Int) -> Bool {
  let vk_x =
    ic0
      |> builtin.bls12_381_g1_add(builtin.bls12_381_g1_scalar_mul(x0, ic1))
      |> builtin.bls12_381_g1_add(builtin.bls12_381_g1_scalar_mul(x1, ic2))
      |> builtin.bls12_381_g1_add(builtin.bls12_381_g1_scalar_mul(x2, ic3))
      |> builtin.bls12_381_g1_add(builtin.bls12_381_g1_scalar_mul(x3, ic4))
      |> builtin.bls12_381_g1_add(builtin.bls12_381_g1_scalar_mul(x4, ic5))
  builtin.bls12_381_final_verify(
    builtin.bls12_381_miller_loop(builtin.bls12_381_g1_uncompress(p.a), builtin.bls12_381_g2_uncompress(p.b)),
    builtin.bls12_381_miller_loop(alpha, beta)
      |> builtin.bls12_381_mul_miller_loop_result(builtin.bls12_381_miller_loop(vk_x, gamma))
      |> builtin.bls12_381_mul_miller_loop_result(builtin.bls12_381_miller_loop(builtin.bls12_381_g1_uncompress(p.c), delta)),
  )
}
