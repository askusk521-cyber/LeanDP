/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import Lean.Data.Json
public import LeanDP

/-!
# `leandp-cert`: Fail-Closed Native Compiled Formal Certifier (`LeanDP-Cert` & `LeanCert`)

Exposes four JSON certification protocols over `--stdin` / `--json` with strict **Fail-Closed**
deserialization (zero silent `0` or `[0, 0]` fallbacks on malformed denominators, inverted
intervals, positive dyadic exponents, or mismatched tensor dimensions):

1. **Channel 6-Jet Mode (`mode = "resnet_jet6"`)**: Evaluates `LeanDP.Cert`'s dyadic 6th-order
   Riccati Taylor-jet propagator across arbitrary subinterval lists.
2. **End-to-End `.dp` Model Mode (`mode = "certify_dp_model"`)**: Executes the compiled Lean 4
   certifier `certifyDPModelStridesDyadic` (an executable `def` composed from kernel-checked leaf
   lemmas, not yet proved-sound end-to-end) with fail-closed exact rational decoding.
3. **`DPA-4c` Radial Spline Mode (`mode = "certify_dpa4c"`)**: Executes the compiled Lean 4
   certifier `certifyDPA4CStridesDyadic` (an executable `def` composed from kernel-checked leaf
   lemmas, consuming caller-supplied sensitivity parameters) across `Bessel`/`Gaussian` +
   `SwiGLUMLP` radial branches with low-rank SVD and `fp64→fp32` Horner bounds.
4. **Proved-Sound `se_r` Mode (`mode = "certify_se_r_verified"`)**: Executes the pure-functional
   certifier `LeanDP.Cert.certifySeRFunctional` backed end-to-end by the kernel-checked theorem
   `LeanDP.Cert.certifySeRFunctional_sound` on a single-species `se_r` model and `(stride0, eps_mach)`.
-/

@[expose] public section

namespace LeanDP.Exe

open Lean LeanCert.Core LeanDP.Cert

structure RawRat where
  n : Int
  d : Nat
  deriving Repr, Inhabited

def RawRat.toRatChecked (r : RawRat) : Except String ℚ :=
  if r.d == 0 then
    .error "zero denominator in RawRat"
  else
    .ok (r.n / r.d)

instance : FromJson RawRat where
  fromJson? j := do
    let n ← j.getObjValAs? Int "n"
    let d ← j.getObjValAs? Nat "d"
    if d == 0 then
      throw "zero denominator in RawRat"
    return { n, d }

instance : ToJson RawRat where
  toJson r := Json.mkObj [("n", toJson r.n), ("d", toJson r.d)]

def toRawRat (q : ℚ) : RawRat :=
  { n := q.num, d := q.den }

structure RawInterval where
  lo : RawRat
  hi : RawRat
  deriving Repr, Inhabited

def RawInterval.toIntervalChecked (r : RawInterval) : Except String IntervalRat := do
  let lo ← r.lo.toRatChecked
  let hi ← r.hi.toRatChecked
  if h : lo ≤ hi then
    return { lo := lo, hi := hi, le := h }
  else
    throw s!"inverted interval in RawInterval: lo ({lo}) > hi ({hi})"

instance : FromJson RawInterval where
  fromJson? j := do
    let lo ← j.getObjValAs? RawRat "lo"
    let hi ← j.getObjValAs? RawRat "hi"
    let raw : RawInterval := { lo, hi }
    let _ ← raw.toIntervalChecked
    return raw

def checkDyadicPrec (prec : Int) : Except String Int :=
  if prec ≤ 0 then
    .ok prec
  else
    .error s!"dyadic precision prec ({prec}) must be <= 0"

def decodeRatRow (row : Array RawRat) (expectedCols : Nat) (ctx : String) :
    Except String (Array ℚ) := do
  if row.size != expectedCols then
    throw s!"{ctx}: row width ({row.size}) != n_out ({expectedCols})"
  row.mapM RawRat.toRatChecked

def decodeWeightMatrix (weight : Array (Array RawRat)) (nIn nOut : Nat) (ctx : String) :
    Except String (Array (Array ℚ)) := do
  if nIn == 0 ∨ nOut == 0 then
    throw s!"{ctx}: layer dimensions n_in ({nIn}) and n_out ({nOut}) must be positive"
  if weight.size != nIn then
    throw s!"{ctx}: weight row count ({weight.size}) != n_in ({nIn})"
  weight.mapM (fun row => decodeRatRow row nOut ctx)

structure RawTanhLayer where
  n_in : Nat
  n_out : Nat
  weight : Array (Array RawRat)
  bias : Array RawRat
  idt : Option (Array RawRat) := none

instance : FromJson RawTanhLayer where
  fromJson? j := do
    let n_in ← j.getObjValAs? Nat "n_in"
    let n_out ← j.getObjValAs? Nat "n_out"
    let weight ← j.getObjValAs? (Array (Array RawRat)) "weight"
    let bias ← j.getObjValAs? (Array RawRat) "bias"
    let idt ←
      match j.getObjVal? "idt" with
      | .error _ => pure none
      | .ok Json.null => pure none
      | .ok v => some <$> fromJson? (α := Array RawRat) v
    return { n_in, n_out, weight, bias, idt }

def RawTanhLayer.toLayerRatChecked (raw : RawTanhLayer) : Except String TanhLayerRat := do
  let w ← decodeWeightMatrix raw.weight raw.n_in raw.n_out "RawTanhLayer"
  if raw.bias.size != raw.n_out then
    throw s!"RawTanhLayer: bias length ({raw.bias.size}) != n_out ({raw.n_out})"
  let b ← raw.bias.mapM RawRat.toRatChecked
  let idtQ ←
    match raw.idt with
    | none => pure none
    | some arr =>
      if arr.size != raw.n_out then
        throw s!"RawTanhLayer: idt length ({arr.size}) != n_out ({raw.n_out})"
      some <$> arr.mapM RawRat.toRatChecked
  return { nIn := raw.n_in, nOut := raw.n_out, weight := w, bias := b, idt := idtQ }

def validateTanhLayerChain (layers : Array TanhLayerRat) (ctx : String) : Except String Unit := do
  if layers.isEmpty then
    throw s!"{ctx}: layers must be non-empty"
  for idx in [0 : layers.size - 1] do
    if h1 : idx < layers.size then
      if h2 : idx + 1 < layers.size then
        let cur := layers[idx]
        let nxt := layers[idx + 1]
        if cur.nOut != nxt.nIn then
          throw s!"{ctx}: layer {idx} n_out ({cur.nOut}) != layer {idx + 1} n_in ({nxt.nIn})"

structure RawFittingLayer where
  n_in : Nat
  n_out : Nat
  weight : Array (Array RawRat)
  bias : Array RawRat
  idt : Option (Array RawRat) := none
  resnet : Bool := true
  activation : String := "tanh"

instance : FromJson RawFittingLayer where
  fromJson? j := do
    let n_in ← j.getObjValAs? Nat "n_in"
    let n_out ← j.getObjValAs? Nat "n_out"
    let weight ← j.getObjValAs? (Array (Array RawRat)) "weight"
    let bias ← j.getObjValAs? (Array RawRat) "bias"
    let idt ←
      match j.getObjVal? "idt" with
      | .error _ => pure none
      | .ok Json.null => pure none
      | .ok v => some <$> fromJson? (α := Array RawRat) v
    let resnet ←
      match j.getObjVal? "resnet" with
      | .error _ => pure true
      | .ok v => fromJson? (α := Bool) v
    let activation ←
      match j.getObjVal? "activation" with
      | .error _ => pure "tanh"
      | .ok v => fromJson? (α := String) v
    return { n_in, n_out, weight, bias, idt, resnet, activation }

def allowedFittingActivations : Array String :=
  #["none", "linear", "tanh", "sigmoid", "softplus", "silu", "gelu", "gelu_erf", "gelu_tf"]

def RawFittingLayer.toFittingLayerRatChecked (raw : RawFittingLayer) :
    Except String FittingLayerRat := do
  if !allowedFittingActivations.contains raw.activation then
    throw s!"RawFittingLayer: unsupported/non-smooth activation '{raw.activation}' (allowed: {allowedFittingActivations.toList})"
  let w ← decodeWeightMatrix raw.weight raw.n_in raw.n_out "RawFittingLayer"
  if raw.bias.size != raw.n_out then
    throw s!"RawFittingLayer: bias length ({raw.bias.size}) != n_out ({raw.n_out})"
  let b ← raw.bias.mapM RawRat.toRatChecked
  let idtQ ←
    match raw.idt with
    | none => pure none
    | some arr =>
      if arr.size != raw.n_out then
        throw s!"RawFittingLayer: idt length ({arr.size}) != n_out ({raw.n_out})"
      some <$> arr.mapM RawRat.toRatChecked
  return {
    nIn := raw.n_in
    nOut := raw.n_out
    weight := w
    bias := b
    idt := idtQ
    resnet := raw.resnet
    activation := raw.activation
  }

def getOptField {α : Type} [FromJson α] (j : Json) (key : String) (defaultVal : α) :
    Except String α :=
  match j.getObjVal? key with
  | .error _ => .ok defaultVal
  | .ok Json.null => .ok defaultVal
  | .ok v => fromJson? (α := α) v

def getOptFieldNone {α : Type} [FromJson α] (j : Json) (key : String) :
    Except String (Option α) :=
  match j.getObjVal? key with
  | .error _ => .ok none
  | .ok Json.null => .ok none
  | .ok v => some <$> fromJson? (α := α) v

structure RawEmbeddingEntry where
  ti_owner : Option Nat := none
  layers : Array RawTanhLayer
  resnet : Bool := true
  activation : String := "tanh"
  mu0 : RawRat
  mu0_min : Option RawRat := none
  mu0_max : Option RawRat := none
  sigma_r : RawRat
  sigma_r_max : Option RawRat := none
  sigma_a : RawRat
  davg_ang : Option (Array RawRat) := none
  dstd_ang : Option (Array RawRat) := none

instance : FromJson RawEmbeddingEntry where
  fromJson? j := do
    let ti_owner ← getOptFieldNone j "ti_owner"
    let layers ← j.getObjValAs? (Array RawTanhLayer) "layers"
    let resnet ← getOptField j "resnet" true
    let activation ← getOptField j "activation" "tanh"
    let mu0 ← j.getObjValAs? RawRat "mu0"
    let mu0_min ← getOptFieldNone j "mu0_min"
    let mu0_max ← getOptFieldNone j "mu0_max"
    let sigma_r ← j.getObjValAs? RawRat "sigma_r"
    let sigma_r_max ← getOptFieldNone j "sigma_r_max"
    let sigma_a ← j.getObjValAs? RawRat "sigma_a"
    let davg_ang ← getOptFieldNone j "davg_ang"
    let dstd_ang ← getOptFieldNone j "dstd_ang"
    return {
      ti_owner, layers, resnet, activation, mu0, mu0_min, mu0_max,
      sigma_r, sigma_r_max, sigma_a, davg_ang, dstd_ang
    }

def RawEmbeddingEntry.toEmbeddingEntryRatChecked (raw : RawEmbeddingEntry) (ng : Nat)
    (mu0MinGlobal mu0MaxGlobal sig0MinGlobal : ℚ) : Except String EmbeddingEntryRat := do
  if raw.activation != "tanh" then
    throw s!"RawEmbeddingEntry: unsupported activation '{raw.activation}' (only 'tanh' is supported)"
  let layersQ ← raw.layers.mapM RawTanhLayer.toLayerRatChecked
  validateTanhLayerChain layersQ "RawEmbeddingEntry"
  if h : 0 < layersQ.size then
    if layersQ[0].nIn != 1 then
      throw s!"RawEmbeddingEntry: first layer n_in ({layersQ[0].nIn}) must be 1"
    if layersQ[layersQ.size - 1].nOut != ng then
      throw s!"RawEmbeddingEntry: final layer n_out ({layersQ[layersQ.size - 1].nOut}) != ng ({ng})"
  let mu0Q ← raw.mu0.toRatChecked
  let mu0MinQ ← match raw.mu0_min with | none => pure mu0Q | some r => r.toRatChecked
  let mu0MaxQ ← match raw.mu0_max with | none => pure mu0Q | some r => r.toRatChecked
  if mu0MinQ < mu0MinGlobal ∨ mu0Q < mu0MinQ ∨ mu0MaxQ < mu0Q ∨ mu0MaxGlobal < mu0MaxQ then
    throw s!"RawEmbeddingEntry: mu0 range [{mu0MinQ}, {mu0MaxQ}] containing {mu0Q} must lie in [{mu0MinGlobal}, {mu0MaxGlobal}]"
  let sigRQ ← raw.sigma_r.toRatChecked
  if sigRQ ≤ 0 then
    throw s!"RawEmbeddingEntry: sigma_r ({sigRQ}) must be strictly positive"
  if sigRQ < sig0MinGlobal then
    throw s!"RawEmbeddingEntry: sigma_r ({sigRQ}) < dstd0_min ({sig0MinGlobal})"
  let sigRMaxQ ← match raw.sigma_r_max with | none => pure sigRQ | some r => r.toRatChecked
  if sigRMaxQ < sigRQ then
    throw s!"RawEmbeddingEntry: sigma_r_max ({sigRMaxQ}) < sigma_r ({sigRQ})"
  let sigAQ ← raw.sigma_a.toRatChecked
  if sigAQ ≤ 0 then
    throw s!"RawEmbeddingEntry: sigma_a ({sigAQ}) must be strictly positive"
  if let some arr := raw.davg_ang then
    if arr.size != 3 then
      throw s!"RawEmbeddingEntry: davg_ang length ({arr.size}) must be 3"
    for r in arr do
      let v ← r.toRatChecked
      if v != 0 then
        throw s!"RawEmbeddingEntry: davg_ang entry ({v}) must be 0 (angular zero-mean pre-gate)"
  if let some arr := raw.dstd_ang then
    if arr.size != 3 then
      throw s!"RawEmbeddingEntry: dstd_ang length ({arr.size}) must be 3"
    let vals ← arr.mapM RawRat.toRatChecked
    let v0 := vals.getD 0 0; let v1 := vals.getD 1 0; let v2 := vals.getD 2 0
    if v0 ≤ 0 ∨ v0 != v1 ∨ v0 != v2 then
      throw s!"RawEmbeddingEntry: dstd_ang ({v0}, {v1}, {v2}) must be strictly positive and isotropic"
    if v0 < sigAQ then
      throw s!"RawEmbeddingEntry: dstd_ang ({v0}) < sigma_a ({sigAQ})"
  return {
    tiOwner := raw.ti_owner
    layers := layersQ
    resnet := raw.resnet
    mu0 := mu0Q
    sigmaR := sigRQ
    sigmaA := sigAQ
    mu0Min := mu0MinQ
    mu0Max := mu0MaxQ
    sigmaRMax := sigRMaxQ
  }

structure RawDPModelCertRequest where
  is_se_r : Bool
  rcut : RawRat
  rcut_smth : RawRat
  min_nbor_dist : RawRat
  davg0_min : RawRat
  davg0_max : RawRat
  dstd0_min : RawRat
  s_min_override : Option Int := none
  s_ext_override : Option Int := none
  stride1 : Option RawRat := none
  s_max : Option RawRat := none
  sel : Array Nat
  ng : Nat
  axis_neuron : Nat
  subdivisions : Nat := 256
  eps_mach : RawRat
  extra_eps_mach : Array RawRat := #[]
  mixed_types_fitting : Bool := false
  embeddings : Array RawEmbeddingEntry
  fittings : Array (Array RawFittingLayer)
  out_scales : Array RawRat
  strides : Array RawRat
  target_force_tol : Option RawRat := none
  prec : Int := -53
  depth : Nat := 12

instance : FromJson RawDPModelCertRequest where
  fromJson? j := do
    let is_se_r ← j.getObjValAs? Bool "is_se_r"
    let rcut ← j.getObjValAs? RawRat "rcut"
    let rcut_smth ← j.getObjValAs? RawRat "rcut_smth"
    let min_nbor_dist ← j.getObjValAs? RawRat "min_nbor_dist"
    let davg0_min ← j.getObjValAs? RawRat "davg0_min"
    let davg0_max ← j.getObjValAs? RawRat "davg0_max"
    let dstd0_min ← j.getObjValAs? RawRat "dstd0_min"
    let s_min_override ← getOptFieldNone j "s_min"
    let s_ext_override ← getOptFieldNone j "s_ext"
    let stride1 ← getOptFieldNone j "stride1"
    let s_max ← getOptFieldNone j "s_max"
    let sel ← j.getObjValAs? (Array Nat) "sel"
    let ng ← j.getObjValAs? Nat "ng"
    let axis_neuron ← j.getObjValAs? Nat "axis_neuron"
    let subdivisions ← getOptField j "subdivisions" 256
    let eps_mach ← j.getObjValAs? RawRat "eps_mach"
    let extra_eps_mach ← getOptField j "extra_eps_mach" (#[] : Array RawRat)
    let mixed_types_fitting ← getOptField j "mixed_types_fitting" false
    let embeddings ← j.getObjValAs? (Array RawEmbeddingEntry) "embeddings"
    let fittings ← j.getObjValAs? (Array (Array RawFittingLayer)) "fittings"
    let out_scales ← j.getObjValAs? (Array RawRat) "out_scales"
    let strides ← j.getObjValAs? (Array RawRat) "strides"
    let target_force_tol ← getOptFieldNone j "target_force_tol"
    let prec ← getOptField j "prec" (-53)
    let depth ← getOptField j "depth" 12
    return {
      is_se_r, rcut, rcut_smth, min_nbor_dist, davg0_min, davg0_max, dstd0_min,
      s_min_override, s_ext_override, stride1, s_max, sel, ng, axis_neuron, subdivisions, eps_mach,
      extra_eps_mach, mixed_types_fitting, embeddings, fittings, out_scales, strides,
      target_force_tol, prec, depth
    }

structure CertifyRequest where
  prec : Int := -53
  depth : Nat := 16
  intervals : Array RawInterval
  layers : Array RawTanhLayer

instance : FromJson CertifyRequest where
  fromJson? j := do
    let prec ← getOptField j "prec" (-53)
    let depth ← getOptField j "depth" 16
    let intervals ← j.getObjValAs? (Array RawInterval) "intervals"
    let layers ← j.getObjValAs? (Array RawTanhLayer) "layers"
    return { prec, depth, intervals, layers }

structure RawLinearNoBias where
  n_in : Nat
  n_out : Nat
  weight : Array (Array RawRat)

instance : FromJson RawLinearNoBias where
  fromJson? j := do
    let n_in ← j.getObjValAs? Nat "n_in"
    let n_out ← j.getObjValAs? Nat "n_out"
    let weight ← j.getObjValAs? (Array (Array RawRat)) "weight"
    return { n_in, n_out, weight }

def RawLinearNoBias.toLinearRatChecked (raw : RawLinearNoBias) :
    Except String LinearNoBiasRat := do
  let w ← decodeWeightMatrix raw.weight raw.n_in raw.n_out "RawLinearNoBias"
  return { nIn := raw.n_in, nOut := raw.n_out, weight := w }

structure RawDPA4CCertRequest where
  rcut : RawRat
  min_nbor_dist : RawRat
  n_nbor_max : Nat
  is_bessel : Bool
  freqs : Array RawRat
  gaussian_coeff : RawRat
  hidden_layers : Array RawLinearNoBias
  output_layer : Option RawLinearNoBias := none
  output_layers : Option (Array RawLinearNoBias) := none
  output_scale : RawRat
  mode_head : Option RawLinearNoBias := none
  residual_output_layer : Option RawLinearNoBias := none
  residual_output_layers : Option (Array (Option RawLinearNoBias)) := none
  pair_scale_max : RawRat
  readout_and_fit_lip : RawRat
  envelope_deriv_max : RawRat
  env_p : Nat := 5
  angular_lip : RawRat
  low_rank_delta0 : Array RawRat := #[]
  low_rank_delta1 : Array RawRat := #[]
  low_rank_delta2 : Array RawRat := #[]
  eps_fp32 : RawRat
  eps_fp64 : RawRat
  horner_factor : RawRat
  subdivisions : Nat := 1024
  strides : Array RawRat
  target_force_tol : Option RawRat := none
  prec : Int := -53
  depth : Nat := 14

instance : FromJson RawDPA4CCertRequest where
  fromJson? j := do
    let rcut ← j.getObjValAs? RawRat "rcut"
    let min_nbor_dist ← j.getObjValAs? RawRat "min_nbor_dist"
    let n_nbor_max ← j.getObjValAs? Nat "n_nbor_max"
    let is_bessel ← j.getObjValAs? Bool "is_bessel"
    let freqs ← j.getObjValAs? (Array RawRat) "freqs"
    let gaussian_coeff ← getOptField j "gaussian_coeff" ({ n := -1, d := 1 } : RawRat)
    let hidden_layers ← j.getObjValAs? (Array RawLinearNoBias) "hidden_layers"
    let output_layer ← getOptFieldNone j "output_layer"
    let output_layers ← getOptFieldNone j "output_layers"
    let output_scale ← j.getObjValAs? RawRat "output_scale"
    let mode_head ← getOptFieldNone j "mode_head"
    let residual_output_layer ← getOptFieldNone j "residual_output_layer"
    let residual_output_layers ←
      match j.getObjVal? "residual_output_layers" with
      | .error _ => pure none
      | .ok Json.null => pure none
      | .ok v =>
        let arr ← fromJson? (α := Array Json) v
        some <$> arr.mapM fun elem =>
          match elem with
          | Json.null => pure none
          | _ => some <$> fromJson? (α := RawLinearNoBias) elem
    let pair_scale_max ← j.getObjValAs? RawRat "pair_scale_max"
    let readout_and_fit_lip ← j.getObjValAs? RawRat "readout_and_fit_lip"
    let envelope_deriv_max ← j.getObjValAs? RawRat "envelope_deriv_max"
    let env_p ← getOptField j "env_p" 5
    let angular_lip ← j.getObjValAs? RawRat "angular_lip"
    let low_rank_delta0 ← getOptField j "low_rank_delta0" (#[] : Array RawRat)
    let low_rank_delta1 ← getOptField j "low_rank_delta1" (#[] : Array RawRat)
    let low_rank_delta2 ← getOptField j "low_rank_delta2" (#[] : Array RawRat)
    let eps_fp32 ← getOptField j "eps_fp32" ({ n := 1, d := 16777216 } : RawRat)
    let eps_fp64 ← getOptField j "eps_fp64" ({ n := 1, d := 9007199254740992 } : RawRat)
    let horner_factor ← getOptField j "horner_factor" ({ n := 13, d := 1 } : RawRat)
    let subdivisions ← getOptField j "subdivisions" 1024
    let strides ← j.getObjValAs? (Array RawRat) "strides"
    let target_force_tol ← getOptFieldNone j "target_force_tol"
    let prec ← getOptField j "prec" (-53)
    let depth ← getOptField j "depth" 14
    return {
      rcut, min_nbor_dist, n_nbor_max, is_bessel, freqs, gaussian_coeff,
      hidden_layers, output_layer, output_layers, output_scale, mode_head,
      residual_output_layer, residual_output_layers,
      pair_scale_max, readout_and_fit_lip, envelope_deriv_max, env_p, angular_lip,
      low_rank_delta0, low_rank_delta1, low_rank_delta2,
      eps_fp32, eps_fp64, horner_factor, subdivisions, strides,
      target_force_tol, prec, depth
    }

def handleDPA4CCertChecked (req : RawDPA4CCertRequest) : Except String Json := do
  let prec ← checkDyadicPrec req.prec
  if req.subdivisions == 0 then
    throw "certify_dpa4c: subdivisions must be positive"
  if req.n_nbor_max == 0 then
    throw "certify_dpa4c: n_nbor_max must be positive"
  if req.freqs.isEmpty then
    throw "certify_dpa4c: freqs must be non-empty"
  if req.strides.isEmpty then
    throw "certify_dpa4c: strides must be non-empty"
  if req.env_p == 0 then
    throw "certify_dpa4c: env_p must be >= 1"
  if req.hidden_layers.isEmpty then
    throw "certify_dpa4c: hidden_layers must be non-empty"
  let rcutQ ← req.rcut.toRatChecked
  let rMinQ ← req.min_nbor_dist.toRatChecked
  if rcutQ ≤ 0 ∨ rMinQ < 0 ∨ rcutQ ≤ rMinQ then
    throw s!"certify_dpa4c: invalid radial domain r_min={rMinQ}, rcut={rcutQ}"
  let freqsQ ← req.freqs.mapM RawRat.toRatChecked
  let gaussQ ← req.gaussian_coeff.toRatChecked
  let hiddenQ ← req.hidden_layers.mapM RawLinearNoBias.toLinearRatChecked
  let outScaleQ ← req.output_scale.toRatChecked
  let modeHeadQ ←
    match req.mode_head with
    | none => pure none
    | some mh => some <$> mh.toLinearRatChecked
  let mut prevDim := freqsQ.size
  for idx in [0 : hiddenQ.size] do
    if h : idx < hiddenQ.size then
      let lyr := hiddenQ[idx]
      if lyr.nIn != prevDim then
        throw s!"certify_dpa4c: hidden_layers[{idx}] n_in ({lyr.nIn}) != expected ({prevDim})"
      if lyr.nOut % 2 != 0 then
        throw s!"certify_dpa4c: hidden_layers[{idx}] n_out ({lyr.nOut}) must be even for SwiGLU"
      prevDim := lyr.nOut / 2
  let (outLayerQ, outLayersQ) ←
    match req.output_layer, req.output_layers with
    | none, none =>
      throw "certify_dpa4c: must provide either output_layer or output_layers"
    | some _, some _ =>
      throw "certify_dpa4c: provide either output_layer or output_layers, not both"
    | some ol, none =>
      let olQ ← ol.toLinearRatChecked
      if olQ.nIn != prevDim then
        throw s!"certify_dpa4c: output_layer n_in ({olQ.nIn}) != last hidden SwiGLU dim ({prevDim})"
      pure (olQ, #[])
    | none, some ols =>
      if ols.size != req.strides.size then
        throw s!"certify_dpa4c: output_layers length ({ols.size}) != strides length ({req.strides.size})"
      let olsQ ← ols.mapM RawLinearNoBias.toLinearRatChecked
      for idx in [0 : olsQ.size] do
        if h : idx < olsQ.size then
          if olsQ[idx].nIn != prevDim then
            throw s!"certify_dpa4c: output_layers[{idx}] n_in ({olsQ[idx].nIn}) != last hidden SwiGLU dim ({prevDim})"
      pure (olsQ.getD 0 { nIn := prevDim, nOut := 1, weight := #[] }, olsQ)
  if let some mh := modeHeadQ then
    if mh.nIn != prevDim then
      throw s!"certify_dpa4c: mode_head n_in ({mh.nIn}) != last hidden SwiGLU dim ({prevDim})"
  let outAt (idx : Nat) : LinearNoBiasRat :=
    if outLayersQ.isEmpty then outLayerQ else outLayersQ.getD idx outLayerQ
  let (resOutLayerQ, resOutLayersQ) ←
    match req.residual_output_layer, req.residual_output_layers with
    | none, none => pure (none, #[])
    | some _, some _ =>
      throw "certify_dpa4c: provide either residual_output_layer or residual_output_layers, not both"
    | some rl, none =>
      let rlQ ← rl.toLinearRatChecked
      let nCheck := if outLayersQ.isEmpty then 1 else outLayersQ.size
      for idx in [0 : nCheck] do
        let o := outAt idx
        if rlQ.nIn != o.nIn ∨ rlQ.nOut != o.nOut then
          throw s!"certify_dpa4c: residual_output_layer shape ({rlQ.nIn}, {rlQ.nOut}) != output layer shape ({o.nIn}, {o.nOut})"
      pure (some rlQ, #[])
    | none, some rls =>
      if rls.size != req.strides.size then
        throw s!"certify_dpa4c: residual_output_layers length ({rls.size}) != strides length ({req.strides.size})"
      let rlsQ ← rls.mapM fun opt =>
        match opt with
        | none => pure none
        | some rl => some <$> rl.toLinearRatChecked
      for idx in [0 : rlsQ.size] do
        if let some rlQ := rlsQ.getD idx none then
          let o := outAt idx
          if rlQ.nIn != o.nIn ∨ rlQ.nOut != o.nOut then
            throw s!"certify_dpa4c: residual_output_layers[{idx}] shape ({rlQ.nIn}, {rlQ.nOut}) != output layer[{idx}] shape ({o.nIn}, {o.nOut})"
      pure (none, rlsQ)
  let pairScaleQ ← req.pair_scale_max.toRatChecked
  let fitLipQ ← req.readout_and_fit_lip.toRatChecked
  let envDerQ ← req.envelope_deriv_max.toRatChecked
  let angLipQ ← req.angular_lip.toRatChecked
  let lr0Q ← req.low_rank_delta0.mapM RawRat.toRatChecked
  let lr1Q ← req.low_rank_delta1.mapM RawRat.toRatChecked
  let lr2Q ← req.low_rank_delta2.mapM RawRat.toRatChecked
  let checkLr (name : String) (arr : Array ℚ) : Except String Unit := do
    if !arr.isEmpty && arr.size != req.strides.size then
      throw s!"certify_dpa4c: {name} length ({arr.size}) != strides length ({req.strides.size})"
    for v in arr do
      if v < 0 then
        throw s!"certify_dpa4c: {name} entry ({v}) must be non-negative"
  checkLr "low_rank_delta0" lr0Q
  checkLr "low_rank_delta1" lr1Q
  checkLr "low_rank_delta2" lr2Q
  let eps32Q ← req.eps_fp32.toRatChecked
  let eps64Q ← req.eps_fp64.toRatChecked
  let hornerQ ← req.horner_factor.toRatChecked
  if outScaleQ < 0 ∨ pairScaleQ < 0 ∨ fitLipQ < 0 ∨ envDerQ < 0 ∨ angLipQ < 0 then
    throw "certify_dpa4c: sensitivity/scale parameters must be non-negative"
  if eps32Q < 0 ∨ eps64Q < 0 ∨ hornerQ < 0 then
    throw "certify_dpa4c: rounding parameters must be non-negative"
  let stridesQ ← req.strides.mapM RawRat.toRatChecked
  for h in stridesQ do
    if h ≤ 0 then
      throw s!"certify_dpa4c: stride ({h}) must be strictly positive"
    if (rcutQ / h).den != 1 then
      throw s!"certify_dpa4c: stride ({h}) does not evenly divide rcut ({rcutQ})"
  let tolOptQ ←
    match req.target_force_tol with
    | none => pure none
    | some t =>
      let tQ ← t.toRatChecked
      if tQ ≤ 0 then
        throw s!"certify_dpa4c: target_force_tol ({tQ}) must be strictly positive"
      pure (some tQ)
  let spec : DPA4CCertSpecRat := {
    rcut := rcutQ
    minNborDist := rMinQ
    nNborMax := req.n_nbor_max
    isBessel := req.is_bessel
    freqs := freqsQ
    gaussianCoeff := gaussQ
    hiddenLayers := hiddenQ
    outputLayer := outLayerQ
    outputLayers := outLayersQ
    outputScale := outScaleQ
    modeHead := modeHeadQ
    residualOutputLayer := resOutLayerQ
    residualOutputLayers := resOutLayersQ
    pairScaleMax := pairScaleQ
    readoutAndFitLip := fitLipQ
    envelopeDerivMax := envDerQ
    envP := req.env_p
    angularLip := angLipQ
    lowRankDelta0 := lr0Q
    lowRankDelta1 := lr1Q
    lowRankDelta2 := lr2Q
    epsFp32 := eps32Q
    epsFp64 := eps64Q
    hornerFactor := hornerQ
    subdivisions := req.subdivisions
    strides := stridesQ
    prec := prec
    depth := req.depth
  }
  let certs := certifyDPA4CStridesDyadic spec
  let certJsonArr := certs.map fun c =>
    Json.mkObj [
      ("stride", toJson (toRawRat c.stride)),
      ("table_segments", toJson c.tableSegments),
      ("certified_force_bound", toJson (toRawRat c.certifiedForceBound)),
      ("peano_force_bound", toJson (toRawRat c.peanoForceBound)),
      ("low_rank_force_bound", toJson (toRawRat c.lowRankForceBound)),
      ("horner_fp32_force_bound", toJson (toRawRat c.hornerFp32ForceBound)),
      ("max_channel_m6", toJson (toRawRat c.maxChannelM6)),
      ("max_channel_m1", toJson (toRawRat c.maxChannelM1)),
      ("low_rank_channel_deriv_bound", toJson (toRawRat c.lowRankChannelDerivBound))
    ]
  let kneeStride : Option ℚ :=
    Id.run do
      let mut best : Option ℚ := none
      for c in certs do
        let meets : Bool :=
          match tolOptQ with
          | some tolQ => decide (c.certifiedForceBound ≤ tolQ)
          | none => decide (c.peanoForceBound ≤ c.hornerFp32ForceBound)
        if meets then
          match best with
          | none => best := some c.stride
          | some prev => if prev < c.stride then best := some c.stride
      return best
  let recJson : Json :=
    match kneeStride with
    | none => Json.null
    | some hOpt => toJson (toRawRat hOpt)
  return Json.mkObj [
    ("status", toJson "ok"),
    ("engine", toJson "LeanDP-Cert/DPA4CSpline-NativeTCB"),
    ("mode", toJson "certify_dpa4c"),
    ("soundness_tier", toJson "executable_dyadic_from_verified_lemmas"),
    ("trusted_external_inputs", toJson (#[
      "pair_scale_max", "readout_and_fit_lip", "angular_lip",
      "low_rank_delta0", "low_rank_delta1", "low_rank_delta2",
      "residual_output_layer", "residual_output_layers"
    ] : Array String)),
    ("prec", toJson prec),
    ("depth", toJson req.depth),
    ("recommended_stride", recJson),
    ("results", Json.arr certJsonArr)
  ]

def certifyChannelsFastOnInterval (fastLayers : Array TanhLayerDyadic) (I : IntervalDyadic)
    (prec : Int) (depth : Nat) : Json :=
  Id.run do
    let h := evalJet6PackLayersFast fastLayers I prec depth
    let mut m0Arr : Array Json := Array.mkEmpty h.size
    let mut m6Arr : Array Json := Array.mkEmpty h.size
    for jm in h do
      let b0 := maxAbsRatOfDyadic jm.c0
      let b6 := maxAbsRatOfDyadic (scaleRatDyadic 720 jm.c6 prec)
      m0Arr := m0Arr.push (toJson (toRawRat b0))
      m6Arr := m6Arr.push (toJson (toRawRat b6))
    return Json.mkObj [
      ("m0_channel_max", Json.arr m0Arr),
      ("m6_channel_max", Json.arr m6Arr)
    ]

def handleDPModelCertChecked (req : RawDPModelCertRequest) : Except String Json := do
  let prec ← checkDyadicPrec req.prec
  if req.subdivisions == 0 then
    throw "certify_dp_model: subdivisions must be positive"
  if req.strides.isEmpty then
    throw "certify_dp_model: strides must be non-empty"
  if req.embeddings.isEmpty then
    throw "certify_dp_model: embeddings must be non-empty"
  if req.fittings.isEmpty then
    throw "certify_dp_model: fittings must be non-empty"
  let rcutQ ← req.rcut.toRatChecked
  let rsQ ← req.rcut_smth.toRatChecked
  let rMinQ ← req.min_nbor_dist.toRatChecked
  if rMinQ ≤ 0 ∨ rsQ < 0 ∨ rcutQ ≤ rMinQ ∨ rcutQ ≤ rsQ then
    throw s!"certify_dp_model: invalid radial parameters r_min={rMinQ}, r_s={rsQ}, r_c={rcutQ}"
  if req.sel.isEmpty || !req.sel.any (· > 0) then
    throw "certify_dp_model: sel must be non-empty and contain at least one positive slot count"
  if req.ng == 0 || req.axis_neuron == 0 || (!req.is_se_r && req.axis_neuron > req.ng) then
    throw s!"certify_dp_model: invalid ng={req.ng}, axis_neuron={req.axis_neuron} (is_se_r={req.is_se_r})"
  let mu0MinQ ← req.davg0_min.toRatChecked
  let mu0MaxQ ← req.davg0_max.toRatChecked
  if mu0MinQ > mu0MaxQ then
    throw s!"certify_dp_model: inverted davg0 range [{mu0MinQ}, {mu0MaxQ}]"
  let sig0MinQ ← req.dstd0_min.toRatChecked
  if sig0MinQ ≤ 0 then
    throw s!"certify_dp_model: dstd0_min ({sig0MinQ}) must be strictly positive"
  let epsMachQ ← req.eps_mach.toRatChecked
  if epsMachQ < 0 then
    throw s!"certify_dp_model: eps_mach ({epsMachQ}) must be non-negative"
  let extraEpsQ ← req.extra_eps_mach.mapM RawRat.toRatChecked
  for eq in extraEpsQ do
    if eq < 0 then
      throw s!"certify_dp_model: extra_eps_mach ({eq}) must be non-negative"
  let embeddingsQ ← req.embeddings.mapM fun e =>
    e.toEmbeddingEntryRatChecked req.ng mu0MinQ mu0MaxQ sig0MinQ
  let expectedFitIn := if req.is_se_r then req.ng else req.ng * req.axis_neuron
  let fittingsQ ← req.fittings.mapM (fun net => do
    if net.isEmpty then
      throw "certify_dp_model: fitting network layer list must be non-empty"
    let decoded ← net.mapM RawFittingLayer.toFittingLayerRatChecked
    if h : 0 < decoded.size then
      if decoded[0].nIn != expectedFitIn then
        throw s!"certify_dp_model: fitting layer 0 n_in ({decoded[0].nIn}) != expected descriptor dim ({expectedFitIn})"
      let lastL := decoded[decoded.size - 1]
      if lastL.nOut != 1 then
        throw s!"certify_dp_model: fitting final layer n_out ({lastL.nOut}) must be 1"
      if lastL.activation != "none" && lastL.activation != "linear" then
        throw s!"certify_dp_model: fitting final layer activation ('{lastL.activation}') must be 'none' or 'linear'"
      if lastL.idt.isSome then
        throw "certify_dp_model: fitting final layer must not carry idt"
    for idx in [0 : decoded.size - 1] do
      if h1 : idx < decoded.size then
        if h2 : idx + 1 < decoded.size then
          if decoded[idx].nOut != decoded[idx + 1].nIn then
            throw s!"certify_dp_model: fitting layer {idx} n_out != layer {idx + 1} n_in"
    return decoded)
  if req.mixed_types_fitting then
    if fittingsQ.size != 1 then
      throw s!"certify_dp_model: mixed_types_fitting requires 1 fitting network (got {fittingsQ.size})"
  else
    for emb in embeddingsQ do
      if let some ti := emb.tiOwner then
        if ti ≥ fittingsQ.size then
          throw s!"certify_dp_model: embedding ti_owner ({ti}) out of bounds for {fittingsQ.size} fitting networks"
  let outScalesQ ← req.out_scales.mapM RawRat.toRatChecked
  if outScalesQ.size != fittingsQ.size then
    throw s!"certify_dp_model: out_scales length ({outScalesQ.size}) != fittings length ({fittingsQ.size})"
  let stridesQ ← req.strides.mapM RawRat.toRatChecked
  for ds in stridesQ do
    if ds ≤ 0 then
      throw s!"certify_dp_model: stride ({ds}) must be strictly positive"
  let tolOptQ ←
    match req.target_force_tol with
    | none => pure none
    | some t =>
      let tQ ← t.toRatChecked
      if tQ ≤ 0 then
        throw s!"certify_dp_model: target_force_tol ({tQ}) must be strictly positive"
      pure (some tQ)
  let fRmin := quinticSwitchDivRRat rsQ rcutQ rMinQ
  let mut sMinReq : Int := (-mu0MaxQ / sig0MinQ).floor
  let mut sExtReq : Int := ((fRmin - mu0MinQ) / sig0MinQ).ceil
  for emb in embeddingsQ do
    let sp1 := -emb.mu0Max / emb.sigmaR; let sp2 := -emb.mu0Max / emb.sigmaRMax
    let sp3 := -emb.mu0Min / emb.sigmaR; let sp4 := -emb.mu0Min / emb.sigmaRMax
    let spLo := min (min sp1 sp2) (min sp3 sp4)
    let spHi := max (max sp1 sp2) (max sp3 sp4)
    let hiR := max ((fRmin - emb.mu0Min) / emb.sigmaR) ((fRmin - emb.mu0Min) / emb.sigmaRMax)
    if spLo.floor < sMinReq then sMinReq := spLo.floor
    if spHi.ceil > sExtReq then sExtReq := spHi.ceil
    if hiR.ceil > sExtReq then sExtReq := hiR.ceil
  let sMinVal ←
    match req.s_min_override with
    | none => pure sMinReq
    | some sm =>
      if sm > sMinReq then
        throw s!"certify_dp_model: s_min ({sm}) exceeds required lower bound {sMinReq}"
      pure sm
  let sExtVal ←
    match req.s_ext_override with
    | none => pure (max (sMinVal + 1) sExtReq)
    | some se =>
      if se < sExtReq then
        throw s!"certify_dp_model: s_ext ({se}) is below required upper bound {sExtReq}"
      pure se
  if sExtVal ≤ sMinVal then
    throw s!"certify_dp_model: s_ext ({sExtVal}) must be strictly greater than s_min ({sMinVal})"
  let sExtQ : ℚ := (sExtVal : ℚ)
  let spanQ : ℚ := ((sExtVal - sMinVal : Int) : ℚ)
  for ds in stridesQ do
    if (spanQ / ds).den != 1 then
      throw s!"certify_dp_model: stride ({ds}) does not evenly divide span s_ext - s_min = {sExtVal - sMinVal}"
  match req.stride1, req.s_max with
  | none, none => pure ()
  | some _, none | none, some _ =>
    throw "certify_dp_model: stride1 and s_max must either both be provided or both omitted"
  | some ds1Raw, some sMaxRaw =>
    let ds1 ← ds1Raw.toRatChecked
    let sMax ← sMaxRaw.toRatChecked
    if ds1 ≤ 0 then
      throw s!"certify_dp_model: stride1 ({ds1}) must be strictly positive"
    if sMax ≤ sExtQ then
      throw s!"certify_dp_model: s_max ({sMax}) must be strictly greater than s_ext ({sExtVal})"
    if ((sMax - sExtQ) / ds1).den != 1 then
      throw s!"certify_dp_model: stride1 ({ds1}) does not evenly divide outer span s_max - s_ext = {sMax - sExtQ}"
  let spec : DPModelCertSpecRat := {
    isSeR := req.is_se_r
    rcut := rcutQ
    rcutSmth := rsQ
    minNborDist := rMinQ
    sMin := sMinVal
    sExt := sExtVal
    sel := req.sel
    ng := req.ng
    axisNeuron := req.axis_neuron
    subdivisions := req.subdivisions
    epsMach := epsMachQ
    mixedTypesFitting := req.mixed_types_fitting
    embeddings := embeddingsQ
    fittings := fittingsQ
    outScales := outScalesQ
    strides := stridesQ
    prec := prec
    depth := req.depth
  }
  let allCerts := certifyDPModelMultiEpsDyadic spec (#[epsMachQ] ++ extraEpsQ)
  let certs := allCerts.getD 0 #[]
  let encodeCertArr (arr : Array StrideCertResultRat) : Array Json :=
    arr.map fun c =>
      Json.mkObj [
        ("stride0", toJson (toRawRat c.stride0)),
        ("certified_force_bound", toJson (toRawRat c.certifiedForceBound)),
        ("truncation_force_bound", toJson (toRawRat c.truncationForceBound)),
        ("rounding_force_bound", toJson (toRawRat c.roundingForceBound)),
        ("naive_spectral_force_bound", toJson (toRawRat c.naiveSpectralForceBound))
      ]
  let certJsonArr := encodeCertArr certs
  let extraJsonArr := (allCerts.extract 1 allCerts.size).map (fun arr => Json.arr (encodeCertArr arr))
  let recJson : Json :=
    match tolOptQ with
    | none => Json.null
    | some tolQ =>
      Id.run do
        let mut bestStride : Option ℚ := none
        for c in certs do
          if c.certifiedForceBound ≤ tolQ then
            match bestStride with
            | none => bestStride := some c.stride0
            | some prev => if prev < c.stride0 then bestStride := some c.stride0
        match bestStride with
        | none => Json.null
        | some ds => toJson (toRawRat ds)
  return Json.mkObj [
    ("status", toJson "ok"),
    ("engine", toJson "LeanDP-Cert/TightForceBound-NativeTCB"),
    ("mode", toJson "certify_dp_model"),
    ("soundness_tier", toJson "executable_dyadic_from_verified_lemmas"),
    ("prec", toJson prec),
    ("depth", toJson req.depth),
    ("s_min", toJson sMinVal),
    ("s_ext", toJson sExtVal),
    ("recommended_stride0", recJson),
    ("results", Json.arr certJsonArr),
    ("extra_results", Json.arr extraJsonArr)
  ]

def handleResNetCertChecked (req : CertifyRequest) : Except String Json := do
  let prec ← checkDyadicPrec req.prec
  if req.intervals.isEmpty then
    throw "resnet_jet6: intervals must be non-empty"
  let layersQ ← req.layers.mapM RawTanhLayer.toLayerRatChecked
  validateTanhLayerChain layersQ "resnet_jet6"
  if h : 0 < layersQ.size then
    if layersQ[0].nIn != 1 then
      throw s!"resnet_jet6: first layer n_in ({layersQ[0].nIn}) must be 1"
  let intervalsQ ← req.intervals.mapM RawInterval.toIntervalChecked
  let fastLayers := layersQ.map fun l => compileTanhLayerDyadic l true prec
  let subResults := intervalsQ.map fun qI =>
    let I := IntervalDyadic.ofIntervalRat qI prec
    certifyChannelsFastOnInterval fastLayers I prec req.depth
  return Json.mkObj [
    ("status", toJson "ok"),
    ("engine", toJson "LeanDP-Cert/LeanCert-IntervalDyadic"),
    ("prec", toJson prec),
    ("depth", toJson req.depth),
    ("subintervals", Json.arr subResults)
  ]

def padLeftZero (s : String) (width : Nat) : String :=
  String.ofList (List.replicate (width - s.length) '0') ++ s

def ratToSci (q : ℚ) : String :=
  if q.num == 0 then "0.000000000000000e+00"
  else
    let sign := if q.num < 0 then "-" else ""
    Id.run do
      let mut num : Nat := q.num.natAbs
      let mut den : Nat := q.den
      let mut exp10 : Int := 0
      for _ in [0 : num.log2 + den.log2 + 16] do
        if num < den then num := num * 10; exp10 := exp10 - 1
        else if num ≥ 10 * den then den := den * 10; exp10 := exp10 + 1
        else break
      let p15 : Nat := 1000000000000000
      let mut scaled := (num * p15 + den / 2) / den
      if scaled ≥ 10 * p15 then scaled := scaled / 10; exp10 := exp10 + 1
      let es := if exp10 < 0 then "-" else "+"
      return s!"{sign}{scaled / p15}.{padLeftZero (toString (scaled % p15)) 15}e{es}{padLeftZero (toString exp10.natAbs) 2}"

structure RawVerifiedSeRRequest where
  emb_layers : Array RawTanhLayer
  emb_resnet : Bool
  fit_hidden : Array RawFittingLayer
  fit_last : RawFittingLayer
  out_scale : RawRat := { n := 1, d := 1 }
  ng : Nat
  sel : Nat
  rcut : RawRat
  rcut_smth : RawRat
  min_nbor_dist : RawRat
  mu0 : RawRat
  sigma_r : RawRat
  s_min : RawRat
  s_ext : RawRat
  stride0 : RawRat
  eps_mach : RawRat
  subdivisions : Nat := 64
  prec : Int := -53
  depth : Nat := 12

instance : FromJson RawVerifiedSeRRequest where
  fromJson? j := do
    return {
      emb_layers := ← j.getObjValAs? (Array RawTanhLayer) "emb_layers"
      emb_resnet := ← j.getObjValAs? Bool "emb_resnet"
      fit_hidden := ← j.getObjValAs? (Array RawFittingLayer) "fit_hidden"
      fit_last := ← j.getObjValAs? RawFittingLayer "fit_last"
      out_scale := ← getOptField j "out_scale" ({ n := 1, d := 1 } : RawRat)
      ng := ← j.getObjValAs? Nat "ng"
      sel := ← j.getObjValAs? Nat "sel"
      rcut := ← j.getObjValAs? RawRat "rcut"
      rcut_smth := ← j.getObjValAs? RawRat "rcut_smth"
      min_nbor_dist := ← j.getObjValAs? RawRat "min_nbor_dist"
      mu0 := ← j.getObjValAs? RawRat "mu0"
      sigma_r := ← j.getObjValAs? RawRat "sigma_r"
      s_min := ← j.getObjValAs? RawRat "s_min"
      s_ext := ← j.getObjValAs? RawRat "s_ext"
      stride0 := ← j.getObjValAs? RawRat "stride0"
      eps_mach := ← j.getObjValAs? RawRat "eps_mach"
      subdivisions := ← getOptField j "subdivisions" 64
      prec := ← getOptField j "prec" (-53)
      depth := ← getOptField j "depth" 12
    }

def handleVerifiedSeRCertChecked (req : RawVerifiedSeRRequest) : Except String Json := do
  let prec ← checkDyadicPrec req.prec
  if req.subdivisions == 0 then throw "certify_se_r_verified: subdivisions must be positive"
  if req.sel == 0 then throw "certify_se_r_verified: sel must be positive"
  if req.ng == 0 then throw "certify_se_r_verified: ng must be positive"
  let embQ ← req.emb_layers.mapM RawTanhLayer.toLayerRatChecked
  validateTanhLayerChain embQ "certify_se_r_verified.emb_layers"
  if h : 0 < embQ.size then
    if embQ[0].nIn != 1 then
      throw s!"certify_se_r_verified: emb_layers[0].n_in ({embQ[0].nIn}) must be 1"
    if embQ[embQ.size - 1].nOut != req.ng then
      throw s!"certify_se_r_verified: emb_layers last n_out ({embQ[embQ.size - 1].nOut}) != ng ({req.ng})"
  let fitHidQ ← req.fit_hidden.mapM RawFittingLayer.toFittingLayerRatChecked
  let mut prevDim := req.ng
  for idx in [0 : fitHidQ.size] do
    if h : idx < fitHidQ.size then
      let l := fitHidQ[idx]
      if l.nIn != prevDim then
        throw s!"certify_se_r_verified: fit_hidden[{idx}].n_in ({l.nIn}) != expected ({prevDim})"
      if l.activation != "tanh" then
        throw s!"certify_se_r_verified: fit_hidden[{idx}].activation ('{l.activation}') must be 'tanh'"
      prevDim := l.nOut
  let fitLastQ ← req.fit_last.toFittingLayerRatChecked
  if fitLastQ.nIn != prevDim then
    throw s!"certify_se_r_verified: fit_last.n_in ({fitLastQ.nIn}) != expected ({prevDim})"
  if fitLastQ.nOut != 1 then
    throw s!"certify_se_r_verified: fit_last.n_out ({fitLastQ.nOut}) must be 1"
  if fitLastQ.idt.isSome then
    throw "certify_se_r_verified: fit_last.idt must be absent/null"
  if fitLastQ.activation != "none" && fitLastQ.activation != "linear" then
    throw s!"certify_se_r_verified: fit_last.activation ('{fitLastQ.activation}') must be 'none' or 'linear'"
  let outScaleQ ← req.out_scale.toRatChecked
  let rcutQ ← req.rcut.toRatChecked
  let rsQ ← req.rcut_smth.toRatChecked
  let rMinQ ← req.min_nbor_dist.toRatChecked
  let mu0Q ← req.mu0.toRatChecked
  let sigRQ ← req.sigma_r.toRatChecked
  let sMinQ ← req.s_min.toRatChecked
  let sExtQ ← req.s_ext.toRatChecked
  let stride0Q ← req.stride0.toRatChecked
  let epsMachQ ← req.eps_mach.toRatChecked
  if rMinQ ≤ 0 then throw s!"certify_se_r_verified: min_nbor_dist ({rMinQ}) must be > 0"
  if sigRQ ≤ 0 then throw s!"certify_se_r_verified: sigma_r ({sigRQ}) must be > 0"
  if stride0Q ≤ 0 then throw s!"certify_se_r_verified: stride0 ({stride0Q}) must be > 0"
  if epsMachQ < 0 then throw s!"certify_se_r_verified: eps_mach ({epsMachQ}) must be >= 0"
  let spec : SeRCertSpecRat := {
    embLayers := embQ.toList, embResnet := req.emb_resnet,
    fitHidden := fitHidQ.toList, fitLast := fitLastQ, outScale := outScaleQ,
    ng := req.ng, sel := req.sel, rcut := rcutQ, rcutSmth := rsQ, minNborDist := rMinQ,
    mu0 := mu0Q, sigR := sigRQ, sMin := sMinQ, sExt := sExtQ,
    stride0 := stride0Q, epsMach := epsMachQ,
    subdivisions := req.subdivisions, prec := prec, depth := req.depth
  }
  let bound ← certifySeRFunctional spec
  return Json.mkObj [
    ("status", toJson "ok"),
    ("engine", toJson "LeanDP-Cert/VerifiedSeRCertifier-NativeTCB"),
    ("mode", toJson "certify_se_r_verified"),
    ("soundness_tier", toJson "proved_parametric_end_to_end_compcert_style"),
    ("theorem", toJson "LeanDP.Cert.certifySeRFunctional_sound"),
    ("prec", toJson prec),
    ("depth", toJson req.depth),
    ("certified_force_bound", toJson s!"{bound.num}/{bound.den}"),
    ("certified_force_bound_sci", toJson (ratToSci bound)),
    ("explicit_assumptions", toJson (#[
      "finite_cluster_no_pbc", "r_ij_ge_min_nbor_dist", "no_neighbor_overflow",
      "env_protection_0", "use_exp_switch_false", "exact_real_horner_and_force",
      "knot_perturbation_le_eps_Mk", "lean_compiler_and_json_tcb"
    ] : Array String))
  ]

def errorJson (err : String) : Json :=
  Json.mkObj [("status", toJson "error"), ("error", toJson err)]

def handleCertifyJson (input : String) : Json :=
  let res : Except String Json := do
    let j ← Json.parse input
    let modeStr ← getOptField j "mode" "resnet_jet6"
    if modeStr == "certify_dp_model" then
      let req ← fromJson? (α := RawDPModelCertRequest) j
      handleDPModelCertChecked req
    else if modeStr == "certify_dpa4c" then
      let req ← fromJson? (α := RawDPA4CCertRequest) j
      handleDPA4CCertChecked req
    else if modeStr == "certify_se_r_verified" then
      let req ← fromJson? (α := RawVerifiedSeRRequest) j
      handleVerifiedSeRCertChecked req
    else if modeStr == "resnet_jet6" then
      let req ← fromJson? (α := CertifyRequest) j
      handleResNetCertChecked req
    else
      throw s!"unknown certification mode: '{modeStr}'"
  match res with
  | .ok out => out
  | .error err => errorJson err

def runSelfTest : Json :=
  let layer1 : TanhLayerRat :=
    { nIn := 1
      nOut := 2
      weight := #[#[1 / 2, -3 / 4]]
      bias := #[1 / 10, -1 / 5] }
  let layer2 : TanhLayerRat :=
    { nIn := 2
      nOut := 4
      weight := #[#[2 / 5, -1 / 3, 1 / 4, 1 / 2], #[-1 / 4, 3 / 5, -1 / 2, 1 / 5]]
      bias := #[0, 1 / 20, -1 / 20, 0] }
  let I := IntervalDyadic.ofIntervalRat ⟨0, 1 / 10, by norm_num⟩ (-53)
  let (m0, m6) := certifyTanhResNetSubinterval #[layer1, layer2] I (-53) 16
  Json.mkObj [
    ("status", toJson "ok"),
    ("engine", toJson "LeanDP-Cert/TightForceBound-NativeTCB"),
    ("mode", toJson "self-test"),
    ("m0_linf_bound", toJson (toRawRat m0)),
    ("m6_linf_bound", toJson (toRawRat m6))
  ]

end LeanDP.Exe

def exitCodeForResponse (resp : Lean.Json) : UInt32 :=
  match resp.getObjValAs? String "status" with
  | .ok "ok" => 0
  | _ => 1

def main (args : List String) : IO UInt32 := do
  match args with
  | ["--stdin"] =>
    let stdin ← IO.getStdin
    let payload ← stdin.readToEnd
    let resp := LeanDP.Exe.handleCertifyJson payload
    IO.println resp.compress
    return exitCodeForResponse resp
  | ["--json", payload] =>
    let resp := LeanDP.Exe.handleCertifyJson payload
    IO.println resp.compress
    return exitCodeForResponse resp
  | [] | ["--self-test"] =>
    let resp := LeanDP.Exe.runSelfTest
    IO.println resp.compress
    return 0
  | _ =>
    let resp := LeanDP.Exe.errorJson s!"unsupported CLI arguments: {args}"
    IO.println resp.compress
    return 1
