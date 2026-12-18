/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import Lean.Data.Json
public import LeanDP

/-!
# `leandp-cert`: Fail-Closed Native Compiled Formal Certifier (`LeanDP-Cert` & `LeanCert`)

Exposes three JSON certification protocols over `--stdin` / `--json` with strict **Fail-Closed**
deserialization (zero silent `0` or `[0, 0]` fallbacks on malformed denominators, inverted
intervals, positive dyadic exponents, or mismatched tensor dimensions):

1. **Channel 6-Jet Mode (`mode = "resnet_jet6"`)**: Evaluates `LeanDP.Cert`'s formally verified
   dyadic 6th-order Riccati Taylor-jet propagator across arbitrary subinterval lists.
2. **End-to-End `.dp` Model Mode (`mode = "certify_dp_model"`)**: Executes the tightened
   force-error certification pipeline (`certifyDPModelStridesDyadic`) inside compiled Lean 4
   machine code with zero Python numerical arithmetic in the Trusted Computing Base (TCB).
3. **`DPA-4c` Radial Spline Mode (`mode = "certify_dpa4c"`)**: Executes `certifyDPA4CStridesDyadic`
   across `Bessel`/`Gaussian` + `SwiGLUMLP` radial branches with low-rank SVD and `fp64→fp32`
   Horner bounds.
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

structure RawEmbeddingEntry where
  ti_owner : Option Nat := none
  layers : Array RawTanhLayer
  resnet : Bool := true
  mu0 : RawRat
  sigma_r : RawRat
  sigma_a : RawRat

instance : FromJson RawEmbeddingEntry where
  fromJson? j := do
    let ti_owner ←
      match j.getObjVal? "ti_owner" with
      | .error _ => pure none
      | .ok Json.null => pure none
      | .ok v => some <$> fromJson? (α := Nat) v
    let layers ← j.getObjValAs? (Array RawTanhLayer) "layers"
    let resnet ←
      match j.getObjVal? "resnet" with
      | .error _ => pure true
      | .ok v => fromJson? (α := Bool) v
    let mu0 ← j.getObjValAs? RawRat "mu0"
    let sigma_r ← j.getObjValAs? RawRat "sigma_r"
    let sigma_a ← j.getObjValAs? RawRat "sigma_a"
    return { ti_owner, layers, resnet, mu0, sigma_r, sigma_a }

def RawEmbeddingEntry.toEmbeddingEntryRatChecked (raw : RawEmbeddingEntry) (isSeR : Bool) :
    Except String EmbeddingEntryRat := do
  let layersQ ← raw.layers.mapM RawTanhLayer.toLayerRatChecked
  validateTanhLayerChain layersQ "RawEmbeddingEntry"
  let mu0Q ← raw.mu0.toRatChecked
  let sigRQ ← raw.sigma_r.toRatChecked
  let sigAQ ← raw.sigma_a.toRatChecked
  if sigRQ ≤ 0 then
    throw s!"RawEmbeddingEntry: sigma_r ({sigRQ}) must be strictly positive"
  if !isSeR && sigAQ ≤ 0 then
    throw s!"RawEmbeddingEntry: sigma_a ({sigAQ}) must be strictly positive for angular descriptors"
  return {
    tiOwner := raw.ti_owner
    layers := layersQ
    resnet := raw.resnet
    mu0 := mu0Q
    sigmaR := sigRQ
    sigmaA := sigAQ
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
      s_min_override, s_ext_override, sel, ng, axis_neuron, subdivisions, eps_mach,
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
  output_layer : RawLinearNoBias
  output_scale : RawRat
  mode_head : Option RawLinearNoBias := none
  residual_output_layer : Option RawLinearNoBias := none
  pair_scale_max : RawRat
  readout_and_fit_lip : RawRat
  envelope_deriv_max : RawRat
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
    let output_layer ← j.getObjValAs? RawLinearNoBias "output_layer"
    let output_scale ← j.getObjValAs? RawRat "output_scale"
    let mode_head ← getOptFieldNone j "mode_head"
    let residual_output_layer ← getOptFieldNone j "residual_output_layer"
    let pair_scale_max ← j.getObjValAs? RawRat "pair_scale_max"
    let readout_and_fit_lip ← j.getObjValAs? RawRat "readout_and_fit_lip"
    let envelope_deriv_max ← j.getObjValAs? RawRat "envelope_deriv_max"
    let angular_lip ← j.getObjValAs? RawRat "angular_lip"
    let low_rank_delta0 ← getOptField j "low_rank_delta0" (#[] : Array RawRat)
    let low_rank_delta1 ← getOptField j "low_rank_delta1" (#[] : Array RawRat)
    let low_rank_delta2 ← getOptField j "low_rank_delta2" (#[] : Array RawRat)
    let eps_fp32 ← getOptField j "eps_fp32" ({ n := 1, d := 16777216 } : RawRat)
    let eps_fp64 ← getOptField j "eps_fp64" ({ n := 1, d := 9007199254740992 } : RawRat)
    let horner_factor ← getOptField j "horner_factor" ({ n := 5, d := 1 } : RawRat)
    let subdivisions ← getOptField j "subdivisions" 1024
    let strides ← j.getObjValAs? (Array RawRat) "strides"
    let target_force_tol ← getOptFieldNone j "target_force_tol"
    let prec ← getOptField j "prec" (-53)
    let depth ← getOptField j "depth" 14
    return {
      rcut, min_nbor_dist, n_nbor_max, is_bessel, freqs, gaussian_coeff,
      hidden_layers, output_layer, output_scale, mode_head, residual_output_layer,
      pair_scale_max, readout_and_fit_lip, envelope_deriv_max, angular_lip,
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
  let rcutQ ← req.rcut.toRatChecked
  let rMinQ ← req.min_nbor_dist.toRatChecked
  if rcutQ ≤ 0 ∨ rMinQ < 0 ∨ rcutQ ≤ rMinQ then
    throw s!"certify_dpa4c: invalid radial domain r_min={rMinQ}, rcut={rcutQ}"
  let freqsQ ← req.freqs.mapM RawRat.toRatChecked
  let gaussQ ← req.gaussian_coeff.toRatChecked
  let hiddenQ ← req.hidden_layers.mapM RawLinearNoBias.toLinearRatChecked
  let outLayerQ ← req.output_layer.toLinearRatChecked
  let outScaleQ ← req.output_scale.toRatChecked
  let modeHeadQ ←
    match req.mode_head with
    | none => pure none
    | some mh => some <$> mh.toLinearRatChecked
  let resOutLayerQ ←
    match req.residual_output_layer with
    | none => pure none
    | some rl => some <$> rl.toLinearRatChecked
  let pairScaleQ ← req.pair_scale_max.toRatChecked
  let fitLipQ ← req.readout_and_fit_lip.toRatChecked
  let envDerQ ← req.envelope_deriv_max.toRatChecked
  let angLipQ ← req.angular_lip.toRatChecked
  let lr0Q ← req.low_rank_delta0.mapM RawRat.toRatChecked
  let lr1Q ← req.low_rank_delta1.mapM RawRat.toRatChecked
  let lr2Q ← req.low_rank_delta2.mapM RawRat.toRatChecked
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
    outputScale := outScaleQ
    modeHead := modeHeadQ
    residualOutputLayer := resOutLayerQ
    pairScaleMax := pairScaleQ
    readoutAndFitLip := fitLipQ
    envelopeDerivMax := envDerQ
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
  let embeddingsQ ← req.embeddings.mapM (fun e => e.toEmbeddingEntryRatChecked req.is_se_r)
  let fittingsQ ← req.fittings.mapM (fun net => do
    if net.isEmpty then
      throw "certify_dp_model: fitting network layer list must be non-empty"
    let decoded ← net.mapM RawFittingLayer.toFittingLayerRatChecked
    for idx in [0 : decoded.size - 1] do
      if h1 : idx < decoded.size then
        if h2 : idx + 1 < decoded.size then
          if decoded[idx].nOut != decoded[idx + 1].nIn then
            throw s!"certify_dp_model: fitting layer {idx} n_out != layer {idx + 1} n_in"
    return decoded)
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
  let sMinComputed : Int := (-mu0MaxQ / sig0MinQ).floor
  let fRmin := quinticSwitchDivRRat rsQ rcutQ rMinQ
  let sExtComputed : Int := ((fRmin - mu0MinQ) / sig0MinQ).ceil
  let sMinVal := req.s_min_override.getD sMinComputed
  let sExtRaw := req.s_ext_override.getD (max (sMinVal + 1) sExtComputed)
  if sExtRaw ≤ sMinVal then
    throw s!"certify_dp_model: s_ext ({sExtRaw}) must be strictly greater than s_min ({sMinVal})"
  let sExtVal := sExtRaw
  let spanQ : ℚ := ((sExtVal - sMinVal : Int) : ℚ)
  for ds in stridesQ do
    if (spanQ / ds).den != 1 then
      throw s!"certify_dp_model: stride ({ds}) does not evenly divide span s_ext - s_min = {sExtVal - sMinVal}"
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
