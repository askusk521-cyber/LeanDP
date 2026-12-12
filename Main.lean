/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import Lean.Data.Json
public import LeanDP

/-!
# `leandp-cert`: Native Compiled Formal Certifier Backed by `LeanDP-Cert` & `LeanCert`

Exposes two JSON certification protocols over `--stdin` / `--json`:
1. **Channel 6-Jet Mode (`CertifyRequest`)**: Evaluates `LeanDP.Cert`'s formally verified dyadic
   6th-order Riccati Taylor-jet propagator across arbitrary subinterval lists.
2. **End-to-End `.dp` Model Mode (`mode = "certify_dp_model"`)**: Executes the entire tightened
   force-error certification pipeline (`certifyDPModelStridesDyadic`) inside compiled Lean 4
   machine code—computing `s_min`/`s_ext`, 6-jet embeddings, monotone environment subinterval
   bounds, $p = 4$ iterated Gram squaring operator norms, center–radius `FittingNet` Jacobians,
   `se_e2_a` tensor unfoldings, and 4-shell Delsarte SOS + hemisphere vector resultants with zero
   Python numerical arithmetic in the Trusted Computing Base (TCB).
-/

@[expose] public section

namespace LeanDP.Exe

open Lean LeanCert.Core LeanDP.Cert

structure RawRat where
  n : Int
  d : Nat
  deriving Repr, Inhabited

instance : FromJson RawRat where
  fromJson? j := do
    let n ← j.getObjValAs? Int "n"
    let d ← j.getObjValAs? Nat "d"
    return { n, d }

instance : ToJson RawRat where
  toJson r := Json.mkObj [("n", toJson r.n), ("d", toJson r.d)]

def RawRat.toRat (r : RawRat) : ℚ :=
  if r.d = 0 then 0 else r.n / r.d

def toRawRat (q : ℚ) : RawRat :=
  { n := q.num, d := q.den }

structure RawInterval where
  lo : RawRat
  hi : RawRat
  deriving Repr, Inhabited

instance : FromJson RawInterval where
  fromJson? j := do
    let lo ← j.getObjValAs? RawRat "lo"
    let hi ← j.getObjValAs? RawRat "hi"
    return { lo, hi }

def RawInterval.toInterval (r : RawInterval) : IntervalRat :=
  let lo := r.lo.toRat
  let hi := r.hi.toRat
  if h : lo ≤ hi then { lo := lo, hi := hi, le := h } else IntervalRat.singleton 0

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
    let idt : Option (Array RawRat) :=
      match j.getObjValAs? (Array RawRat) "idt" with
      | .ok arr => some arr
      | .error _ => none
    return { n_in, n_out, weight, bias, idt }

def RawTanhLayer.toLayerRat (raw : RawTanhLayer) : TanhLayerRat :=
  { nIn := raw.n_in
    nOut := raw.n_out
    weight := raw.weight.map (fun row => row.map RawRat.toRat)
    bias := raw.bias.map RawRat.toRat
    idt := raw.idt.map (fun arr => arr.map RawRat.toRat) }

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
    let idt : Option (Array RawRat) :=
      match j.getObjValAs? (Array RawRat) "idt" with
      | .ok arr => some arr
      | .error _ => none
    let resnet : Bool :=
      match j.getObjValAs? Bool "resnet" with
      | .ok b => b
      | .error _ => true
    let activation : String :=
      match j.getObjValAs? String "activation" with
      | .ok s => s
      | .error _ => "tanh"
    return { n_in, n_out, weight, bias, idt, resnet, activation }

def RawFittingLayer.toFittingLayerRat (raw : RawFittingLayer) : FittingLayerRat :=
  { nIn := raw.n_in
    nOut := raw.n_out
    weight := raw.weight.map (fun row => row.map RawRat.toRat)
    bias := raw.bias.map RawRat.toRat
    idt := raw.idt.map (fun arr => arr.map RawRat.toRat)
    resnet := raw.resnet
    activation := raw.activation }

structure RawEmbeddingEntry where
  ti_owner : Option Nat := none
  layers : Array RawTanhLayer
  resnet : Bool := true
  mu0 : RawRat
  sigma_r : RawRat
  sigma_a : RawRat

instance : FromJson RawEmbeddingEntry where
  fromJson? j := do
    let ti_owner : Option Nat :=
      match j.getObjValAs? Nat "ti_owner" with
      | .ok t => some t
      | .error _ => none
    let layers ← j.getObjValAs? (Array RawTanhLayer) "layers"
    let resnet : Bool :=
      match j.getObjValAs? Bool "resnet" with
      | .ok b => b
      | .error _ => true
    let mu0 ← j.getObjValAs? RawRat "mu0"
    let sigma_r ← j.getObjValAs? RawRat "sigma_r"
    let sigma_a ← j.getObjValAs? RawRat "sigma_a"
    return { ti_owner, layers, resnet, mu0, sigma_r, sigma_a }

def RawEmbeddingEntry.toEmbeddingEntryRat (raw : RawEmbeddingEntry) : EmbeddingEntryRat :=
  { tiOwner := raw.ti_owner
    layers := raw.layers.map RawTanhLayer.toLayerRat
    resnet := raw.resnet
    mu0 := raw.mu0.toRat
    sigmaR := raw.sigma_r.toRat
    sigmaA := raw.sigma_a.toRat }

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
    let s_min_override : Option Int :=
      match j.getObjValAs? Int "s_min" with
      | .ok v => some v
      | .error _ => none
    let s_ext_override : Option Int :=
      match j.getObjValAs? Int "s_ext" with
      | .ok v => some v
      | .error _ => none
    let sel ← j.getObjValAs? (Array Nat) "sel"
    let ng ← j.getObjValAs? Nat "ng"
    let axis_neuron ← j.getObjValAs? Nat "axis_neuron"
    let subdivisions : Nat :=
      match j.getObjValAs? Nat "subdivisions" with
      | .ok s => s
      | .error _ => 256
    let eps_mach ← j.getObjValAs? RawRat "eps_mach"
    let mixed_types_fitting : Bool :=
      match j.getObjValAs? Bool "mixed_types_fitting" with
      | .ok b => b
      | .error _ => false
    let embeddings ← j.getObjValAs? (Array RawEmbeddingEntry) "embeddings"
    let fittings ← j.getObjValAs? (Array (Array RawFittingLayer)) "fittings"
    let out_scales ← j.getObjValAs? (Array RawRat) "out_scales"
    let strides ← j.getObjValAs? (Array RawRat) "strides"
    let target_force_tol : Option RawRat :=
      match j.getObjValAs? RawRat "target_force_tol" with
      | .ok t => some t
      | .error _ => none
    let prec : Int :=
      match j.getObjValAs? Int "prec" with
      | .ok p => p
      | .error _ => -53
    let depth : Nat :=
      match j.getObjValAs? Nat "depth" with
      | .ok d => d
      | .error _ => 12
    return {
      is_se_r, rcut, rcut_smth, min_nbor_dist, davg0_min, davg0_max, dstd0_min,
      s_min_override, s_ext_override, sel, ng, axis_neuron, subdivisions, eps_mach,
      mixed_types_fitting, embeddings, fittings, out_scales, strides, target_force_tol,
      prec, depth
    }

structure CertifyRequest where
  prec : Int := -53
  depth : Nat := 16
  intervals : Array RawInterval
  layers : Array RawTanhLayer

instance : FromJson CertifyRequest where
  fromJson? j := do
    let prec : Int :=
      match j.getObjValAs? Int "prec" with
      | .ok p => p
      | .error _ => -53
    let depth : Nat :=
      match j.getObjValAs? Nat "depth" with
      | .ok d => d
      | .error _ => 16
    let intervals ← j.getObjValAs? (Array RawInterval) "intervals"
    let layers ← j.getObjValAs? (Array RawTanhLayer) "layers"
    return { prec, depth, intervals, layers }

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

def handleDPModelCert (req : RawDPModelCertRequest) : Json :=
  let prec := if req.prec ≤ 0 then req.prec else -53
  let rcutQ := req.rcut.toRat
  let rsQ := req.rcut_smth.toRat
  let rMinQ := req.min_nbor_dist.toRat
  let mu0MinQ := req.davg0_min.toRat
  let mu0MaxQ := req.davg0_max.toRat
  let sig0MinQ := if 0 < req.dstd0_min.toRat then req.dstd0_min.toRat else 1
  let sMinComputed : Int := (-mu0MaxQ / sig0MinQ).floor
  let fRmin := quinticSwitchDivRRat rsQ rcutQ rMinQ
  let sExtComputed : Int := ((fRmin - mu0MinQ) / sig0MinQ).ceil
  let sMinVal := req.s_min_override.getD sMinComputed
  let sExtVal := max (sMinVal + 1) (req.s_ext_override.getD sExtComputed)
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
    epsMach := req.eps_mach.toRat
    mixedTypesFitting := req.mixed_types_fitting
    embeddings := req.embeddings.map RawEmbeddingEntry.toEmbeddingEntryRat
    fittings := req.fittings.map (fun arr => arr.map RawFittingLayer.toFittingLayerRat)
    outScales := req.out_scales.map RawRat.toRat
    strides := req.strides.map RawRat.toRat
    prec := prec
    depth := req.depth
  }
  let certs := certifyDPModelStridesDyadic spec
  let certJsonArr := certs.map fun c =>
    Json.mkObj [
      ("stride0", toJson (toRawRat c.stride0)),
      ("certified_force_bound", toJson (toRawRat c.certifiedForceBound)),
      ("truncation_force_bound", toJson (toRawRat c.truncationForceBound)),
      ("rounding_force_bound", toJson (toRawRat c.roundingForceBound)),
      ("naive_spectral_force_bound", toJson (toRawRat c.naiveSpectralForceBound))
    ]
  -- Optionally select largest stride0 meeting target_force_tol directly inside Lean 4:
  let recJson : Json :=
    match req.target_force_tol with
    | none => Json.null
    | some tolRaw =>
      let tolQ := tolRaw.toRat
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
  Json.mkObj [
    ("status", toJson "ok"),
    ("engine", toJson "LeanDP-Cert/TightForceBound-NativeTCB"),
    ("mode", toJson "certify_dp_model"),
    ("prec", toJson prec),
    ("depth", toJson req.depth),
    ("s_min", toJson sMinVal),
    ("s_ext", toJson sExtVal),
    ("recommended_stride0", recJson),
    ("results", Json.arr certJsonArr)
  ]

def handleCertifyJson (input : String) : Json :=
  match Json.parse input with
  | .error err =>
    Json.mkObj [("status", toJson "error"), ("error", toJson err)]
  | .ok j =>
    let modeStr : String :=
      match j.getObjValAs? String "mode" with
      | .ok m => m
      | .error _ => "resnet_jet6"
    if modeStr == "certify_dp_model" then
      match fromJson? (α := RawDPModelCertRequest) j with
      | .error err => Json.mkObj [("status", toJson "error"), ("error", toJson err)]
      | .ok req => handleDPModelCert req
    else
      match fromJson? (α := CertifyRequest) j with
      | .error err =>
        Json.mkObj [("status", toJson "error"), ("error", toJson err)]
      | .ok req =>
        let prec := if req.prec ≤ 0 then req.prec else -53
        let fastLayers := req.layers.map fun l =>
          compileTanhLayerDyadic l.toLayerRat true prec
        let subResults := req.intervals.map fun rawI =>
          let I := IntervalDyadic.ofIntervalRat rawI.toInterval prec
          certifyChannelsFastOnInterval fastLayers I prec req.depth
        Json.mkObj [
          ("status", toJson "ok"),
          ("engine", toJson "LeanDP-Cert/LeanCert-IntervalDyadic"),
          ("prec", toJson prec),
          ("depth", toJson req.depth),
          ("subintervals", Json.arr subResults)
        ]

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

def main (args : List String) : IO UInt32 := do
  match args with
  | ["--stdin"] =>
    let stdin ← IO.getStdin
    let payload ← stdin.readToEnd
    let resp := LeanDP.Exe.handleCertifyJson payload
    IO.println resp.compress
    return 0
  | ["--json", payload] =>
    let resp := LeanDP.Exe.handleCertifyJson payload
    IO.println resp.compress
    return 0
  | _ =>
    let resp := LeanDP.Exe.runSelfTest
    IO.println resp.compress
    return 0
