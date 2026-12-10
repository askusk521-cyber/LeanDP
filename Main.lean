/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import Lean.Data.Json
public import LeanDP

/-!
# `leandp-cert`: Executable Formal Dyadic 6-Jet Certifier Backed by `LeanCert`

Exposes `LeanDP.Cert`'s formally verified dyadic 6th-order Riccati Taylor-jet propagator
(`varJet6Dyadic`, `propagateTanhLayerDyadic`, `sixthDerivDyadic`, `maxAbsRatOfDyadic`) over
JSON I/O so `LeanDP-Bridge` can cross-check or directly invoke the Lean 4 kernel arithmetic on
real `.dp` residual `tanh` embedding networks.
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

def certifyChannelsOnInterval (layers : Array TanhLayerRat) (I : IntervalDyadic)
    (prec : Int) (depth : Nat) : Json :=
  Id.run do
    let mut h : Array DyadicJet6Pack := #[varJet6Pack I prec]
    for layer in layers do
      h := propagateTanhLayerPack layer h prec depth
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

def handleCertifyJson (input : String) : Json :=
  match Json.parse input >>= fromJson? (α := CertifyRequest) with
  | .error err =>
    Json.mkObj [("status", toJson "error"), ("error", toJson err)]
  | .ok req =>
    let prec := if req.prec ≤ 0 then req.prec else -53
    let layers := req.layers.map RawTanhLayer.toLayerRat
    let subResults := req.intervals.map fun rawI =>
      let I := IntervalDyadic.ofIntervalRat rawI.toInterval prec
      certifyChannelsOnInterval layers I prec req.depth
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
    ("engine", toJson "LeanDP-Cert/LeanCert-IntervalDyadic"),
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
