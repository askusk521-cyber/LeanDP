/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanDP.Cert.DyadicRoots
public import LeanDP.Cert.MatrixNorms
public import LeanDP.Cert.SphericalPacking
public import LeanDP.Cert.EnvMatBounds

/-!
# Native Pre-Compiled Dyadic 6-Jet & End-to-End `.dp` Stride Certifier (`LeanDP-Cert`)

## Physical & Upstream Grounding
- **Upstream Anchor**: End-to-end `dp compress` force error pipeline across
  `deepmd/utils/tabulate.py::BaseTabulate`, `deepmd/dpmodel/descriptor/se_e2_a.py`,
  `deepmd/dpmodel/descriptor/se_r.py`, and `deepmd/dpmodel/fitting/ener_fitting.py` (`deepmd-kit` v3.2.1).
- **Tensor & Precision Convention**: Pre-transposed `n_out × n_in` `IntervalDyadic` weight matrices
  at explicit precision `prec ≤ 0` (`-53` default) with doubling residual `[x, x]` when
  `n_out = 2 * n_in`; decouples $O(\Delta s^5)$ Peano truncation from $O(\epsilon_{\text{mach}} M_0 / \Delta s)$
  finite-difference rounding.
- **Physical Units**: Output `certifiedForceBound`, `truncationForceBound`, and `roundingForceBound`
  are exact rationals (`ℚ`) in `eV/Å`.
- **Pre-Gates**: Static `.dp` well-formedness gates `G1–G4` and `BaseTabulate` rational stride
  divisibility $(s_{\text{ext}} - s_{\min})/\Delta s_1 \in \mathbb{N}^+$.
-/

@[expose] public section

namespace LeanDP.Cert

open Set LeanCert.Core LeanDP.Spec

/-! ## Part 7: Fast Pre-Converted Dyadic Networks, Gram Operator Norm, & Full `.dp` Certifier -/

/-- Pre-converted dyadic `tanh` embedding layer eliminating redundant `ℚ → IntervalDyadic`
conversions across the 256-subinterval loop. -/
structure TanhLayerDyadic where
  nIn : ℕ
  nOut : ℕ
  weightT : Array (Array IntervalDyadic)  -- shape `nOut × nIn` for cache-local dot product
  bias : Array DyadicJet6Pack
  idt : Option (Array IntervalDyadic) := none
  resnet : Bool := true

def scaleJet6PackDyadic (w : IntervalDyadic) (A : DyadicJet6Pack) (prec : Int := -53) :
    DyadicJet6Pack :=
  ⟨(IntervalDyadic.mulFast w A.c0).roundOut prec, (IntervalDyadic.mulFast w A.c1).roundOut prec,
   (IntervalDyadic.mulFast w A.c2).roundOut prec, (IntervalDyadic.mulFast w A.c3).roundOut prec,
   (IntervalDyadic.mulFast w A.c4).roundOut prec, (IntervalDyadic.mulFast w A.c5).roundOut prec,
   (IntervalDyadic.mulFast w A.c6).roundOut prec⟩

def addMulFastJet6PackUnrounded (acc : DyadicJet6Pack) (w : IntervalDyadic)
    (A : DyadicJet6Pack) : DyadicJet6Pack :=
  ⟨IntervalDyadic.add acc.c0 (IntervalDyadic.mulFast w A.c0),
   IntervalDyadic.add acc.c1 (IntervalDyadic.mulFast w A.c1),
   IntervalDyadic.add acc.c2 (IntervalDyadic.mulFast w A.c2),
   IntervalDyadic.add acc.c3 (IntervalDyadic.mulFast w A.c3),
   IntervalDyadic.add acc.c4 (IntervalDyadic.mulFast w A.c4),
   IntervalDyadic.add acc.c5 (IntervalDyadic.mulFast w A.c5),
   IntervalDyadic.add acc.c6 (IntervalDyadic.mulFast w A.c6)⟩

def roundJet6Pack (A : DyadicJet6Pack) (prec : Int := -53) : DyadicJet6Pack :=
  ⟨A.c0.roundOut prec, A.c1.roundOut prec, A.c2.roundOut prec, A.c3.roundOut prec,
   A.c4.roundOut prec, A.c5.roundOut prec, A.c6.roundOut prec⟩

def compileTanhLayerDyadic (layer : TanhLayerRat) (resnet : Bool := true) (prec : Int := -53) :
    TanhLayerDyadic :=
  Id.run do
    let mut wT : Array (Array IntervalDyadic) := Array.mkEmpty layer.nOut
    let mut bP : Array DyadicJet6Pack := Array.mkEmpty layer.nOut
    for j in [0:layer.nOut] do
      let mut col : Array IntervalDyadic := Array.mkEmpty layer.nIn
      for i in [0:layer.nIn] do
        let row := layer.weight.getD i #[]
        col := col.push (ratIntervalDyadic (row.getD j 0) prec)
      wT := wT.push col
      bP := bP.push (constJet6Pack (layer.bias.getD j 0) prec)
    let idtDy := layer.idt.map fun arr => arr.map (fun q => ratIntervalDyadic q prec)
    return { nIn := layer.nIn, nOut := layer.nOut, weightT := wT, bias := bP, idt := idtDy, resnet }

def propagateTanhLayerPackFast (layer : TanhLayerDyadic) (x : Array DyadicJet6Pack)
    (prec : Int := -53) (depth : ℕ := 12) : Array DyadicJet6Pack :=
  Id.run do
    let zeroP := constJet6Pack 0 prec
    let oneDy := ratIntervalDyadic 1 prec
    let mut out : Array DyadicJet6Pack := Array.mkEmpty layer.nOut
    for j in [0:layer.nOut] do
      let mut zj := layer.bias.getD j zeroP
      let col := layer.weightT.getD j #[]
      for i in [0:layer.nIn] do
        let wij := col.getD i (IntervalDyadic.singleton LeanCert.Core.Dyadic.zero)
        let xi := x.getD i zeroP
        zj := addMulFastJet6PackUnrounded zj wij xi
      zj := roundJet6Pack zj prec
      let mut hj := tanhJet6DyadicPack zj prec depth
      if let some idtArr := layer.idt then
        let g := idtArr.getD j oneDy
        hj := scaleJet6PackDyadic g hj prec
      if layer.resnet then
        if layer.nOut == layer.nIn then
          hj := addJet6Pack hj (x.getD j zeroP) prec
        else if layer.nOut == 2 * layer.nIn && layer.nIn > 0 then
          hj := addJet6Pack hj (x.getD (j % layer.nIn) zeroP) prec
      out := out.push hj
    return out

def evalJet6PackLayersFast (layers : Array TanhLayerDyadic) (I : IntervalDyadic)
    (prec : Int := -53) (depth : ℕ := 12) : Array DyadicJet6Pack :=
  Id.run do
    let mut h : Array DyadicJet6Pack := #[varJet6Pack I prec]
    for lyr in layers do
      h := propagateTanhLayerPackFast lyr h prec depth
    return h

/-- Computable dyadic-interval symmetric matrix squaring (`M * M` for symmetric `d × d` `M`),
accumulating exact `IntervalDyadic` dot products and rounding once per upper-triangular entry. -/
def symSquareMatDyadic (d : ℕ) (M : Array (Array IntervalDyadic)) (prec : Int := -53) :
    Array (Array IntervalDyadic) :=
  Id.run do
    let z := IntervalDyadic.singleton LeanCert.Core.Dyadic.zero
    let mut upper : Array (Array IntervalDyadic) := Array.replicate d (Array.replicate d z)
    for i in [0:d] do
      let rowI := M.getD i #[]
      let mut rowOut := upper.getD i #[]
      for j in [i:d] do
        let rowJ := M.getD j #[]
        let mut acc := z
        for r in [0:d] do
          acc := IntervalDyadic.add acc (IntervalDyadic.mulFast (rowI.getD r z) (rowJ.getD r z))
        let val := acc.roundOut prec
        rowOut := rowOut.set! j val
      upper := upper.set! i rowOut
    for i in [0:d] do
      let rowI := upper.getD i #[]
      for j in [i + 1 : d] do
        let val := rowI.getD j z
        upper := upper.set! j ((upper.getD j #[]).set! i val)
    return upper

/-- Computable spectral operator-norm upper bound $\|W\|_2 \le \|(G)^{2^p}\|_\infty^{2^{-(p+1)}}$
backed by `spectralNorm_le_iteratedGram_inf` & `opNorm_le_of_transpose_bound`, automatically
forming the symmetric Gram matrix on $\min(m, n)$ dimensions (`p = 4` default). -/
def opNormUpperDyadic (m n : ℕ) (W : Array (Array ℚ)) (p : ℕ := 4) (prec : Int := -53) : ℚ :=
  if m == 0 || n == 0 then 0
  else
    Id.run do
      let pMat := min prec (-64)
      let mut wMax : ℚ := 0
      for i in [0:m] do
        let row := W.getD i #[]
        for j in [0:n] do
          let a := |row.getD j 0|
          if wMax < a then wMax := a
      if wMax ≤ 0 then
        return 0
      let z := IntervalDyadic.singleton LeanCert.Core.Dyadic.zero
      let wDy : Array (Array IntervalDyadic) :=
        W.map (fun row => row.map (fun q => ratIntervalDyadic (q / wMax) pMat))
      let d := min m n
      let mut G : Array (Array IntervalDyadic) := Array.replicate d (Array.replicate d z)
      if n ≤ m then
        -- Pre-transpose `wDy` (`n × m`) for contiguous symmetric Gram `(W/wMax)^T (W/wMax)`
        let mut cols : Array (Array IntervalDyadic) := Array.mkEmpty n
        for j in [0:n] do
          let mut col : Array IntervalDyadic := Array.mkEmpty m
          for i in [0:m] do
            col := col.push ((wDy.getD i #[]).getD j z)
          cols := cols.push col
        for j in [0:n] do
          let colJ := cols.getD j #[]
          let mut rowG := G.getD j #[]
          for k in [j:n] do
            let colK := cols.getD k #[]
            let mut acc := z
            for i in [0:m] do
              acc := IntervalDyadic.add acc
                (IntervalDyadic.mulFast (colJ.getD i z) (colK.getD i z))
            rowG := rowG.set! k (acc.roundOut pMat)
          G := G.set! j rowG
      else
        -- Symmetric Dual Gram `(W/wMax) (W/wMax)^T` (`m × m`)
        for i1 in [0:m] do
          let r1 := wDy.getD i1 #[]
          let mut rowG := G.getD i1 #[]
          for i2 in [i1:m] do
            let r2 := wDy.getD i2 #[]
            let mut acc := z
            for j in [0:n] do
              acc := IntervalDyadic.add acc
                (IntervalDyadic.mulFast (r1.getD j z) (r2.getD j z))
            rowG := rowG.set! i2 (acc.roundOut pMat)
          G := G.set! i1 rowG
      for a in [0:d] do
        let rowA := G.getD a #[]
        for b in [a + 1 : d] do
          let val := rowA.getD b z
          G := G.set! b ((G.getD b #[]).set! a val)
      let mut M := G
      for _ in [0:p] do
        M := symSquareMatDyadic d M pMat
      let mut infMax : ℚ := 0
      for i in [0:d] do
        let rowM := M.getD i #[]
        let mut rowSum : ℚ := 0
        for j in [0:d] do
          rowSum := dyadicHi (rowSum + maxAbsRatOfDyadic (rowM.getD j z)) pMat
        if infMax < rowSum then infMax := rowSum
      let unitNorm := iteratedSqrtUpperRat infMax (p + 1) pMat
      return dyadicHi (wMax * unitNorm) (min prec (-64))

/-- Numerically verified (NOT yet proved as Lean theorems) global derivative bounds
`(sup|σ'|, sup|σ''|, inf σ', sup σ')` for whitelisted smooth activations (`Main.lean`). -/
def fittingActivationDerivBounds (act : String) (c2Tanh : ℚ) : ℚ × ℚ × ℚ × ℚ :=
  if act == "none" || act == "linear" then
    (1, 0, 1, 1)
  else if act == "tanh" then
    (1, c2Tanh, 0, 1)
  else if act == "sigmoid" then
    (1 / 4, 1 / 10, 0, 1 / 4)
  else if act == "softplus" then
    (1, 1 / 4, 0, 1)
  else if act == "silu" then
    (11 / 10, 1 / 2, -1 / 10, 11 / 10)
  else if act == "gelu" || act == "gelu_erf" || act == "gelu_tf" then
    (113 / 100, 4 / 5, -13 / 100, 113 / 100)
  else
    -- Unreachable after Main.lean whitelist rejection; kept strictly conservative.
    (113 / 100, 1, -113 / 100, 113 / 100)

/-- Exact rational description of a `FittingNet` layer (`activation` in smooth whitelist). -/
structure FittingLayerRat where
  nIn : ℕ
  nOut : ℕ
  weight : Array (Array ℚ)
  bias : Array ℚ
  idt : Option (Array ℚ) := none
  resnet : Bool := true
  activation : String := "tanh"

/-- Exact rational description of an embedding network paired with its species statistics.
`mu0Min..mu0Max` and `sigmaR..sigmaRMax` allow sound range handling when `type_one_side = True`
shares one embedding across central atom types with distinct `davg`/`dstd`. -/
structure EmbeddingEntryRat where
  tiOwner : Option ℕ := none
  layers : Array TanhLayerRat
  resnet : Bool := true
  mu0 : ℚ
  mu0Min : ℚ := mu0
  mu0Max : ℚ := mu0
  sigmaR : ℚ
  sigmaRMax : ℚ := sigmaR
  sigmaA : ℚ

/-- Complete `.dp` certification specification serialized as exact rationals. -/
structure DPModelCertSpecRat where
  isSeR : Bool
  rcut : ℚ
  rcutSmth : ℚ
  minNborDist : ℚ
  sMin : Int
  sExt : Int
  sel : Array ℕ
  ng : ℕ
  axisNeuron : ℕ
  subdivisions : ℕ := 256
  epsMach : ℚ
  mixedTypesFitting : Bool := false
  embeddings : Array EmbeddingEntryRat
  fittings : Array (Array FittingLayerRat)
  outScales : Array ℚ
  strides : Array ℚ
  prec : Int := -53
  depth : ℕ := 12

/-- Certified rational force bounds returned by `certifyDPModelStridesDyadic` for one stride. -/
structure StrideCertResultRat where
  stride0 : ℚ
  certifiedForceBound : ℚ
  truncationForceBound : ℚ
  roundingForceBound : ℚ
  naiveSpectralForceBound : ℚ

def boundFittingLipAndHessDyadic (layers : Array FittingLayerRat) (scale : ℚ)
    (prec : Int := -53) : ℚ × ℚ × Array ℚ :=
  Id.run do
    let sqrt2U := sqrtUpperRat 2 prec
    let c2TanhU := dyadicHi (4 * sqrtUpperRat 3 prec / 9) prec
    let mut prefixNorms : Array ℚ := #[1]
    let mut layerOps : Array ℚ := Array.mkEmpty layers.size
    let mut hessFacs : Array ℚ := Array.mkEmpty layers.size
    let mut scaledNorms : Array ℚ := Array.mkEmpty layers.size
    for lyr in layers do
      let (c1, c2, _, _) := fittingActivationDerivBounds lyr.activation c2TanhU
      let wScaled : Array (Array ℚ) :=
        match lyr.idt with
        | none => lyr.weight
        | some idtArr =>
          lyr.weight.map fun row =>
            Array.ofFn (n := lyr.nOut) fun ⟨j, _⟩ => row.getD j 0 * idtArr.getD j 1
      let sigW := opNormUpperDyadic lyr.nIn lyr.nOut wScaled 4 prec
      scaledNorms := scaledNorms.push sigW
      let skipN : ℚ :=
        if lyr.resnet && lyr.nOut == lyr.nIn then 1
        else if lyr.resnet && lyr.nOut == 2 * lyr.nIn then sqrt2U
        else 0
      let opL := dyadicHi (skipN + c1 * sigW) prec
      layerOps := layerOps.push opL
      let prev := prefixNorms.getD (prefixNorms.size - 1) 1
      prefixNorms := prefixNorms.push (dyadicHi (prev * opL) prec)
      let sigRaw :=
        match lyr.idt with
        | none => sigW
        | some _ => opNormUpperDyadic lyr.nIn lyr.nOut lyr.weight 4 prec
      let mut idtMax : ℚ := 0
      match lyr.idt with
      | none => idtMax := 1
      | some idtArr =>
        for j in [0:lyr.nOut] do
          let v := |idtArr.getD j 1|
          if idtMax < v then idtMax := v
      hessFacs := hessFacs.push (dyadicHi (c2 * idtMax * sigRaw * sigRaw) prec)
    let lipF := dyadicHi (|scale| * prefixNorms.getD (prefixNorms.size - 1) 1) prec
    let mut lipJac : ℚ := 0
    for idx in [0:layerOps.size] do
      let mut post : ℚ := 1
      for m in [idx + 1 : layerOps.size] do
        post := dyadicHi (post * layerOps.getD m 1) prec
      let pre := prefixNorms.getD idx 1
      let term := dyadicHi (post * hessFacs.getD idx 0 * pre * pre) prec
      lipJac := dyadicHi (lipJac + term) prec
    return (lipF, dyadicHi (|scale| * lipJac) prec, scaledNorms)

def boundFittingCenterRadiusDyadic (layers : Array FittingLayerRat)
    (dLo dHi : Array ℚ) (outScale : ℚ) (ng axisN : ℕ) (isSeR : Bool)
    (prec : Int := -53) (depth : ℕ := 12)
    (cachedScaledNorms : Array ℚ := #[]) : Array ℚ × ℚ :=
  if layers.size == 0 then (#[], 0)
  else
    Id.run do
      let zDy := IntervalDyadic.singleton LeanCert.Core.Dyadic.zero
      let sqrt2U := sqrtUpperRat 2 prec
      let mut hIv : Array IntervalDyadic := Array.mkEmpty dLo.size
      for i in [0:dLo.size] do
        let lo := dLo.getD i 0
        let hi := max lo (dHi.getD i lo)
        let ivRat : IntervalRat :=
          if h : lo ≤ hi then ⟨lo, hi, h⟩ else IntervalRat.singleton lo
        hIv := hIv.push (IntervalDyadic.ofIntervalRat ivRat prec)
      let nHidden := layers.size - 1
      let mut phiBounds : Array (Array (ℚ × ℚ)) := Array.mkEmpty nHidden
      for lIdx in [0:nHidden] do
        let lyr := layers.getD lIdx { nIn := 0, nOut := 0, weight := #[], bias := #[] }
        let mut yNext : Array IntervalDyadic := Array.mkEmpty lyr.nOut
        let mut pArr : Array (ℚ × ℚ) := Array.mkEmpty lyr.nOut
        for j in [0:lyr.nOut] do
          let mut zj := ratIntervalDyadic (lyr.bias.getD j 0) prec
          for i in [0:lyr.nIn] do
            let wij := (lyr.weight.getD i #[]).getD j 0
            zj := addDyadic zj (scaleRatDyadic wij (hIv.getD i zDy) prec) prec
          let isLin := lyr.activation == "none" || lyr.activation == "linear"
          let (yj, pLo, pHi) : IntervalDyadic × ℚ × ℚ :=
            if isLin then
              (zj, 1, 1)
            else if lyr.activation == "tanh" then
              let yt := tightTanhIntervalDyadic zj prec depth
              let ySq := mulDyadic yt yt prec
              let plo := max 0 (1 - ySq.hi.toRat)
              let phi := min 1 (max plo (1 - ySq.lo.toRat))
              (yt, plo, phi)
            else
              let (_, _, dLo, dHi) := fittingActivationDerivBounds lyr.activation 1
              let m := max 0 (maxAbsRatOfDyadic zj) + 2
              let iv : IntervalRat := ⟨-m, m, neg_le_self (by dsimp [m]; positivity)⟩
              (IntervalDyadic.ofIntervalRat iv prec, dLo, dHi)
          pArr := pArr.push (pLo, pHi)
          let yScaled :=
            match lyr.idt with
            | none => yj
            | some idtArr => scaleRatDyadic (idtArr.getD j 1) yj prec
          let hOut :=
            if lyr.resnet && lyr.nOut == lyr.nIn then
              addDyadic yScaled (hIv.getD j zDy) prec
            else if lyr.resnet && lyr.nOut == 2 * lyr.nIn && lyr.nIn > 0 then
              addDyadic yScaled (hIv.getD (j % lyr.nIn) zDy) prec
            else
              yScaled
          yNext := yNext.push hOut
        phiBounds := phiBounds.push pArr
        hIv := yNext

      let lastLyr := layers.getD nHidden { nIn := 0, nOut := 1, weight := #[], bias := #[] }
      let lastSkip : ℚ :=
        if lastLyr.resnet && lastLyr.nIn == 1 && lastLyr.nOut == 1 then 1 else 0
      let mut gCenter : Array ℚ := Array.mkEmpty lastLyr.nIn
      let mut initErrSq : ℚ := 0
      for i in [0:lastLyr.nIn] do
        let exact := ((lastLyr.weight.getD i #[]).getD 0 0 + lastSkip) * outScale
        let lo := dyadicLo exact prec
        let err := exact - lo
        gCenter := gCenter.push lo
        initErrSq := dyadicHi (initErrSq + err * err) prec
      let mut gRad : ℚ := sqrtUpperRat initErrSq prec

      if nHidden > 1 then
        for rev in [0 : nHidden - 1] do
          let lIdx := nHidden - 1 - rev
          let lyr := layers.getD lIdx { nIn := 0, nOut := 0, weight := #[], bias := #[] }
          let pArr := phiBounds.getD lIdx #[]
          let wIdt : Array (Array ℚ) :=
            match lyr.idt with
            | none => lyr.weight
            | some idtArr =>
              lyr.weight.map fun row =>
                Array.ofFn (n := lyr.nOut) fun ⟨j, _⟩ => row.getD j 0 * idtArr.getD j 1
          let sigW :=
            if lIdx < cachedScaledNorms.size then cachedScaledNorms.getD lIdx 0
            else opNormUpperDyadic lyr.nIn lyr.nOut wIdt 4 prec
          let skipN : ℚ :=
            if lyr.resnet && lyr.nOut == lyr.nIn then 1
            else if lyr.resnet && lyr.nOut == 2 * lyr.nIn then sqrt2U
            else 0
          let mut pSupMax : ℚ := 0
          let mut midGc : Array ℚ := Array.mkEmpty lyr.nOut
          let mut radGc : Array ℚ := Array.mkEmpty lyr.nOut
          for j in [0:lyr.nOut] do
            let (pLo, pHi) := pArr.getD j (0, 1)
            let pMid := (pLo + pHi) / 2
            let pRad := dyadicHi ((pHi - pLo) / 2) prec
            let pSup := max |pLo| |pHi|
            if pSupMax < pSup then pSupMax := pSup
            let gcj := gCenter.getD j 0
            let prod := pMid * gcj
            let prodLo := dyadicLo prod prec
            midGc := midGc.push prodLo
            radGc := radGc.push (dyadicHi (pRad * |gcj| + (prod - prodLo)) prec)
          let mut newC : Array ℚ := Array.mkEmpty lyr.nIn
          let mut cRoundSq : ℚ := 0
          for i in [0:lyr.nIn] do
            let row := wIdt.getD i #[]
            let mut accIv := zDy
            for j in [0:lyr.nOut] do
              accIv := addDyadic accIv
                (mulDyadic (ratIntervalDyadic (row.getD j 0) prec)
                  (ratIntervalDyadic (midGc.getD j 0) prec) prec) prec
            let skipIv : IntervalDyadic :=
              if lyr.resnet && lyr.nOut == lyr.nIn then
                ratIntervalDyadic (gCenter.getD i 0) prec
              else if lyr.resnet && lyr.nOut == 2 * lyr.nIn then
                addDyadic (ratIntervalDyadic (gCenter.getD i 0) prec)
                  (ratIntervalDyadic (gCenter.getD (i + lyr.nIn) 0) prec) prec
              else zDy
            let totIv := addDyadic accIv skipIv prec
            let midVal := dyadicLo ((totIv.lo.toRat + totIv.hi.toRat) / 2) prec
            let errVal := max (midVal - totIv.lo.toRat) (totIv.hi.toRat - midVal)
            newC := newC.push midVal
            cRoundSq := dyadicHi (cRoundSq + errVal * errVal) prec
          let opSup := dyadicHi (skipN + pSupMax * sigW) prec
          let radNorm := vecNorm2UpperRat radGc prec
          gRad := dyadicHi (opSup * gRad + sigW * radNorm + sqrtUpperRat cRoundSq prec) prec
          gCenter := newC

      if nHidden == 0 then
        return (gCenter, gRad)
      else
        let lyr0 := layers.getD 0 { nIn := 0, nOut := 0, weight := #[], bias := #[] }
        let p0Arr := phiBounds.getD 0 #[]
        let w0Idt : Array (Array ℚ) :=
          match lyr0.idt with
          | none => lyr0.weight
          | some idtArr =>
            lyr0.weight.map fun row =>
              Array.ofFn (n := lyr0.nOut) fun ⟨j, _⟩ => row.getD j 0 * idtArr.getD j 1
        let mut p0SupMax : ℚ := 0
        let mut mid0Gc : Array ℚ := Array.mkEmpty lyr0.nOut
        let mut rad0Gc : Array ℚ := Array.mkEmpty lyr0.nOut
        for j in [0:lyr0.nOut] do
          let (pLo, pHi) := p0Arr.getD j (0, 1)
          let pMid := (pLo + pHi) / 2
          let pRad := dyadicHi ((pHi - pLo) / 2) prec
          let pSup := max |pLo| |pHi|
          if p0SupMax < pSup then p0SupMax := pSup
          let gcj := gCenter.getD j 0
          let prod := pMid * gcj
          let prodLo := dyadicLo prod prec
          mid0Gc := mid0Gc.push prodLo
          rad0Gc := rad0Gc.push (dyadicHi (pRad * |gcj| + (prod - prodLo)) prec)
        let mut j0Flat : Array ℚ := Array.mkEmpty lyr0.nIn
        let mut j0RoundSq : ℚ := 0
        for i in [0:lyr0.nIn] do
          let row := w0Idt.getD i #[]
          let mut accIv := zDy
          for j in [0:lyr0.nOut] do
            accIv := addDyadic accIv
              (mulDyadic (ratIntervalDyadic (row.getD j 0) prec)
                (ratIntervalDyadic (mid0Gc.getD j 0) prec) prec) prec
          -- Honor `lyr0.resnet` skip connection matching `NativeLayer._activate`
          let skipIv0 : IntervalDyadic :=
            if lyr0.resnet && lyr0.nOut == lyr0.nIn then
              ratIntervalDyadic (gCenter.getD i 0) prec
            else if lyr0.resnet && lyr0.nOut == 2 * lyr0.nIn then
              addDyadic (ratIntervalDyadic (gCenter.getD i 0) prec)
                (ratIntervalDyadic (gCenter.getD (i + lyr0.nIn) 0) prec) prec
            else zDy
          let totIv0 := addDyadic accIv skipIv0 prec
          let midVal := dyadicLo ((totIv0.lo.toRat + totIv0.hi.toRat) / 2) prec
          let errVal := max (midVal - totIv0.lo.toRat) (totIv0.hi.toRat - midVal)
          j0Flat := j0Flat.push midVal
          j0RoundSq := dyadicHi (j0RoundSq + errVal * errVal) prec
        let skip0N : ℚ :=
          if lyr0.resnet && lyr0.nOut == lyr0.nIn then 1
          else if lyr0.resnet && lyr0.nOut == 2 * lyr0.nIn then sqrt2U
          else 0
        let u0Rad := dyadicHi (vecNorm2UpperRat rad0Gc prec + p0SupMax * gRad) prec
        let sigFlat :=
          if cachedScaledNorms.size > 0 then cachedScaledNorms.getD 0 0
          else opNormUpperDyadic lyr0.nIn lyr0.nOut w0Idt 4 prec
        let sig0 : ℚ :=
          if isSeR || lyr0.nIn != ng * axisN then
            sigFlat
          else
            -- Left unfolding: `ng × (axisN * out0)` and right unfolding: `axisN × (ng * out0)`
            let wLeft : Array (Array ℚ) :=
              Array.ofFn (n := ng) fun ⟨m, _⟩ =>
                Id.run do
                  let mut rL : Array ℚ := Array.mkEmpty (axisN * lyr0.nOut)
                  for a in [0:axisN] do
                    let row := w0Idt.getD (m * axisN + a) #[]
                    for q in [0:lyr0.nOut] do
                      rL := rL.push (row.getD q 0)
                  return rL
            let wRight : Array (Array ℚ) :=
              Array.ofFn (n := axisN) fun ⟨a, _⟩ =>
                Id.run do
                  let mut rR : Array ℚ := Array.mkEmpty (ng * lyr0.nOut)
                  for m in [0:ng] do
                    let row := w0Idt.getD (m * axisN + a) #[]
                    for q in [0:lyr0.nOut] do
                      rR := rR.push (row.getD q 0)
                  return rR
            let sigL := opNormUpperDyadic ng (axisN * lyr0.nOut) wLeft 4 prec
            let sigR := opNormUpperDyadic axisN (ng * lyr0.nOut) wRight 4 prec
            min sigFlat (min sigL sigR)
        let rJ := dyadicHi (sig0 * u0Rad + skip0N * gRad + sqrtUpperRat j0RoundSq prec) prec
        return (j0Flat, rJ)

/-- Executable native Lean 4 `.dp` force-error certifier (NOT yet proved-sound end-to-end as a Lean
`theorem`; composed from kernel-checked leaf lemmas including `mem_tanhJet6Dyadic`,
`quinticHermite_directional_peano_bounds`, `quinticHermite_twoEndpoint_deriv_perturbation_sharp`,
`quinticHermite_twoEndpoint_value_perturbation_sharp`, `spectralNorm_le_iteratedGram_inf`,
`frechet_center_radius_force_bound`, `tensorUnfolding_opNorm_le_min`,
`seE2A_subspace_perturbation_bound`, `delsarte_shell_*`, `hemisphere_signed_vector_resultant_le`,
`multiShell_signed_vector_resultant_le`, and `subintervalEnvBoundsDyadic_sound`).
Note: `isSeR` applies upstream `res_rescale = 1/5` (`deepmd/dpmodel/descriptor/se_r.py:531`);
rounding terms cover `CERT-14`/`CERT-18` two-endpoint knot perturbation `δ_k = ε M_k` (runtime
Horner and `dx = s - s_k` rounding are outside this bound). Uses exact `J(D)(∂D̃ - ∂D) +
(J(D̃) - J(D))∂D̃` decomposition with decoupled global 4-shell `‖Ã - A‖_F` / `‖B̃ - B‖_F`. -/
def certifyDPModelMultiEpsDyadic (spec : DPModelCertSpecRat) (epsList : Array ℚ) :
    Array (Array StrideCertResultRat) :=
  Id.run do
    let jetPrec := if spec.prec ≤ 0 then spec.prec else -53
    let prec := min jetPrec (-64)
    let depth := spec.depth
    let ng := spec.ng
    let axisN := if spec.isSeR then 1 else spec.axisNeuron
    let nSubs := max 1 spec.subdivisions
    let sMinQ : ℚ := spec.sMin
    let sExtQ : ℚ := spec.sExt
    let mut nneiNat : ℕ := 0
    for c in spec.sel do
      nneiNat := nneiNat + c
    let nneiQ : ℚ := max 1 nneiNat

    -- 4-shell Delsarte occupancy & hemisphere signed resultant weights:
    -- Shell radii: [1, 21/20), [21/20, 28/25), [28/25, 6/5), [6/5, rcut/rMin]
    let rShells : Array ℚ := #[
      spec.minNborDist,
      spec.minNborDist * (21 / 20),
      spec.minNborDist * (28 / 25),
      spec.minNborDist * (6 / 5)
    ]
    -- Verified Delsarte capacities N1 <= 14, N2 <= 17, N3 <= 21
    let n1Cap := min nneiQ 14
    let n2Cap := min nneiQ 17
    let n3Cap := min nneiQ 21
    let wScalar : Array ℚ := #[
      n1Cap / nneiQ,
      (n2Cap - n1Cap) / nneiQ,
      (n3Cap - n2Cap) / nneiQ,
      (nneiQ - n3Cap) / nneiQ
    ]
    -- Verified signed vector resultant bounds V_k = sqrtUpperRat(N_k * (2*(1 - alpha_k) + alpha_k*N_k))
    let a1 : ℚ := 241 / 441
    let a2 : ℚ := 943 / 1568
    let a3 : ℚ := 47 / 72
    let v1Cap := min nneiQ (sqrtUpperRat (14 * (2 * (1 - a1) + a1 * 14)) prec)
    let v2Cap := min nneiQ (max v1Cap (sqrtUpperRat (17 * (2 * (1 - a2) + a2 * 17)) prec))
    let v3Cap := min nneiQ (max v2Cap (sqrtUpperRat (21 * (2 * (1 - a3) + a3 * 21)) prec))
    let wVec : Array ℚ := #[
      v1Cap / nneiQ,
      (v2Cap - v1Cap) / nneiQ,
      (v3Cap - v2Cap) / nneiQ,
      (nneiQ - v3Cap) / nneiQ
    ]

    -- Build exact rational sub-intervals of [sMin, sExt]
    let mut intervals : Array (ℚ × ℚ × IntervalDyadic) := Array.mkEmpty nSubs
    for k in [0:nSubs] do
      let qLo := sMinQ + (k : ℚ) * (sExtQ - sMinQ) / (nSubs : ℚ)
      let qHi := sMinQ + ((k + 1 : ℕ) : ℚ) * (sExtQ - sMinQ) / (nSubs : ℚ)
      let ivRat : IntervalRat := if h : qLo ≤ qHi then ⟨qLo, qHi, h⟩ else IntervalRat.singleton qLo
      intervals := intervals.push (qLo, qHi, IntervalDyadic.ofIntervalRat ivRat jetPrec)

    let bigPos : ℚ := 2 ^ 60
    let mut gValLo : Array ℚ := Array.replicate ng bigPos
    let mut gValHi : Array ℚ := Array.replicate ng (-bigPos)
    let mut grRadLo : Array (Array ℚ) := Array.replicate 4 (Array.replicate ng bigPos)
    let mut grRadHi : Array (Array ℚ) := Array.replicate 4 (Array.replicate ng (-bigPos))
    let mut grAngMax : Array (Array ℚ) := Array.replicate 4 (Array.replicate ng 0)
    let mut maxGrFull : Array ℚ := Array.replicate 4 0
    let mut maxGrAx : Array ℚ := Array.replicate 4 0

    let mut naiveGlobalM6 : ℚ := 0
    let mut naiveGlobalM0 : ℚ := 0
    let mut naiveGlobalEnvGrad : ℚ := 0
    let mut naiveGlobalEnvVal : ℚ := 0

    let updMax (a : Array ℚ) (i : ℕ) (v : ℚ) : Array ℚ :=
      if a.getD i 0 < v then a.set! i v else a
    let monoAbel (wt arr : Array ℚ) : ℚ := Id.run do
      let mut a := arr
      for rev in [0:3] do
        let sh := 2 - rev
        a := a.set! sh (max (a.getD sh 0) (a.getD (sh + 1) 0))
      let mut tot : ℚ := 0
      for sh in [0:4] do tot := dyadicHi (tot + wt.getD sh 0 * a.getD sh 0) prec
      return tot

    -- Per-embedding cached subinterval (m0, m1, m2, 720*c6) & 4-shell env bounds
    let mut embCaches : Array
        (Option ℕ × Array (Array ℚ × Array ℚ × Array ℚ × Array (ℚ × ℚ)) ×
          ℚ × ℚ × ℚ × ℚ × ℚ × ℚ × ℚ) := Array.mkEmpty spec.embeddings.size

    for emb in spec.embeddings do
      let fastLayers := emb.layers.map fun l => compileTanhLayerDyadic l emb.resnet jetPrec
      -- Global spectral baseline for naive comparison
      let mut wProd : ℚ := 1
      for lyr in emb.layers do
        let sw := opNormUpperDyadic lyr.nIn lyr.nOut lyr.weight 4 prec
        wProd := dyadicHi (wProd * max 1 (sw + 1)) prec
      let outDim := if emb.layers.size > 0 then (emb.layers.getD (emb.layers.size - 1)
        { nIn := 1, nOut := ng, weight := #[], bias := #[] }).nOut else ng
      let naiveM6 := dyadicHi (720 * sqrtUpperRat (outDim : ℚ) prec * (wProd ^ 6)) prec
      if naiveGlobalM6 < naiveM6 then naiveGlobalM6 := naiveM6

      -- Virtual zero-padded slot state s_pad = -mu0 / sigmaR over [mu0Min, mu0Max] x [sigmaR, sigmaRMax]
      let sp1 := -emb.mu0Max / emb.sigmaR; let sp2 := -emb.mu0Max / emb.sigmaRMax
      let sp3 := -emb.mu0Min / emb.sigmaR; let sp4 := -emb.mu0Min / emb.sigmaRMax
      let sPadLo := dyadicLo (min (min sp1 sp2) (min sp3 sp4)) prec
      let sPadHi := dyadicHi (max (max sp1 sp2) (max sp3 sp4)) prec
      let sPadRat : IntervalRat :=
        if h : sPadLo ≤ sPadHi then ⟨sPadLo, sPadHi, h⟩ else IntervalRat.singleton sPadLo
      let padPacks := evalJet6PackLayersFast fastLayers
        (IntervalDyadic.ofIntervalRat sPadRat jetPrec) jetPrec depth
      let mut padAbsArr : Array ℚ := Array.mkEmpty ng
      for m in [0:ng] do
        let pk := padPacks.getD m (constJet6Pack 0 prec)
        let lo0 := pk.c0.lo.toRat; let hi0 := pk.c0.hi.toRat
        gValLo := gValLo.set! m (min (gValLo.getD m bigPos) lo0)
        gValHi := gValHi.set! m (max (gValHi.getD m (-bigPos)) hi0)
        let p1 := lo0 * sPadLo; let p2 := lo0 * sPadHi
        let p3 := hi0 * sPadLo; let p4 := hi0 * sPadHi
        let pLo := dyadicLo (min (min p1 p2) (min p3 p4)) prec
        let pHi := dyadicHi (max (max p1 p2) (max p3 p4)) prec
        let rLo3 := (grRadLo.getD 3 #[]).set! m (min ((grRadLo.getD 3 #[]).getD m bigPos) pLo)
        let rHi3 := (grRadHi.getD 3 #[]).set! m (max ((grRadHi.getD 3 #[]).getD m (-bigPos)) pHi)
        grRadLo := grRadLo.set! 3 rLo3
        grRadHi := grRadHi.set! 3 rHi3
        padAbsArr := padAbsArr.push (max |pLo| |pHi|)
      maxGrFull := updMax maxGrFull 3 (vecNorm2UpperRat padAbsArr prec)
      maxGrAx := updMax maxGrAx 3 (vecNorm2UpperRat (padAbsArr.extract 0 axisN) prec)

      let mut subData : Array (Array ℚ × Array ℚ × Array ℚ × Array (ℚ × ℚ)) := Array.mkEmpty nSubs
      for idx in [0:nSubs] do
        let (qLo, qHi, ivDy) := intervals.getD idx (0, 0, ratIntervalDyadic 0 jetPrec)
        let packs := evalJet6PackLayersFast fastLayers ivDy jetPrec depth
        let mut g0Arr : Array (ℚ × ℚ) := Array.mkEmpty ng
        let mut m0A : Array ℚ := Array.mkEmpty ng
        let mut m1A : Array ℚ := Array.mkEmpty ng
        let mut m2A : Array ℚ := Array.mkEmpty ng
        let mut g6A : Array (ℚ × ℚ) := Array.mkEmpty ng
        for m in [0:ng] do
          let pk := packs.getD m (constJet6Pack 0 jetPrec)
          let c6Scaled := scaleRatDyadic 720 pk.c6 jetPrec
          let lo0 := pk.c0.lo.toRat; let hi0 := pk.c0.hi.toRat
          g0Arr := g0Arr.push (lo0, hi0)
          m0A := m0A.push (max |lo0| |hi0|)
          m1A := m1A.push (max |pk.c1.lo.toRat| |pk.c1.hi.toRat|)
          m2A := m2A.push (dyadicHi (2 * max |pk.c2.lo.toRat| |pk.c2.hi.toRat|) prec)
          g6A := g6A.push (c6Scaled.lo.toRat, c6Scaled.hi.toRat)
        subData := subData.push (m0A, m1A, m2A, g6A)
        let m0Full := vecNorm2UpperRat m0A prec
        let m0Ax := vecNorm2UpperRat (m0A.extract 0 axisN) prec

        for sh in [0:4] do
          let rFloor := rShells.getD sh spec.minNborDist
          let (rn, gs, je) := subintervalEnvBoundsDyadicRange qLo qHi rFloor spec.rcutSmth
            spec.rcut emb.mu0Min emb.mu0Max emb.sigmaR emb.sigmaRMax emb.sigmaA spec.isSeR prec
          if 0 < rn || 0 < gs || 0 < je then
            if sh == 0 then
              for m in [0:ng] do
                let (lo0, hi0) := g0Arr.getD m (0, 0)
                gValLo := gValLo.set! m (min (gValLo.getD m bigPos) lo0)
                gValHi := gValHi.set! m (max (gValHi.getD m (-bigPos)) hi0)
              if naiveGlobalM0 < m0Full then naiveGlobalM0 := m0Full
              if naiveGlobalEnvVal < rn then naiveGlobalEnvVal := rn
              let eg := dyadicHi (rn * gs + je) prec
              if naiveGlobalEnvGrad < eg then naiveGlobalEnvGrad := eg
            let mut rLoSh := grRadLo.getD sh #[]
            let mut rHiSh := grRadHi.getD sh #[]
            let mut angSh := grAngMax.getD sh #[]
            let angSup : ℚ :=
              if spec.isSeR then 0
              else dyadicHi (max 0 (max (qHi * emb.sigmaR) (qHi * emb.sigmaRMax) + emb.mu0Max) /
                emb.sigmaA) prec
            for m in [0:ng] do
              let (lo0, hi0) := g0Arr.getD m (0, 0)
              let p1 := lo0 * qLo; let p2 := lo0 * qHi; let p3 := hi0 * qLo; let p4 := hi0 * qHi
              let gsLo := dyadicLo (min (min p1 p2) (min p3 p4)) prec
              let gsHi := dyadicHi (max (max p1 p2) (max p3 p4)) prec
              rLoSh := rLoSh.set! m (min (rLoSh.getD m bigPos) gsLo)
              rHiSh := rHiSh.set! m (max (rHiSh.getD m (-bigPos)) gsHi)
              if !spec.isSeR then
                angSh := updMax angSh m (dyadicHi (m0A.getD m 0 * angSup) prec)
            grRadLo := grRadLo.set! sh rLoSh
            grRadHi := grRadHi.set! sh rHiSh
            grAngMax := grAngMax.set! sh angSh
            maxGrFull := updMax maxGrFull sh (dyadicHi (m0Full * rn) prec)
            maxGrAx := updMax maxGrAx sh (dyadicHi (m0Ax * rn) prec)
      embCaches := embCaches.push
        (emb.tiOwner, subData, emb.mu0Min, emb.mu0Max, emb.sigmaR, emb.sigmaRMax, emb.sigmaA,
          sPadLo, sPadHi)

    let totGrFull := monoAbel wScalar maxGrFull
    let totGrAx := monoAbel wScalar maxGrAx

    -- Enclose reachable descriptor box [dLo, dHi]
    let (dLo, dHi) : Array ℚ × Array ℚ :=
      if spec.isSeR then
        (gValLo.map fun v => dyadicLo (v / 5) prec,
         gValHi.map fun v => dyadicHi (v / 5) prec)
      else
        Id.run do
          let mut radLoMono := grRadLo
          let mut radHiMono := grRadHi
          let mut angMono := grAngMax
          for rev in [0:3] do
            let sh := 2 - rev
            let mut rl := radLoMono.getD sh #[]
            let mut rh := radHiMono.getD sh #[]
            let mut am := angMono.getD sh #[]
            let rlNext := radLoMono.getD (sh + 1) #[]
            let rhNext := radHiMono.getD (sh + 1) #[]
            let amNext := angMono.getD (sh + 1) #[]
            for m in [0:ng] do
              rl := rl.set! m (min (rl.getD m 0) (rlNext.getD m 0))
              rh := rh.set! m (max (rh.getD m 0) (rhNext.getD m 0))
              am := am.set! m (max (am.getD m 0) (amNext.getD m 0))
            radLoMono := radLoMono.set! sh rl
            radHiMono := radHiMono.set! sh rh
            angMono := angMono.set! sh am
          let mut gr0Lo : Array ℚ := Array.replicate ng 0
          let mut gr0Hi : Array ℚ := Array.replicate ng 0
          let mut grAng : Array ℚ := Array.replicate ng 0
          for m in [0:ng] do
            let mut accLo : ℚ := 0; let mut accHi : ℚ := 0; let mut accAng : ℚ := 0
            for sh in [0:4] do
              accLo := dyadicLo (accLo + wScalar.getD sh 0 * (radLoMono.getD sh #[]).getD m 0) prec
              accHi := dyadicHi (accHi + wScalar.getD sh 0 * (radHiMono.getD sh #[]).getD m 0) prec
              accAng := dyadicHi (accAng + wVec.getD sh 0 * (angMono.getD sh #[]).getD m 0) prec
            gr0Lo := gr0Lo.set! m accLo; gr0Hi := gr0Hi.set! m accHi; grAng := grAng.set! m accAng
          let mut outLo : Array ℚ := Array.mkEmpty (ng * axisN)
          let mut outHi : Array ℚ := Array.mkEmpty (ng * axisN)
          for m in [0:ng] do
            for a in [0:axisN] do
              let a0L := gr0Lo.getD m 0; let a0H := gr0Hi.getD m 0
              let b0L := gr0Lo.getD a 0; let b0H := gr0Hi.getD a 0
              let p1 := a0L * b0L; let p2 := a0L * b0H; let p3 := a0H * b0L; let p4 := a0H * b0H
              let c0Lo := min (min p1 p2) (min p3 p4)
              let c0Hi := max (max p1 p2) (max p3 p4)
              -- Cauchy-Schwarz on 3D Euclidean norms bounded by `wVec`
              let angProd := dyadicHi (grAng.getD m 0 * grAng.getD a 0) prec
              outLo := outLo.push (dyadicLo (c0Lo - angProd) prec)
              outHi := outHi.push (dyadicHi (c0Hi + angProd) prec)
          return (outLo, outHi)

    -- FittingNet center-radius Jacobian balls & global Lipschitz/Hessian bounds
    let mut fitBalls :
        Array (Array ℚ × Array IntervalDyadic × Array IntervalDyadic × ℚ × ℚ × ℚ × ℚ) :=
      Array.mkEmpty spec.fittings.size
    let mut lipFMax : ℚ := 0
    let mut lipJacMax : ℚ := 0
    for ti in [0:spec.fittings.size] do
      let flayers := spec.fittings.getD ti #[]
      let sc := spec.outScales.getD ti 1
      let (lf, ljf, scaledNorms) := boundFittingLipAndHessDyadic flayers sc prec
      if lipFMax < lf then lipFMax := lf
      if lipJacMax < ljf then lipJacMax := ljf
      let (j0, rj) :=
        boundFittingCenterRadiusDyadic flayers dLo dHi sc ng axisN spec.isSeR prec depth scaledNorms
      let j0Dy := j0.map fun q => ratIntervalDyadic q jetPrec
      let j0AbsDy := j0.map fun q => ratIntervalDyadic |q| jetPrec
      let jOp : ℚ :=
        if spec.isSeR then
          dyadicHi (vecNorm2UpperRat j0 prec + rj) prec
        else
          let j0Mat : Array (Array ℚ) :=
            Array.ofFn (n := ng) fun ⟨m, _⟩ => j0.extract (m * axisN) ((m + 1) * axisN)
          dyadicHi (opNormUpperDyadic ng axisN j0Mat 4 prec + rj) prec
      fitBalls := fitBalls.push (j0, j0Dy, j0AbsDy, rj, jOp, lf, ljf)

    let peanoVal : ℚ := 1 / 46080
    let peanoDer : ℚ := dyadicHi (sqrtUpperRat 5 prec / 30000) prec
    let c2Der : ℚ := dyadicHi (sqrtUpperRat 3 prec / 18) prec
    let wSub : ℚ := (sExtQ - sMinQ) / (nSubs : ℚ)
    let zJet := ratIntervalDyadic 0 jetPrec

    -- Precompute per-(embedding, activeFit, subinterval `p`) J0-G^(6) contractions ONCE
    let mut embPrecomp : Array
        (Array (Array ℚ × Array ℚ × Array ℚ × Array (ℚ × ℚ)) ×
          ℚ × Array (Array (ℚ × ℚ)) × ℚ × ℚ × ℚ × ℚ × ℚ × ℚ × ℚ) :=
      Array.mkEmpty embCaches.size
    for (tiOwner, subData, muLoT, muHiT, sigRLoT, sigRHiT, sigAT, sPadLo, sPadHi) in embCaches do
      let activeFits :
          Array (Array ℚ × Array IntervalDyadic × Array IntervalDyadic × ℚ × ℚ × ℚ × ℚ) :=
        if spec.mixedTypesFitting then
          if fitBalls.size > 0 then #[fitBalls.getD 0 (#[], #[], #[], 0, 0, 0, 0)] else #[]
        else
          match tiOwner with
          | some ti =>
            if ti < fitBalls.size then #[fitBalls.getD ti (#[], #[], #[], 0, 0, 0, 0)] else fitBalls
          | none => fitBalls
      let mut subJet6 : Array (Array IntervalDyadic × Array IntervalDyadic × ℚ × ℚ) :=
        Array.mkEmpty nSubs
      for p in [0:nSubs] do
        let (_, _, _, g6A) := subData.getD p (#[], #[], #[], #[])
        let mut m6PVec : Array ℚ := Array.mkEmpty ng
        let mut c6DyArr : Array IntervalDyadic := Array.mkEmpty ng
        let mut r6DyArr : Array IntervalDyadic := Array.mkEmpty ng
        for m in [0:ng] do
          let (l6, h6) := g6A.getD m (0, 0)
          m6PVec := m6PVec.push (max |l6| |h6|)
          c6DyArr := c6DyArr.push (ratIntervalDyadic ((l6 + h6) / 2) jetPrec)
          r6DyArr := r6DyArr.push (ratIntervalDyadic (max 0 ((h6 - l6) / 2)) jetPrec)
        let m6P := vecNorm2UpperRat m6PVec prec
        let m6AxP := if spec.isSeR then 0 else vecNorm2UpperRat (m6PVec.extract 0 axisN) prec
        subJet6 := subJet6.push (c6DyArr, r6DyArr, m6P, m6AxP)

      let mut jOpMax : ℚ := 0
      let mut fitCands : Array (Array (ℚ × ℚ)) := Array.mkEmpty activeFits.size
      for (_, j0Dy, j0AbsDy, rj, jop, _, _) in activeFits do
        if jOpMax < jop then jOpMax := jop
        let mut pCands : Array (ℚ × ℚ) := Array.mkEmpty nSubs
        for p in [0:nSubs] do
          let (c6DyArr, r6DyArr, m6P, m6AxP) := subJet6.getD p (#[], #[], 0, 0)
          if spec.isSeR then
            let mut dotCIv : IntervalDyadic := zJet
            let mut dotRIv : IntervalDyadic := zJet
            for m in [0:ng] do
              dotCIv := addDyadic dotCIv
                (mulDyadic (j0Dy.getD m zJet) (c6DyArr.getD m zJet) jetPrec) jetPrec
              dotRIv := addDyadic dotRIv
                (mulDyadic (j0AbsDy.getD m zJet) (r6DyArr.getD m zJet) jetPrec) jetPrec
            let dotCSup := max |dotCIv.lo.toRat| |dotCIv.hi.toRat|
            pCands := pCands.push (dyadicHi (dotCSup + dotRIv.hi.toRat + rj * m6P) prec, 0)
          else
            let mut vecT : Array ℚ := Array.mkEmpty axisN
            for a in [0:axisN] do
              let mut cAccIv : IntervalDyadic := zJet
              let mut rAccIv : IntervalDyadic := zJet
              for m in [0:ng] do
                let idx := m * axisN + a
                cAccIv := addDyadic cAccIv
                  (mulDyadic (j0Dy.getD idx zJet) (c6DyArr.getD m zJet) jetPrec) jetPrec
                rAccIv := addDyadic rAccIv
                  (mulDyadic (j0AbsDy.getD idx zJet) (r6DyArr.getD m zJet) jetPrec) jetPrec
              vecT := vecT.push (dyadicHi (max |cAccIv.lo.toRat| |cAccIv.hi.toRat| + rAccIv.hi.toRat) prec)
            let candT := dyadicHi (vecNorm2UpperRat vecT prec + rj * m6P) prec
            let mut vecL : Array ℚ := Array.mkEmpty ng
            for m in [0:ng] do
              let mut cAccIv : IntervalDyadic := zJet
              let mut rAccIv : IntervalDyadic := zJet
              for a in [0:axisN] do
                let idx := m * axisN + a
                cAccIv := addDyadic cAccIv
                  (mulDyadic (j0Dy.getD idx zJet) (c6DyArr.getD a zJet) jetPrec) jetPrec
                rAccIv := addDyadic rAccIv
                  (mulDyadic (j0AbsDy.getD idx zJet) (r6DyArr.getD a zJet) jetPrec) jetPrec
              vecL := vecL.push (dyadicHi (max |cAccIv.lo.toRat| |cAccIv.hi.toRat| + rAccIv.hi.toRat) prec)
            pCands := pCands.push (candT, dyadicHi (vecNorm2UpperRat vecL prec + rj * m6AxP) prec)
        fitCands := fitCands.push pCands
      embPrecomp := embPrecomp.push
        (subData, jOpMax, fitCands, muLoT, muHiT, sigRLoT, sigRHiT, sigAT, sPadLo, sPadHi)

    -- Window entry: ((m0F,m0A),(m1F,m1A),(m2F,m2A),(m6F,m6A),fitComb,jOpMax,padW,envSh)
    let mut spanCache : Array (ℕ × Array (Array
        ((ℚ × ℚ) × (ℚ × ℚ) × (ℚ × ℚ) × (ℚ × ℚ) × ℚ × ℚ × ℚ × Array (ℚ × ℚ × ℚ)))) := #[]

    let mut allEpsResults : Array (Array StrideCertResultRat) :=
      epsList.map (fun _ => Array.mkEmpty spec.strides.size)
    for ds0 in spec.strides do
      let ratioQ : ℚ := if 0 < wSub then ds0 / wSub else 1
      let ceilSpan : ℕ :=
        if ratioQ ≤ 0 then 1 else (ratioQ.num.toNat + ratioQ.den - 1) / ratioQ.den + 1
      let cellSpan : ℕ := min nSubs (max 1 ceilSpan)

      let spanData :=
        match spanCache.find? (fun (sp, _) => sp == cellSpan) with
        | some (_, cached) => cached
        | none => Id.run do
            let mut built := Array.mkEmpty embPrecomp.size
            for (subData, jOpMax, fitCands, muLoT, muHiT, sigRLoT, sigRHiT, sigAT, sPadLo, sPadHi)
                in embPrecomp do
              let sPadAbs := max |sPadLo| |sPadHi|
              let mut qArr := Array.mkEmpty nSubs
              for qIdx in [0:nSubs] do
                let winEnd := min nSubs (qIdx + cellSpan)
                let qLo := (intervals.getD qIdx (0, 0, zJet)).1
                let qHi := (intervals.getD (winEnd - 1) (0, 0, zJet)).2.1
                let mut m0V := Array.replicate ng (0 : ℚ)
                let mut m1V := Array.replicate ng (0 : ℚ)
                let mut m2V := Array.replicate ng (0 : ℚ)
                let mut m6V := Array.replicate ng (0 : ℚ)
                for p in [qIdx:winEnd] do
                  let (m0A, m1A, m2A, g6A) := subData.getD p (#[], #[], #[], #[])
                  for m in [0:ng] do
                    m0V := updMax m0V m (m0A.getD m 0)
                    m1V := updMax m1V m (m1A.getD m 0)
                    m2V := updMax m2V m (m2A.getD m 0)
                    let (l6, h6) := g6A.getD m (0, 0)
                    m6V := updMax m6V m (max |l6| |h6|)
                let mut envSh : Array (ℚ × ℚ × ℚ) := Array.mkEmpty 4
                for sh in [0:4] do
                  envSh := envSh.push (subintervalEnvBoundsDyadicRange qLo qHi
                    (rShells.getD sh spec.minNborDist) spec.rcutSmth spec.rcut
                    muLoT muHiT sigRLoT sigRHiT sigAT spec.isSeR prec)
                let mut fitCombMax : ℚ := 0
                for pCands in fitCands do
                  let mut cT : ℚ := 0; let mut cL : ℚ := 0
                  for p in [qIdx:winEnd] do
                    let (candT, candL) := pCands.getD p (0, 0)
                    if cT < candT then cT := candT
                    if cL < candL then cL := candL
                  let comb := if spec.isSeR then cT
                    else dyadicHi (totGrAx * cT + totGrFull * cL) prec
                  if fitCombMax < comb then fitCombMax := comb
                let padW : ℚ :=
                  if !(qHi < sPadLo || sPadHi < qLo) then (if spec.isSeR then 1 else sPadAbs) else 0
                qArr := qArr.push
                  ((vecNorm2UpperRat m0V prec, vecNorm2UpperRat (m0V.extract 0 axisN) prec),
                   (vecNorm2UpperRat m1V prec, vecNorm2UpperRat (m1V.extract 0 axisN) prec),
                   (vecNorm2UpperRat m2V prec, vecNorm2UpperRat (m2V.extract 0 axisN) prec),
                   (vecNorm2UpperRat m6V prec, vecNorm2UpperRat (m6V.extract 0 axisN) prec),
                   fitCombMax, jOpMax, padW, envSh)
              built := built.push qArr
            return built
      if (spanCache.find? (fun (sp, _) => sp == cellSpan)).isNone then
        spanCache := spanCache.push (cellSpan, spanData)

      let ds2 := dyadicHi (ds0 ^ 2) prec
      let ds5 := dyadicHi (ds0 ^ 5) prec
      let ds6 := dyadicHi (ds0 ^ 6) prec
      let naiveGammaLip : ℚ := if spec.isSeR then lipFMax else dyadicHi (2 * lipFMax * totGrFull) prec
      let naiveGammaHess : ℚ := if spec.isSeR then lipJacMax
        else dyadicHi (2 * lipFMax + 4 * lipJacMax * totGrFull * totGrFull) prec
      let naiveErrVal := dyadicHi (peanoVal * ds6 * naiveGlobalM6) prec

      for epsIdx in [0:epsList.size] do
        let epsCur := epsList.getD epsIdx spec.epsMach
        let rndVal (m0 m1 m2 : ℚ) : ℚ :=
          dyadicHi (epsCur * (m0 + (5 / 16 : ℚ) * ds0 * m1 + (1 / 32 : ℚ) * ds2 * m2)) prec
        let rndDer (m0 m1 m2 : ℚ) : ℚ :=
          dyadicHi (epsCur * ((15 / 4 : ℚ) * m0 / ds0 + m1 + c2Der * ds0 * m2)) prec

        -- Pass 1: decoupled global 4-shell bounds on ||Ã - A||_F and ||B̃ - B||_F (incl. s_pad)
        let mut gTrF := Array.replicate 4 (0 : ℚ); let mut gTrA := Array.replicate 4 (0 : ℚ)
        let mut gRnF := Array.replicate 4 (0 : ℚ); let mut gRnA := Array.replicate 4 (0 : ℚ)
        for qArr in spanData do
          for ((m0F, m0A), (m1F, m1A), (m2F, m2A), (m6F, m6A), _, _, padW, envSh) in qArr do
            let tvF := dyadicHi (peanoVal * ds6 * m6F) prec
            let tvA := dyadicHi (peanoVal * ds6 * m6A) prec
            let rvF := rndVal m0F m1F m2F; let rvA := rndVal m0A m1A m2A
            for sh in [0:4] do
              let (rn, gs, je) := envSh.getD sh (0, 0, 0)
              if 0 < rn || 0 < gs || 0 < je then
                let wt : ℚ := if spec.isSeR then 1 else rn
                gTrF := updMax gTrF sh (dyadicHi (tvF * wt) prec)
                gTrA := updMax gTrA sh (dyadicHi (tvA * wt) prec)
                gRnF := updMax gRnF sh (dyadicHi (rvF * wt) prec)
                gRnA := updMax gRnA sh (dyadicHi (rvA * wt) prec)
            if 0 < padW then
              gTrF := updMax gTrF 3 (dyadicHi (tvF * padW) prec)
              gTrA := updMax gTrA 3 (dyadicHi (tvA * padW) prec)
              gRnF := updMax gRnF 3 (dyadicHi (rvF * padW) prec)
              gRnA := updMax gRnA 3 (dyadicHi (rvA * padW) prec)
        let globTrF := monoAbel wScalar gTrF; let globTrA := monoAbel wScalar gTrA
        let globRnF := monoAbel wScalar gRnF; let globRnA := monoAbel wScalar gRnA
        let globTotF := dyadicHi (globTrF + globRnF) prec
        let globTotA := dyadicHi (globTrA + globRnA) prec
        let dErrT := dyadicHi (totGrAx * globTrF + totGrFull * globTrA + globTrF * globTrA) prec
        let dErrR := dyadicHi (totGrAx * globRnF + totGrFull * globRnA +
          globTrF * globRnA + globRnF * globTotA) prec

        -- Pass 2: J(D)(∂D̃ - ∂D) + (J(D̃) - J(D))∂D̃ via CERT-14/CERT-18
        let mut maxTrRad := Array.replicate 4 (0 : ℚ); let mut maxTrTr := Array.replicate 4 (0 : ℚ)
        let mut maxRnRad := Array.replicate 4 (0 : ℚ); let mut maxRnTr := Array.replicate 4 (0 : ℚ)
        for qArr in spanData do
          for ((m0F, m0A), (m1F, m1A), (m2F, m2A), (m6F, m6A), fitCombMax, jOpMax, _, envSh)
              in qArr do
            let tvF := dyadicHi (peanoVal * ds6 * m6F) prec
            let tvA := dyadicHi (peanoVal * ds6 * m6A) prec
            let tdF := dyadicHi (peanoDer * ds5 * m6F) prec
            let tdA := dyadicHi (peanoDer * ds5 * m6A) prec
            let rvF := rndVal m0F m1F m2F; let rvA := rndVal m0A m1A m2A
            let rdF := rndDer m0F m1F m2F; let rdA := rndDer m0A m1A m2A
            if spec.isSeR then
              let jDgT := dyadicHi (peanoDer * ds5 * fitCombMax) prec
              for sh in [0:4] do
                let (rn, gs, je) := envSh.getD sh (0, 0, 0)
                if 0 < rn || 0 < gs || 0 < je then
                  maxTrRad := updMax maxTrRad sh (dyadicHi (2 * (1 / 5 : ℚ) * jDgT * gs) prec)
                  maxRnRad := updMax maxRnRad sh
                    (dyadicHi (2 * (1 / 5 : ℚ) * jOpMax * rdF * gs) prec)
                  maxTrTr := updMax maxTrTr sh
                    (dyadicHi (2 * (1 / 25 : ℚ) * lipJacMax * globTrF * (m1F + tdF) * gs) prec)
                  maxRnTr := updMax maxRnTr sh (dyadicHi (2 * (1 / 25 : ℚ) * lipJacMax *
                    (globTrF * rdF + globRnF * (m1F + tdF + rdF)) * gs) prec)
            else
              let gDgT := dyadicHi (peanoDer * ds5 * fitCombMax) prec
              let gRdF := dyadicHi (jOpMax * (totGrAx * rdF + totGrFull * rdA)) prec
              let gTvF := dyadicHi (totGrAx * tvF + totGrFull * tvA) prec
              let gRvF := dyadicHi (totGrAx * rvF + totGrFull * rvA) prec
              for sh in [0:4] do
                let (rn, gs, je) := envSh.getD sh (0, 0, 0)
                if 0 < rn || 0 < gs || 0 < je then
                  let rgs := dyadicHi (rn * gs) prec
                  let daF := dyadicHi (m1F * rgs + m0F * je) prec
                  let daA := dyadicHi (m1A * rgs + m0A * je) prec
                  let ddaFT := dyadicHi (tdF * rgs + tvF * je) prec
                  let ddaAT := dyadicHi (tdA * rgs + tvA * je) prec
                  let ddaFR := dyadicHi (rdF * rgs + rvF * je) prec
                  let ddaAR := dyadicHi (rdA * rgs + rvA * je) prec
                  let bilT := dyadicHi (daF * globTrA + daA * globTrF +
                    ddaFT * globTrA + ddaAT * globTrF) prec
                  let bilR := dyadicHi (daF * globRnA + daA * globRnF +
                    ddaFT * globRnA + ddaAT * globRnF + ddaFR * globTotA + ddaAR * globTotF) prec
                  let dgT := dyadicHi ((daF + ddaFT) * (totGrAx + globTrA) +
                    (totGrFull + globTrF) * (daA + ddaAT)) prec
                  let dgR := dyadicHi ((daF + ddaFT) * globRnA + ddaFR * (totGrAx + globTotA) +
                    (totGrFull + globTrF) * ddaAR + globRnF * (daA + ddaAT + ddaAR)) prec
                  maxTrRad := updMax maxTrRad sh (dyadicHi (2 * gDgT * rgs) prec)
                  maxRnRad := updMax maxRnRad sh (dyadicHi (2 * gRdF * rgs) prec)
                  maxTrTr := updMax maxTrTr sh
                    (dyadicHi (2 * (jOpMax * (gTvF * je + bilT) + lipJacMax * dErrT * dgT)) prec)
                  maxRnTr := updMax maxRnTr sh (dyadicHi (2 * (jOpMax * (gRvF * je + bilR) +
                    lipJacMax * (dErrT * dgR + dErrR * (dgT + dgR)))) prec)

        let truncTot := dyadicHi (monoAbel wVec maxTrRad + monoAbel wScalar maxTrTr) prec
        let roundTot := dyadicHi (monoAbel wVec maxRnRad + monoAbel wScalar maxRnTr) prec
        let certTot := dyadicHi (truncTot + roundTot) prec

        let naiveErrD := dyadicHi
          (peanoDer * ds5 * naiveGlobalM6 + (6 * epsCur * naiveGlobalM0) / ds0) prec
        let naiveTot := dyadicHi
          (2 * nneiQ * (naiveGammaLip * (naiveErrD + naiveErrVal) * naiveGlobalEnvGrad +
            naiveGammaHess * naiveErrVal * naiveGlobalEnvVal * naiveGlobalEnvGrad)) prec

        let curArr := allEpsResults.getD epsIdx #[]
        allEpsResults := allEpsResults.set! epsIdx (curArr.push {
          stride0 := ds0
          certifiedForceBound := certTot
          truncationForceBound := truncTot
          roundingForceBound := roundTot
          naiveSpectralForceBound := naiveTot
        })
    return allEpsResults

/-- Full end-to-end native Lean 4 `.dp` force-error certifier executing inside `leandp-cert`. -/
def certifyDPModelStridesDyadic (spec : DPModelCertSpecRat) : Array StrideCertResultRat :=
  (certifyDPModelMultiEpsDyadic spec #[spec.epsMach]).getD 0 #[]


end LeanDP.Cert

end
