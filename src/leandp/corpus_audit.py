"""Cross-generational open-source MLIP community corpus auditor (`Issue #4`).

Audits 25+ real open-source DeePMD-kit checkpoints across four architectural generations
(`Gen-1: se_e2_a/se_r`, `Gen-2: DPA-1/DPA-2`, `Gen-3: DPA-3`, `Gen-4: DPA-4 & DPA-4c`)
and across `.pb` (TensorFlow `GraphDef`), `.pth` (TorchScript), `.pt` (PyTorch), and `.dp`
(HDF5) formats in pure Python + NumPy without requiring TensorFlow or PyTorch in `.venv`.

Evaluates four formal + constructive engineering dimensions on every checkpoint:
1. Cryptographic provenance (`sha256`, `source_url`, `type_map`, `rcut`, `sel`);
2. $O(3)$ angular zero-mean/isotropy & within-species/$S_{\\text{sel}}$ slot-invariance pre-gates;
3. Smoothness order ($C^{-1} \\to C^4$), `DPA-4` cascaded `RMSNorm` boundary amplification,
   and high-$T$/high-$P$ `sel`-overflow critical density safety margin;
4. **Constructive Unlocking & Cache-Accuracy Pareto Gains**:
   - `resnet_dt=True` models rescued from legacy `RuntimeError` bans or up to `~2.86 eV/A`
     silent corruption;
   - `fp64 -> fp32` Horner synthesis eliminating `BaseTabulate`'s `float32` U-curve floor;
   - `DPA-4c` Sobolev-Envelope low-rank Mega-Kernel activation + L1/L2 cache fit.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import pickle
import struct
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from leandp.constants import C6_ELIGIBLE_ACTIVATIONS, NON_C2_ACTIVATIONS
from leandp.dp_audit import audit_dp_well_formedness, eval_dpmodel_conservative, load_energy_dpmodel
from leandp.dpa4c_cert import (
    COMPILED_LOW_RANK_BASIS,
    build_dpa4c_tables,
    load_dpa4c_dpmodel,
    load_pt_zip_state_dict,
)
from leandp.fp32_tabulate import (
    convert_dpmodel_to_native_float32,
    synthesize_exact_compressed_dpmodel,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_UPSTREAM_DEEPMD_ROOT = Path(
    os.environ.get("DEEPMD_KIT_ROOT", str(_REPO_ROOT.parent / "deepmd-kit"))
)


@dataclass(frozen=True)
class CorpusEntrySpec:
    """Catalog metadata for a real open-source community checkpoint."""

    model_id: str
    family: str
    generation: str
    rel_or_abs_path: str
    source_url: str
    domain: str
    reference_density_ang3: float = 0.095


COMMUNITY_CORPUS_CATALOG: tuple[CorpusEntrySpec, ...] = (
    # --- Generation 4b: DPA-4c Compressible Foundation Models (5 official scales) ---
    CorpusEntrySpec(
        "DPA4C-Nano-OMol25",
        "DPA-4c",
        "Gen-4 (DPA-4c)",
        "DPA4C-OMol/DPA4C-Nano-OMol25-100M-v20260820.pt",
        "https://huggingface.co/deepmodelingcommunity/DPA4C-OMol/resolve/main/DPA4C-Nano-OMol25-100M-v20260820.pt",
        "Organic & Biomolecular (OMol25-100M)",
        0.100,
    ),
    CorpusEntrySpec(
        "DPA4C-Mini-OMol25",
        "DPA-4c",
        "Gen-4 (DPA-4c)",
        "DPA4C-OMol/DPA4C-Mini-OMol25-100M-v20260820.pt",
        "https://huggingface.co/deepmodelingcommunity/DPA4C-OMol/resolve/main/DPA4C-Mini-OMol25-100M-v20260820.pt",
        "Organic & Biomolecular (OMol25-100M)",
        0.100,
    ),
    CorpusEntrySpec(
        "DPA4C-Neo-OMol25",
        "DPA-4c",
        "Gen-4 (DPA-4c)",
        "DPA4C-OMol/DPA4C-Neo-OMol25-100M-v20260820.pt",
        "https://huggingface.co/deepmodelingcommunity/DPA4C-OMol/resolve/main/DPA4C-Neo-OMol25-100M-v20260820.pt",
        "Organic & Biomolecular (OMol25-100M)",
        0.100,
    ),
    CorpusEntrySpec(
        "DPA4C-Air-OMol25",
        "DPA-4c",
        "Gen-4 (DPA-4c)",
        "DPA4C-OMol/DPA4C-Air-OMol25-100M-v20260820.pt",
        "https://huggingface.co/deepmodelingcommunity/DPA4C-OMol/resolve/main/DPA4C-Air-OMol25-100M-v20260820.pt",
        "Organic & Biomolecular (OMol25-100M)",
        0.100,
    ),
    CorpusEntrySpec(
        "DPA4C-Plus-OMol25",
        "DPA-4c",
        "Gen-4 (DPA-4c)",
        "DPA4C-OMol/DPA4C-Plus-OMol25-100M-v20260820.pt",
        "https://huggingface.co/deepmodelingcommunity/DPA4C-OMol/resolve/main/DPA4C-Plus-OMol25-100M-v20260820.pt",
        "Organic & Biomolecular (OMol25-100M)",
        0.100,
    ),
    # --- Generation 4a: DPA-4 Foundation Models (v1.0 Beta + v1.1+ OMat24 & OMol25 + Water) ---
    CorpusEntrySpec(
        "DPA4-Beta-v1.0",
        "DPA-4 (v1.0)",
        "Gen-4 (DPA-4)",
        "DPA4-Beta/DPA4-Beta.pt",
        "https://huggingface.co/deepmodelingcommunity/DPA4-Beta/resolve/main/DPA4-Beta.pt",
        "Multi-Task Periodic Table Foundation",
        0.095,
    ),
    CorpusEntrySpec(
        "DPA4-Nano-OMat24",
        "DPA-4 (v1.1+)",
        "Gen-4 (DPA-4)",
        "DPA4-OMat24/DPA4-Nano-OMat24-v20260805.pt",
        "https://huggingface.co/deepmodelingcommunity/DPA4-OMat24/resolve/main/DPA4-Nano-OMat24-v20260805.pt",
        "Inorganic Crystals & Alloys (OMat24)",
        0.090,
    ),
    CorpusEntrySpec(
        "DPA4-Mini-OMat24",
        "DPA-4 (v1.1+)",
        "Gen-4 (DPA-4)",
        "DPA4-OMat24/DPA4-Mini-OMat24-v20260805.pt",
        "https://huggingface.co/deepmodelingcommunity/DPA4-OMat24/resolve/main/DPA4-Mini-OMat24-v20260805.pt",
        "Inorganic Crystals & Alloys (OMat24)",
        0.090,
    ),
    CorpusEntrySpec(
        "DPA4-Neo-OMat24",
        "DPA-4 (v1.1+)",
        "Gen-4 (DPA-4)",
        "DPA4-OMat24/DPA4-Neo-OMat24-v20260805.pt",
        "https://huggingface.co/deepmodelingcommunity/DPA4-OMat24/resolve/main/DPA4-Neo-OMat24-v20260805.pt",
        "Inorganic Crystals & Alloys (OMat24)",
        0.090,
    ),
    CorpusEntrySpec(
        "DPA4-Air-OMat24",
        "DPA-4 (v1.1+)",
        "Gen-4 (DPA-4)",
        "DPA4-OMat24/DPA4-Air-OMat24-v20260805.pt",
        "https://huggingface.co/deepmodelingcommunity/DPA4-OMat24/resolve/main/DPA4-Air-OMat24-v20260805.pt",
        "Inorganic Crystals & Alloys (OMat24)",
        0.090,
    ),
    CorpusEntrySpec(
        "DPA4-Plus-OMat24",
        "DPA-4 (v1.1+)",
        "Gen-4 (DPA-4)",
        "DPA4-OMat24/DPA4-Plus-OMat24-v20260805.pt",
        "https://huggingface.co/deepmodelingcommunity/DPA4-OMat24/resolve/main/DPA4-Plus-OMat24-v20260805.pt",
        "Inorganic Crystals & Alloys (OMat24)",
        0.090,
    ),
    CorpusEntrySpec(
        "DPA4-Nano-OMol25",
        "DPA-4 (v1.1+)",
        "Gen-4 (DPA-4)",
        "DPA4-OMol/DPA4-Nano-OMol25-100M-v20260820.pt",
        "https://huggingface.co/deepmodelingcommunity/DPA4-OMol/resolve/main/DPA4-Nano-OMol25-100M-v20260820.pt",
        "Organic & Biomolecular (OMol25-100M)",
        0.100,
    ),
    CorpusEntrySpec(
        "DPA4-Mini-OMol25",
        "DPA-4 (v1.1+)",
        "Gen-4 (DPA-4)",
        "DPA4-OMol/DPA4-Mini-OMol25-100M-v20260820.pt",
        "https://huggingface.co/deepmodelingcommunity/DPA4-OMol/resolve/main/DPA4-Mini-OMol25-100M-v20260820.pt",
        "Organic & Biomolecular (OMol25-100M)",
        0.100,
    ),
    CorpusEntrySpec(
        "DPA4-Neo-OMol25",
        "DPA-4 (v1.1+)",
        "Gen-4 (DPA-4)",
        "DPA4-OMol/DPA4-Neo-OMol25-100M-v20260820.pt",
        "https://huggingface.co/deepmodelingcommunity/DPA4-OMol/resolve/main/DPA4-Neo-OMol25-100M-v20260820.pt",
        "Organic & Biomolecular (OMol25-100M)",
        0.100,
    ),
    CorpusEntrySpec(
        "DPA4-Air-OMol25",
        "DPA-4 (v1.1+)",
        "Gen-4 (DPA-4)",
        "DPA4-OMol/DPA4-Air-OMol25-100M-v20260820.pt",
        "https://huggingface.co/deepmodelingcommunity/DPA4-OMol/resolve/main/DPA4-Air-OMol25-100M-v20260820.pt",
        "Organic & Biomolecular (OMol25-100M)",
        0.100,
    ),
    CorpusEntrySpec(
        "Water-SCAN-DPA4",
        "DPA-4 (v1.1+)",
        "Gen-4 (DPA-4)",
        str(_UPSTREAM_DEEPMD_ROOT / "examples/water/dpa4/lmp/pretrained.pt"),
        "https://github.com/deepmodeling/deepmd-kit/blob/devel/examples/water/dpa4/lmp/pretrained.pt",
        "SCAN-DFT Liquid Water",
        0.100,
    ),
    # --- Generation 3: DPA-3 Line-Graph Message-Passing Foundation Models ---
    CorpusEntrySpec(
        "DPA-3.1-3M",
        "DPA-3",
        "Gen-3 (DPA-3)",
        "DPA-3.1-3M/DPA-3.1-3M.pt",
        "https://huggingface.co/deepmodelingcommunity/DPA-3.1-3M/resolve/main/DPA-3.1-3M.pt",
        "Multi-Task Materials & Molecules (3M)",
        0.095,
    ),
    CorpusEntrySpec(
        "DPA-3.2-5M",
        "DPA-3",
        "Gen-3 (DPA-3)",
        "DPA-3.2-5M/DPA-3.2-5M.pt",
        "https://huggingface.co/deepmodelingcommunity/DPA-3.2-5M/resolve/main/DPA-3.2-5M.pt",
        "Multi-Task Materials & Molecules (5M)",
        0.095,
    ),
    # --- Generation 2: DPA-2 Attention + Repformer Models (Compressible `repinit`) ---
    CorpusEntrySpec(
        "DPA-2.4-7M",
        "DPA-2",
        "Gen-2 (DPA-1/2)",
        "DPA-2.4-7M/dpa-2.4-7M.pt",
        "https://huggingface.co/deepmodelingcommunity/DPA-2.4-7M/resolve/main/dpa-2.4-7M.pt",
        "Multi-Task Periodic Table Foundation (7M)",
        0.095,
    ),
    CorpusEntrySpec(
        "Water-SCAN-DPA2",
        "DPA-2",
        "Gen-2 (DPA-1/2)",
        str(_UPSTREAM_DEEPMD_ROOT / "examples/water/dpa2/frozen_model.pth"),
        "https://github.com/deepmodeling/deepmd-kit/blob/devel/examples/water/dpa2/frozen_model.pth",
        "SCAN-DFT Liquid Water",
        0.100,
    ),
    # --- Generation 1: Real DFT AIMD `.pb` & `.pth` Smooth-Edition Models (Compressible!) ---
    CorpusEntrySpec(
        "Water-SCAN-SeA-PT",
        "se_e2_a",
        "Gen-1 (se_e2_a/se_r)",
        str(_UPSTREAM_DEEPMD_ROOT / "source/tests/infer/deeppot_sea.pth"),
        "https://github.com/deepmodeling/deepmd-kit/blob/devel/source/tests/infer/deeppot_sea.pth",
        "SCAN-DFT Liquid Water (TorchScript)",
        0.100,
    ),
    CorpusEntrySpec(
        "LYC-Li3YCl6-SSE",
        "se_e2_a",
        "Gen-1 (se_e2_a/se_r)",
        "Selvauma/LYC1_pure.pb",
        "https://huggingface.co/Selvauma/lyc-sse-deepmd/resolve/main/model/LYC1_pure.pb",
        "Superionic Halide Solid Electrolyte (Li3YCl6)",
        0.068,
    ),
    CorpusEntrySpec(
        "LYCF-Li3YCl5.2F0.8-SSE",
        "se_e2_a",
        "Gen-1 (se_e2_a/se_r)",
        "Selvauma/LYC1_F08.pb",
        "https://huggingface.co/Selvauma/lyc-sse-deepmd/resolve/main/model/LYC1_F08.pb",
        "F-Doped Halide Solid Electrolyte",
        0.070,
    ),
    CorpusEntrySpec(
        "Na-O2-Air-Battery",
        "se_e2_a",
        "Gen-1 (se_e2_a/se_r)",
        "Selvauma/na_air_production.pb",
        "https://huggingface.co/Selvauma/na-air-deepmd/resolve/main/model/na_air_production.pb",
        "Na-Air Battery Discharge AIMD",
        0.085,
    ),
    CorpusEntrySpec(
        "NVO-NaV2O5-Primary",
        "se_e2_a",
        "Gen-1 (se_e2_a/se_r)",
        "Selvauma/nvo_sn_primary.pb",
        "https://huggingface.co/Selvauma/nvo-deepmd/resolve/main/model/nvo_sn_primary.pb",
        "Sn-Doped NaV2O5 Cathode AIMD",
        0.088,
    ),
    CorpusEntrySpec(
        "NVO-NaV2O5-Variant2",
        "se_e2_a",
        "Gen-1 (se_e2_a/se_r)",
        "Selvauma/nvo_sn_variant2.pb",
        "https://huggingface.co/Selvauma/nvo-deepmd/resolve/main/model/nvo_sn_variant2.pb",
        "Sn-Doped NaV2O5 Cathode Variant",
        0.088,
    ),
    CorpusEntrySpec(
        "MgF2-Li-Interphase",
        "se_e2_a",
        "Gen-1 (se_e2_a/se_r)",
        "Selvauma/MgF2_Li.pb",
        "https://huggingface.co/Selvauma/sses-coating-deepmd/resolve/main/model/MgF2_Li.pb",
        "MgF2/Li Anode Coating Interphase",
        0.092,
    ),
    CorpusEntrySpec(
        "ZnCl2-Li-Interphase",
        "se_e2_a",
        "Gen-1 (se_e2_a/se_r)",
        "Selvauma/ZnCl2_Li.pb",
        "https://huggingface.co/Selvauma/sses-coating-deepmd/resolve/main/model/ZnCl2_Li.pb",
        "ZnCl2/Li Anode Coating Interphase",
        0.085,
    ),
    CorpusEntrySpec(
        "Li-S-Polysulfide-Rxn",
        "se_e2_a",
        "Gen-1 (se_e2_a/se_r)",
        "Selvauma/ps_reaction.pb",
        "https://huggingface.co/Selvauma/ps-polysulfide-deepmd/resolve/main/model/ps_reaction.pb",
        "Reactive Li-S Polysulfide Conversion",
        0.082,
    ),
    CorpusEntrySpec(
        "LeanDP-Frozen-Water-SeA",
        "se_e2_a",
        "Gen-1 (se_e2_a/se_r)",
        str(_REPO_ROOT / "datasets/frozen/water_spc_se_e2_a.dp"),
        "https://github.com/askusk521-cyber/LeanDP/blob/main/datasets/frozen/water_spc_se_e2_a.dp",
        "Condensed Liquid Water (.dp HDF5)",
        0.100,
    ),
    CorpusEntrySpec(
        "LeanDP-Frozen-Cu-SeA",
        "se_e2_a",
        "Gen-1 (se_e2_a/se_r)",
        str(_REPO_ROOT / "datasets/frozen/copper_fcc_se_e2_a.dp"),
        "https://github.com/askusk521-cyber/LeanDP/blob/main/datasets/frozen/copper_fcc_se_e2_a.dp",
        "FCC Copper Metal (.dp HDF5)",
        0.085,
    ),
    CorpusEntrySpec(
        "LeanDP-Frozen-Cu-SeR",
        "se_r",
        "Gen-1 (se_e2_a/se_r)",
        str(_REPO_ROOT / "datasets/frozen/copper_fcc_se_r.dp"),
        "https://github.com/askusk521-cyber/LeanDP/blob/main/datasets/frozen/copper_fcc_se_r.dp",
        "FCC Copper Radial (.dp HDF5)",
        0.085,
    ),
    CorpusEntrySpec(
        "LeanDP-Frozen-Malonaldehyde-SeA",
        "se_e2_a",
        "Gen-1 (se_e2_a/se_r)",
        str(_REPO_ROOT / "datasets/frozen/malonaldehyde_reactive_se_e2_a.dp"),
        "https://github.com/askusk521-cyber/LeanDP/blob/main/datasets/frozen/malonaldehyde_reactive_se_e2_a.dp",
        "Intramolecular Proton Transfer (.dp HDF5)",
        0.090,
    ),
)


# ---------------------------------------------------------------------------
# Zero-dependency Protobuf wire-format reader for TensorFlow `GraphDef` `.pb`
# ---------------------------------------------------------------------------


def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
    raise ValueError("Truncated protobuf varint")


def _skip_field(buf: memoryview, pos: int, wire_type: int) -> int:
    if wire_type == 0:
        _, pos = _read_varint(buf, pos)
        return pos
    if wire_type == 1:
        return pos + 8
    if wire_type == 2:
        ln, pos = _read_varint(buf, pos)
        return pos + ln
    if wire_type == 5:
        return pos + 4
    raise ValueError(f"Unsupported protobuf wire_type={wire_type}")


def _parse_tensor_shape(buf: memoryview) -> tuple[int, ...]:
    dims: list[int] = []
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field_no, wire = tag >> 3, tag & 0x7
        if field_no == 2 and wire == 2:
            ln, pos = _read_varint(buf, pos)
            sub = buf[pos : pos + ln]
            pos += ln
            spos = 0
            dim_sz = 0
            while spos < len(sub):
                stag, spos = _read_varint(sub, spos)
                sf, sw = stag >> 3, stag & 0x7
                if sf == 1 and sw == 0:
                    raw_sz, spos = _read_varint(sub, spos)
                    if raw_sz >= (1 << 63):
                        raw_sz -= 1 << 64
                    dim_sz = int(raw_sz)
                else:
                    spos = _skip_field(sub, spos, sw)
            dims.append(dim_sz)
        else:
            pos = _skip_field(buf, pos, wire)
    return tuple(dims)


def _parse_tensor_proto(buf: memoryview) -> Any:
    dtype_enum = 0
    shape: tuple[int, ...] = ()
    raw_content: bytes | None = None
    float_vals: list[float] = []
    double_vals: list[float] = []
    int_vals: list[int] = []
    string_vals: list[bytes] = []

    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field_no, wire = tag >> 3, tag & 0x7
        if field_no == 1 and wire == 0:
            dtype_enum, pos = _read_varint(buf, pos)
        elif field_no == 2 and wire == 2:
            ln, pos = _read_varint(buf, pos)
            shape = _parse_tensor_shape(buf[pos : pos + ln])
            pos += ln
        elif field_no == 4 and wire == 2:
            ln, pos = _read_varint(buf, pos)
            raw_content = bytes(buf[pos : pos + ln])
            pos += ln
        elif field_no == 5:
            if wire == 5:
                float_vals.append(struct.unpack_from("<f", buf, pos)[0])
                pos += 4
            elif wire == 2:
                ln, pos = _read_varint(buf, pos)
                cnt = ln // 4
                float_vals.extend(struct.unpack_from(f"<{cnt}f", buf, pos))
                pos += ln
            else:
                pos = _skip_field(buf, pos, wire)
        elif field_no == 6:
            if wire == 1:
                double_vals.append(struct.unpack_from("<d", buf, pos)[0])
                pos += 8
            elif wire == 2:
                ln, pos = _read_varint(buf, pos)
                cnt = ln // 8
                double_vals.extend(struct.unpack_from(f"<{cnt}d", buf, pos))
                pos += ln
            else:
                pos = _skip_field(buf, pos, wire)
        elif field_no in (7, 10):
            if wire == 0:
                v, pos = _read_varint(buf, pos)
                if v >= (1 << 63):
                    v -= 1 << 64
                int_vals.append(int(v))
            elif wire == 2:
                ln, pos = _read_varint(buf, pos)
                end = pos + ln
                while pos < end:
                    v, pos = _read_varint(buf, pos)
                    if v >= (1 << 63):
                        v -= 1 << 64
                    int_vals.append(int(v))
            else:
                pos = _skip_field(buf, pos, wire)
        elif field_no == 8 and wire == 2:
            ln, pos = _read_varint(buf, pos)
            string_vals.append(bytes(buf[pos : pos + ln]))
            pos += ln
        else:
            pos = _skip_field(buf, pos, wire)

    if dtype_enum == 7:  # DT_STRING
        return string_vals[0] if len(string_vals) == 1 else string_vals
    dt_map = {1: np.float32, 2: np.float64, 3: np.int32, 9: np.int64, 10: np.bool_}
    np_dt = dt_map.get(dtype_enum)
    if np_dt is None:
        return None
    if raw_content is not None and len(raw_content) > 0:
        arr = np.frombuffer(raw_content, dtype=np_dt).copy()
    elif dtype_enum == 1:
        arr = np.asarray(float_vals, dtype=np.float32)
    elif dtype_enum == 2:
        arr = np.asarray(double_vals, dtype=np.float64)
    elif dtype_enum in (3, 9, 10):
        arr = np.asarray(int_vals, dtype=np_dt)
    else:
        arr = np.empty((0,), dtype=np_dt)

    if shape and int(np.prod(shape)) == arr.size:
        return arr.reshape(shape)
    if not shape and arr.size == 1:
        return arr.reshape(())
    return arr


def _extract_attr_value_tensor(attr_entry: memoryview) -> tuple[str, memoryview | None]:
    key = ""
    val_buf: memoryview | None = None
    pos = 0
    while pos < len(attr_entry):
        tag, pos = _read_varint(attr_entry, pos)
        f_no, wire = tag >> 3, tag & 0x7
        if f_no == 1 and wire == 2:
            ln, pos = _read_varint(attr_entry, pos)
            key = bytes(attr_entry[pos : pos + ln]).decode("utf-8", errors="replace")
            pos += ln
        elif f_no == 2 and wire == 2:
            ln, pos = _read_varint(attr_entry, pos)
            val_buf = attr_entry[pos : pos + ln]
            pos += ln
        else:
            pos = _skip_field(attr_entry, pos, wire)
    if key != "value" or val_buf is None:
        return key, None
    vpos = 0
    while vpos < len(val_buf):
        vtag, vpos = _read_varint(val_buf, vpos)
        vf, vw = vtag >> 3, vtag & 0x7
        if vf == 8 and vw == 2:
            ln, vpos = _read_varint(val_buf, vpos)
            return key, val_buf[vpos : vpos + ln]
        vpos = _skip_field(val_buf, vpos, vw)
    return key, None


def parse_tf_pb_graphdef(
    pb_path: Path | str,
) -> tuple[dict[str, Any], set[str], dict[str, list[str]]]:
    """Extract all `Const` tensors, op names, and `TabulateFusion*` inputs from a `.pb` file."""
    raw = Path(pb_path).read_bytes()
    mv = memoryview(raw)
    consts: dict[str, Any] = {}
    ops: set[str] = set()
    tab_inputs: dict[str, list[str]] = {}

    pos = 0
    n = len(mv)
    while pos < n:
        tag, pos = _read_varint(mv, pos)
        field_no, wire = tag >> 3, tag & 0x7
        if field_no == 1 and wire == 2:  # GraphDef.node
            ln, pos = _read_varint(mv, pos)
            nbuf = mv[pos : pos + ln]
            pos += ln
            npos = 0
            node_name = ""
            node_op = ""
            inputs: list[str] = []
            tensor_mv: memoryview | None = None
            while npos < len(nbuf):
                ntag, npos = _read_varint(nbuf, npos)
                nf, nw = ntag >> 3, ntag & 0x7
                if nf == 1 and nw == 2:
                    sln, npos = _read_varint(nbuf, npos)
                    node_name = bytes(nbuf[npos : npos + sln]).decode("utf-8", errors="replace")
                    npos += sln
                elif nf == 2 and nw == 2:
                    sln, npos = _read_varint(nbuf, npos)
                    node_op = bytes(nbuf[npos : npos + sln]).decode("utf-8", errors="replace")
                    npos += sln
                elif nf == 3 and nw == 2:
                    sln, npos = _read_varint(nbuf, npos)
                    inputs.append(bytes(nbuf[npos : npos + sln]).decode("utf-8", errors="replace"))
                    npos += sln
                elif nf == 5 and nw == 2:
                    aln, npos = _read_varint(nbuf, npos)
                    if node_op in ("", "Const"):
                        k, tmv = _extract_attr_value_tensor(nbuf[npos : npos + aln])
                        if k == "value" and tmv is not None:
                            tensor_mv = tmv
                    npos += aln
                else:
                    npos = _skip_field(nbuf, npos, nw)
            if node_op:
                ops.add(node_op)
            if node_op == "Const" and tensor_mv is not None:
                consts[node_name] = _parse_tensor_proto(tensor_mv)
            elif "TabulateFusion" in node_op and "Grad" not in node_op:
                tab_inputs[node_name] = inputs
        else:
            pos = _skip_field(mv, pos, wire)
    return consts, ops, tab_inputs


def _simulate_stock_fp32_divided_diff_from_fp64_table(
    table_fp64: np.ndarray,
    info_fp64: np.ndarray,
) -> np.ndarray:
    """Reconstruct stock `BaseTabulate` `float32` table from lossless `[v_l, d_l, d2_l/2]` cols."""
    ll, uu, _ext_uu, s0, s1, _ = [float(x) for x in info_fp64[:6]]
    nspline, cols = table_fp64.shape
    n_fine = round((uu - ll) / s0)

    # Stock BaseTabulate quantizes knot values & 1st/2nd derivatives to float32 BEFORE 1/h^5!
    v_l = table_fp64[:, 0::6].astype(np.float32)
    d_l = table_fp64[:, 1::6].astype(np.float32)
    d2_l = (2.0 * table_fp64[:, 2::6]).astype(np.float32)

    tt = np.full((nspline, 1), np.float32(s1), dtype=np.float32)
    tt[:n_fine, :] = np.float32(s0)

    # Recover right-endpoint knot values: for k < nspline - 1, v_r[k] = v_l[k + 1];
    # for last interval k = nspline - 1, evaluate exact polynomial at h = s1 before f32 cast!
    v_r = np.empty_like(v_l)
    d_r = np.empty_like(d_l)
    d2_r = np.empty_like(d2_l)
    v_r[:-1] = v_l[1:]
    d_r[:-1] = d_l[1:]
    d2_r[:-1] = d2_l[1:]

    last = table_fp64[-1:]
    h_end = s1
    c0, c1, c2, c3, c4, c5 = (last[:, j::6] for j in range(6))
    v_r[-1:] = (c0 + h_end * (c1 + h_end * (c2 + h_end * (c3 + h_end * (c4 + h_end * c5))))).astype(
        np.float32
    )
    d_r[-1:] = (
        c1 + h_end * (2.0 * c2 + h_end * (3.0 * c3 + h_end * (4.0 * c4 + 5.0 * c5 * h_end)))
    ).astype(np.float32)
    d2_r[-1:] = (2.0 * c2 + h_end * (6.0 * c3 + h_end * (12.0 * c4 + 20.0 * c5 * h_end))).astype(
        np.float32
    )

    hh = v_r - v_l
    out = np.zeros((nspline, cols), dtype=np.float32)
    out[:, 0::6] = v_l
    out[:, 1::6] = d_l
    out[:, 2::6] = np.float32(0.5) * d2_l
    out[:, 3::6] = (
        np.float32(20.0) * hh
        - (np.float32(8.0) * d_r + np.float32(12.0) * d_l) * tt
        - (np.float32(3.0) * d2_l - d2_r) * tt * tt
    ) / (np.float32(2.0) * tt * tt * tt)
    out[:, 4::6] = (
        np.float32(-30.0) * hh
        + (np.float32(14.0) * d_r + np.float32(16.0) * d_l) * tt
        + (np.float32(3.0) * d2_l - np.float32(2.0) * d2_r) * tt * tt
    ) / (np.float32(2.0) * tt * tt * tt * tt)
    out[:, 5::6] = (
        np.float32(12.0) * hh - np.float32(6.0) * (d_r + d_l) * tt + (d2_r - d2_l) * tt * tt
    ) / (np.float32(2.0) * tt * tt * tt * tt * tt)
    return out


def rehydrate_tf_pb_to_dpmodel(pb_path: Path | str) -> tuple[Any, dict[str, Any], bool]:
    """Rehydrate a DeePMD `.pb` `se_e2_a`/`se_r` GraphDef into a live `dpmodel` `EnergyModel`.

    Supports BOTH uncompressed `.pb` models (`filter_type_*/matrix_*`) AND pre-compressed
    `TabulateFusionSeA` `.pb` models (`Const` spline tables + `table_info`).
    Returns `(energy_model_or_none, model_config_dict, already_tabulated_in_pb)`.
    """
    consts, ops, tab_inputs = parse_tf_pb_graphdef(pb_path)
    already_compressed = any("TabulateFusion" in op or "Compress" in op for op in ops)

    raw_conf = consts.get("training_attr/training_conf")
    if raw_conf is None:
        raw_conf = consts.get("train_attr/training_script")
    if isinstance(raw_conf, bytes):
        train_conf = json.loads(raw_conf.decode("utf-8"))
    elif isinstance(raw_conf, list) and raw_conf and isinstance(raw_conf[0], bytes):
        train_conf = json.loads(raw_conf[0].decode("utf-8"))
    else:
        raise ValueError(f"Missing `training_conf`/`training_script` inside {pb_path}")

    model_cfg = train_conf.get("model", train_conf)
    desc_cfg = dict(model_cfg["descriptor"])
    fit_cfg = dict(model_cfg.get("fitting_net", {}))
    type_map = list(model_cfg.get("type_map", []))
    dtype_str = str(desc_cfg.get("type", "se_e2_a")).lower()
    if dtype_str == "se_a":
        dtype_str = "se_e2_a"

    if dtype_str not in ("se_e2_a", "se_r"):
        return None, model_cfg, already_compressed

    t_avg = np.asarray(consts["descrpt_attr/t_avg"], dtype=np.float64)
    t_std = np.asarray(consts["descrpt_attr/t_std"], dtype=np.float64)
    ntypes = len(type_map) if type_map else int(t_avg.shape[0])
    sel = [int(x) for x in desc_cfg["sel"]]
    width = 1 if dtype_str == "se_r" else 4
    davg = t_avg.reshape(ntypes, sum(sel), width)
    dstd = t_std.reshape(ntypes, sum(sel), width)

    type_one_side = bool(desc_cfg.get("type_one_side", False))
    neuron = [int(x) for x in desc_cfg["neuron"]]
    desc_act = str(desc_cfg.get("activation_function", "tanh"))
    prec_raw = str(desc_cfg.get("precision", "float64")).lower()
    prec = "float32" if "32" in prec_raw else "float64"

    emb_nets: list[dict[str, Any]] = []
    if already_compressed:
        # Build zero-placeholder embedding weights so DescrptSeA instantiates cleanly,
        # then attach the exact GraphDef TabulateFusionSeA `compress_data` & `compress_info`!
        n_emb = ntypes if type_one_side else (ntypes * ntypes)
        dims = [1, *neuron]
        for _ in range(n_emb):
            layers = []
            for l_idx in range(len(neuron)):
                n_in, n_out = dims[l_idx], dims[l_idx + 1]
                has_res = (l_idx == 0 and n_out in (1, 2)) or (
                    l_idx > 0 and n_out in (n_in, 2 * n_in)
                )
                layers.append(
                    {
                        "activation_function": desc_act,
                        "precision": prec,
                        "resnet": has_res,
                        "trainable": True,
                        "@variables": {
                            "w": np.zeros((n_in, n_out), dtype=np.float64),
                            "b": np.zeros((n_out,), dtype=np.float64),
                        },
                    }
                )
            emb_nets.append({"layers": layers})
    elif type_one_side:
        for tj in range(ntypes):
            layers = []
            for l_idx in range(1, len(neuron) + 1):
                w = consts[f"filter_type_all/matrix_{l_idx}_{tj}"]
                b = consts[f"filter_type_all/bias_{l_idx}_{tj}"]
                idt = consts.get(f"filter_type_all/idt_{l_idx}_{tj}")
                n_in, n_out = w.shape
                has_res = (l_idx == 1 and n_out in (1, 2)) or (
                    l_idx > 1 and n_out in (n_in, 2 * n_in)
                )
                vdict: dict[str, Any] = {"w": w, "b": b.reshape(-1)}
                if idt is not None:
                    vdict["idt"] = idt.reshape(-1)
                layers.append(
                    {
                        "activation_function": desc_act,
                        "precision": prec,
                        "resnet": has_res,
                        "trainable": True,
                        "@variables": vdict,
                    }
                )
            emb_nets.append({"layers": layers})
    else:
        for tj in range(ntypes):
            for ti in range(ntypes):
                layers = []
                for l_idx in range(1, len(neuron) + 1):
                    w = consts[f"filter_type_{ti}/matrix_{l_idx}_{tj}"]
                    b = consts[f"filter_type_{ti}/bias_{l_idx}_{tj}"]
                    idt = consts.get(f"filter_type_{ti}/idt_{l_idx}_{tj}")
                    n_in, n_out = w.shape
                    has_res = (l_idx == 1 and n_out in (1, 2)) or (
                        l_idx > 1 and n_out in (n_in, 2 * n_in)
                    )
                    vdict = {"w": w, "b": b.reshape(-1)}
                    if idt is not None:
                        vdict["idt"] = idt.reshape(-1)
                    layers.append(
                        {
                            "activation_function": desc_act,
                            "precision": prec,
                            "resnet": has_res,
                            "trainable": True,
                            "@variables": vdict,
                        }
                    )
                emb_nets.append({"layers": layers})

    fit_neuron = [int(x) for x in fit_cfg.get("neuron", [240, 240, 240])]
    fit_act = str(fit_cfg.get("activation_function", "tanh"))
    fit_prec_raw = str(fit_cfg.get("precision", prec)).lower()
    fit_prec = "float32" if "32" in fit_prec_raw else "float64"
    fit_resnet_dt = bool(fit_cfg.get("resnet_dt", True))

    fit_nets: list[dict[str, Any]] = []
    for ti in range(ntypes):
        flayers: list[dict[str, Any]] = []
        for l_idx in range(len(fit_neuron)):
            w = consts[f"layer_{l_idx}_type_{ti}/matrix"]
            b = consts[f"layer_{l_idx}_type_{ti}/bias"]
            idt = consts.get(f"layer_{l_idx}_type_{ti}/idt")
            n_in, n_out = w.shape
            vdict = {"w": w, "b": b.reshape(-1)}
            if idt is not None:
                vdict["idt"] = idt.reshape(-1)
            flayers.append(
                {
                    "activation_function": fit_act,
                    "precision": fit_prec,
                    "resnet": (n_in == n_out) or (n_out == 2 * n_in),
                    "trainable": True,
                    "@variables": vdict,
                }
            )
        fw = consts[f"final_layer_type_{ti}/matrix"]
        fb = consts[f"final_layer_type_{ti}/bias"]
        flayers.append(
            {
                "activation_function": "none",
                "precision": fit_prec,
                "resnet": False,
                "trainable": True,
                "@variables": {"w": fw, "b": fb.reshape(-1)},
            }
        )
        fit_nets.append({"layers": flayers})

    bias_atom_e = consts.get("fitting_attr/t_bias_atom_e")
    if bias_atom_e is None:
        bias_atom_e = consts.get("fitting_attr/t_atom_ener")
    if bias_atom_e is None:
        bias_atom_e = consts.get("t_bias_atom_e", np.zeros((ntypes,), dtype=np.float64))
    bias_atom_e = np.asarray(bias_atom_e, dtype=np.float64).reshape(ntypes, 1)

    raw_dp_dict: dict[str, Any] = {
        "type_map": type_map,
        "descriptor": {
            "type": dtype_str,
            "rcut": float(desc_cfg["rcut"]),
            "rcut_smth": float(desc_cfg["rcut_smth"]),
            "sel": sel,
            "neuron": neuron,
            "axis_neuron": int(desc_cfg.get("axis_neuron", desc_cfg.get("n_axis_neuron", 16))),
            "resnet_dt": bool(desc_cfg.get("resnet_dt", False)),
            "type_one_side": type_one_side,
            "set_davg_zero": bool(desc_cfg.get("set_davg_zero", False)),
            "activation_function": desc_act,
            "precision": prec,
            "embeddings": {"networks": emb_nets},
            "@variables": {"davg": davg, "dstd": dstd},
        },
        "fitting_net": {
            "neuron": fit_neuron,
            "activation_function": fit_act,
            "resnet_dt": fit_resnet_dt,
            "precision": fit_prec,
            "mixed_types": False,
            "nets": {"networks": fit_nets},
            "@variables": {"bias_atom_e": bias_atom_e},
        },
    }
    dp_model = load_energy_dpmodel(raw_dp_dict)
    # `EnergyModel.call` adds both `fitting_net.bias_atom_e` and `atomic_model.out_bias`;
    # `bias_atom_e` is already populated on `fitting_net`, so leave `out_bias` unset/zero.

    if already_compressed:
        comp_data: list[np.ndarray] = []
        comp_info: list[np.ndarray] = []
        if type_one_side:
            for ii in range(ntypes):
                sfx = "" if ii == 0 else f"_{ii}"
                nname = f"filter_type_all/TabulateFusionSeA{sfx}"
                inps = tab_inputs.get(nname, [])
                if len(inps) >= 2 and inps[0] in consts and inps[1] in consts:
                    comp_data.append(np.asarray(consts[inps[0]], dtype=np.float64))
                    comp_info.append(np.asarray(consts[inps[1]], dtype=np.float64))
                else:
                    comp_data.append(np.zeros((0, 0), dtype=np.float64))
                    comp_info.append(np.zeros((0,), dtype=np.float64))
        else:
            for emb_idx in range(ntypes * ntypes):
                ii = emb_idx // ntypes
                ti = emb_idx % ntypes
                sfx = "" if ii == 0 else f"_{ii}"
                nname = f"filter_type_{ti}/TabulateFusionSeA{sfx}"
                inps = tab_inputs.get(nname, [])
                if len(inps) >= 2 and inps[0] in consts and inps[1] in consts:
                    comp_data.append(np.asarray(consts[inps[0]], dtype=np.float64))
                    comp_info.append(np.asarray(consts[inps[1]], dtype=np.float64))
                else:
                    comp_data.append(np.zeros((0, 0), dtype=np.float64))
                    comp_info.append(np.zeros((0,), dtype=np.float64))
        dp_model.atomic_model.descriptor.compress_data = comp_data
        dp_model.atomic_model.descriptor.compress_info = comp_info
        dp_model.atomic_model.descriptor.compress = True

    return dp_model, model_cfg, already_compressed


# ---------------------------------------------------------------------------
# Pure-NumPy TorchScript `.pth` & Eager `.pt` Inspector
# ---------------------------------------------------------------------------


def _load_any_torch_zip(pt_or_pth: Path) -> tuple[str, Any, dict[str, np.ndarray]]:
    """Return `('eager_dict' | 'torchscript', root_obj, flat_tensors)` in pure NumPy."""
    dtype_map = {
        "FloatStorage": np.float32,
        "DoubleStorage": np.float64,
        "LongStorage": np.int64,
        "IntStorage": np.int32,
        "ShortStorage": np.int16,
        "CharStorage": np.int8,
        "ByteStorage": np.uint8,
        "BoolStorage": np.bool_,
        "HalfStorage": np.float16,
    }
    with zipfile.ZipFile(pt_or_pth, "r") as zf:
        names = set(zf.namelist())
        is_ts = any("/code/__torch__/" in n for n in names)
        if not is_ts:
            tensors, extra = load_pt_zip_state_dict(pt_or_pth)
            return "eager_dict", extra, tensors

        pkl_name = next(n for n in zf.namelist() if n.endswith("/data.pkl") or n == "data.pkl")
        prefix = pkl_name[: -len("/data.pkl")] if pkl_name.endswith("/data.pkl") else ""
        flat_tensors: dict[str, np.ndarray] = {}

        class _TSUnpickler(pickle.Unpickler):
            _SAFE_GLOBALS: dict[tuple[str, str], Any] = {
                ("collections", "OrderedDict"): dict,
                ("builtins", "set"): set,
                ("builtins", "frozenset"): frozenset,
                ("builtins", "slice"): slice,
                ("builtins", "dict"): dict,
                ("builtins", "list"): list,
                ("builtins", "tuple"): tuple,
                ("builtins", "object"): object,
                ("builtins", "complex"): complex,
                ("builtins", "bytearray"): bytearray,
            }

            def find_class(self, module: str, name: str) -> Any:
                if name == "_rebuild_tensor_v2":

                    def _reb(
                        st: np.ndarray,
                        off: int,
                        sz: tuple[int, ...],
                        _strd: tuple[int, ...],
                        *_: Any,
                    ) -> np.ndarray:
                        numel = int(np.prod(sz)) if len(sz) > 0 else 1
                        arr = st[off : off + numel].reshape(sz).copy()
                        flat_tensors[f"tensor_{len(flat_tensors)}"] = arr
                        return arr

                    return _reb
                if name.startswith(("restore_", "build_")):
                    return lambda val, *_: val
                if "Storage" in name or module.startswith(("__torch__", "torch")):
                    return type(
                        name,
                        (),
                        {
                            "__init__": lambda self, *a, **k: None,
                            "__setstate__": lambda self, st: self.__dict__.update(
                                st if isinstance(st, dict) else {"_state": st}
                            ),
                        },
                    )
                if (module, name) in self._SAFE_GLOBALS:
                    return self._SAFE_GLOBALS[(module, name)]
                raise pickle.UnpicklingError(
                    f"Disallowed pickle global in TorchScript archive: {module}.{name}"
                )

            def persistent_load(self, pid: Any) -> Any:
                if isinstance(pid, tuple) and pid[0] == "storage":
                    _, st_cls, key, _, _ = pid
                    st_name = getattr(st_cls, "__name__", str(st_cls))
                    if st_name not in dtype_map:
                        raise pickle.UnpicklingError(
                            f"Unsupported TorchScript storage dtype: {st_name}"
                        )
                    dt = dtype_map[st_name]
                    dpath = (
                        f"{prefix}/data/{key}"
                        if f"{prefix}/data/{key}" in names
                        else f"{prefix}/constants/{key}"
                    )
                    return np.frombuffer(zf.read(dpath), dtype=dt).copy()
                return pid

        obj = _TSUnpickler(io.BytesIO(zf.read(pkl_name))).load()
        return "torchscript", obj, flat_tensors


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _critical_overflow_density(rcut: float, sel_total: int, g_fluct: float = 1.35) -> float:
    vol = (4.0 / 3.0) * math.pi * (float(rcut) ** 3)
    return float(sel_total) / (vol * g_fluct)


def _extract_model_cfg_from_pt_extra(extra: dict[str, Any]) -> tuple[dict[str, Any], bool, int]:
    """Handle both single-task `model_params` and multi-task `shared_dict` + `model_dict`."""
    mp = extra.get("model_params", extra)
    if "descriptor" in mp:
        return mp, False, 1
    if "model_dict" in mp and isinstance(mp["model_dict"], dict):
        heads = mp["model_dict"]
        first_cfg = dict(next(iter(heads.values())))
        shared = mp.get("shared_dict", {})
        if isinstance(first_cfg.get("descriptor"), str) and first_cfg["descriptor"] in shared:
            first_cfg["descriptor"] = shared[first_cfg["descriptor"]]
        if isinstance(first_cfg.get("type_map"), str) and first_cfg["type_map"] in shared:
            first_cfg["type_map"] = shared[first_cfg["type_map"]]
        return first_cfg, True, len(heads)
    return mp, False, 1


def _probe_se_fp32_precision_gain(
    dp_model: Any,
    rcut: float,
    *,
    already_compressed: bool = False,
) -> tuple[float, float, float, int]:
    """Measure `float32` stock `BaseTabulate` vs `LeanDP fp64->fp32` Horner gain on `.pb`."""
    from copy import deepcopy

    ntypes = int(dp_model.atomic_model.descriptor.get_ntypes())
    rng = np.random.default_rng(2026)
    grid = np.array(
        [[x, y, z] for x in (0.0, 2.15, 4.30) for y in (0.0, 2.15) for z in (0.0, 2.15)],
        dtype=np.float64,
    )
    coords = grid + rng.normal(0.0, 0.06, size=grid.shape)
    atypes = np.arange(coords.shape[0], dtype=np.int64) % ntypes
    _ = rcut

    if already_compressed:
        # Compare against exact fp64 tabulated reference:
        # 1. Stock float32 BaseTabulate: quantize knot (vv, dd, d2) to float32 BEFORE 1/h^5
        # 2. LeanDP fp64->fp32 Horner: cast finished fp64 [a0..a5] coefficients to float32
        _, f_ref, _ = eval_dpmodel_conservative(dp_model, coords, atypes, None)

        lean32 = convert_dpmodel_to_native_float32(dp_model)
        lean32.atomic_model.descriptor.compress_data = [
            arr.astype(np.float32) for arr in dp_model.atomic_model.descriptor.compress_data
        ]
        lean32.atomic_model.descriptor.compress_info = [
            arr.astype(np.float32) for arr in dp_model.atomic_model.descriptor.compress_info
        ]
        lean32.atomic_model.descriptor.compress = True

        stock32 = deepcopy(lean32)
        stock32.atomic_model.descriptor.compress_data = [
            _simulate_stock_fp32_divided_diff_from_fp64_table(t64, i64)
            if t64.size > 0
            else t64.astype(np.float32)
            for t64, i64 in zip(
                dp_model.atomic_model.descriptor.compress_data,
                dp_model.atomic_model.descriptor.compress_info,
                strict=True,
            )
        ]

        _, f_st, _ = eval_dpmodel_conservative(stock32, coords, atypes, None)
        _, f_ln, _ = eval_dpmodel_conservative(lean32, coords, atypes, None)
        err_st = float(np.max(np.linalg.norm(f_st - f_ref, axis=-1)))
        err_ln = float(np.max(np.linalg.norm(f_ln - f_ref, axis=-1)))
        t_bytes = sum(int(arr.nbytes) for arr in lean32.atomic_model.descriptor.compress_data)
        return err_st, err_ln, err_st / max(err_ln, 1.0e-30), t_bytes

    raw32 = convert_dpmodel_to_native_float32(dp_model)
    _, f_ref32, _ = eval_dpmodel_conservative(raw32, coords, atypes, None)

    s0 = 0.002
    s1 = 0.02
    r_min = 1.20
    stock32 = load_energy_dpmodel(raw32.serialize())
    stock32.atomic_model.descriptor.enable_compression(r_min, 5, s0, s1)
    _, f_st, _ = eval_dpmodel_conservative(stock32, coords, atypes, None)
    err_st = float(np.max(np.linalg.norm(f_st - f_ref32, axis=-1)))

    lean32 = synthesize_exact_compressed_dpmodel(
        raw32, min_nbor_dist=r_min, stride0=s0, stride1=s1, target_table_dtype=np.float32
    )
    _, f_ln, _ = eval_dpmodel_conservative(lean32, coords, atypes, None)
    err_ln = float(np.max(np.linalg.norm(f_ln - f_ref32, axis=-1)))
    t_bytes = sum(int(arr.nbytes) for arr in lean32.atomic_model.descriptor.compress_data)
    return err_st, err_ln, err_st / max(err_ln, 1.0e-30), t_bytes


def audit_single_corpus_entry(spec: CorpusEntrySpec, corpus_root: Path) -> dict[str, Any]:
    """Run all 4 audit dimensions on one community MLIP checkpoint."""
    p = Path(spec.rel_or_abs_path)
    if not p.is_absolute():
        p = corpus_root / p
    if not p.is_file():
        raise FileNotFoundError(f"Missing community checkpoint {spec.model_id}: {p}")

    sha256 = _sha256_file(p)
    file_bytes = p.stat().st_size
    suffix = p.suffix.lower()

    # Defaults populated per format/architecture (never silently assume pass!)
    is_multitask = False
    num_heads = 1
    already_compressed = False
    o3_isotropic: bool | None = None
    o3_isotropy_status = "unchecked"
    slot_uniform: bool | None = None
    strict_sel_invariant = False
    resnet_dt = False
    activation = "silu"
    precision = "float32"
    smoothness_class = "C2"
    rmsnorm_amp: float | None = None
    rmsnorm_boundary_diverges = False
    rmsnorm_amp_is_static_formula = False
    edge_norm_flag: bool | None = None
    sandwich_rms_stages = 0

    compressible_stock = False
    compressible_leandp = False
    unlock_category = "uncompressed_gnn"
    stock_low_rank_active: bool | None = None
    leandp_low_rank_active: bool | None = None
    pr6255_low_rank_active: bool | None = None
    table_memory_reduction_factor: float | None = None
    active_table_kb: float | None = None
    stock_fp32_force_err: float | None = None
    leandp_fp32_force_err: float | None = None
    fp32_precision_gain_factor: float | None = None

    if suffix == ".pb":
        dp_model, model_cfg, already_compressed = rehydrate_tf_pb_to_dpmodel(p)
        desc_cfg = model_cfg["descriptor"]
        fit_cfg = model_cfg.get("fitting_net", {})
        type_map = list(model_cfg.get("type_map", []))
        dtype_str = str(desc_cfg.get("type", "se_e2_a")).lower()
        if dtype_str == "se_a":
            dtype_str = "se_e2_a"
        rcut = float(desc_cfg["rcut"])
        rcut_smth = float(desc_cfg.get("rcut_smth", rcut - 1.0))
        sel_raw = desc_cfg["sel"]
        sel_total = sum(int(x) for x in sel_raw) if isinstance(sel_raw, list) else int(sel_raw)
        resnet_dt = bool(desc_cfg.get("resnet_dt", False))
        activation = str(desc_cfg.get("activation_function", "tanh")).lower()
        precision = str(desc_cfg.get("precision", "float64")).lower()
        _ = fit_cfg

        if dp_model is not None:
            wf = audit_dp_well_formedness(dp_model)
            o3_isotropic = wf.angular_zero_mean_and_isotropy
            o3_isotropy_status = "pass" if wf.angular_zero_mean_and_isotropy else "fail"
            slot_uniform = wf.within_species_slot_uniformity
            strict_sel_invariant = wf.strict_sel_invariance_mu0_zero
            smoothness_class = "C2" if wf.c6_eligible_activations else "C0"
            compressible_stock = not resnet_dt
            compressible_leandp = True
            unlock_category = (
                "resnet_dt_and_fp32_horner_unlocked" if resnet_dt else "fp32_horner_unlocked"
            )
            st_err, ln_err, gain, t_bytes = _probe_se_fp32_precision_gain(
                dp_model, rcut, already_compressed=already_compressed
            )
            stock_fp32_force_err = st_err
            leandp_fp32_force_err = ln_err
            fp32_precision_gain_factor = gain
            active_table_kb = t_bytes / 1024.0
            table_memory_reduction_factor = 2.0  # fp64 table -> exact fp32 Horner table
        else:
            o3_isotropy_status = "unchecked_precompressed"
            smoothness_class = "C2"
            compressible_stock = True
            compressible_leandp = True
            unlock_category = "precompressed_pb"

    elif suffix in (".pt", ".pth"):
        kind, root_obj, tensors = _load_any_torch_zip(p)
        if kind == "torchscript":
            model_cfg = json.loads(root_obj.model_def_script)
        else:
            model_cfg, is_multitask, num_heads = _extract_model_cfg_from_pt_extra(root_obj)

        desc_cfg = model_cfg["descriptor"]
        type_map = list(model_cfg.get("type_map", []))
        dtype_str = str(desc_cfg.get("type", "")).lower()
        if dtype_str == "se_a":
            dtype_str = "se_e2_a"
        elif dtype_str == "sezm":
            dtype_str = "dpa4"

        if dtype_str == "dpa4c":
            rcut = float(desc_cfg.get("rcut", 6.0))
            rcut_smth = 0.0  # holistic [0, rcut] C3CutoffEnvelope(p=5)
            sel_total = 0  # 100% graph-native dynamic edge list (no fixed sel truncation!)
            activation = "silu"
            precision = str(desc_cfg.get("precision", "float32")).lower()
            o3_isotropy_status = "not_applicable"
            smoothness_class = "C3"
            strict_sel_invariant = True
            compressible_stock = True
            compressible_leandp = True

            dpa4c_mdl, _ = load_dpa4c_dpmodel(p)
            d_obj = dpa4c_mdl.atomic_model.descriptor
            st_tbl = build_dpa4c_tables(d_obj, stride=0.002, low_rank_mode="upstream")
            ln_tbl = build_dpa4c_tables(
                d_obj, stride=0.025, low_rank_mode="leandp_sobolev", min_nbor_dist=0.75
            )
            pr_tbl = build_dpa4c_tables(
                d_obj, stride=0.025, low_rank_mode="pr6255_sobolev", min_nbor_dist=0.75
            )
            stock_low_rank_active = st_tbl.low_rank_adopted
            leandp_low_rank_active = ln_tbl.low_rank_adopted
            pr6255_low_rank_active = pr_tbl.low_rank_adopted
            active_table_kb = ln_tbl.active_table_bytes / 1024.0
            table_memory_reduction_factor = ln_tbl.memory_reduction_factor
            unlock_category = (
                "dpa4c_lowrank_megakernel_and_cache_unlocked"
                if int(d_obj.channels) in COMPILED_LOW_RANK_BASIS
                else "dpa4c_cache_stride_certified"
            )

        elif dtype_str == "dpa4":
            rcut = float(desc_cfg.get("rcut", 6.0))
            rcut_smth = 0.0
            sel_raw = desc_cfg.get("sel", 416)
            sel_total = sum(int(x) for x in sel_raw) if isinstance(sel_raw, list) else int(sel_raw)
            activation = str(desc_cfg.get("activation_function", "silu")).lower()
            precision = str(desc_cfg.get("precision", "float32")).lower()
            edge_norm_flag = bool(desc_cfg.get("edge_norm", False))
            sw_norm = list(desc_cfg.get("sandwich_norm", [False, True, True, False]))
            n_blocks = int(desc_cfg.get("n_blocks", 2))
            eps_rms = float(desc_cfg.get("eps", 1.0e-7))
            sandwich_rms_stages = n_blocks * sum(1 for flag in sw_norm if flag)
            o3_isotropy_status = "not_applicable"
            rmsnorm_amp_is_static_formula = True
            if edge_norm_flag:
                smoothness_class = "C0 (edge_norm envelope cancellation)"
                rmsnorm_amp = None
                rmsnorm_boundary_diverges = True
            elif sandwich_rms_stages > 0:
                smoothness_class = "C4 (dimer RMSNorm boundary layer)"
                # Single-layer dimer transition boundary slope scales as eps^(-1/2)
                rmsnorm_amp = float(eps_rms ** (-0.5 * min(sandwich_rms_stages, 2)))
            else:
                smoothness_class = "C4"
                rmsnorm_amp = 1.0
            strict_sel_invariant = True
            unlock_category = "dpa4_rmsnorm_trichotomy_audited"

        elif dtype_str == "dpa2":
            repinit = desc_cfg.get("repinit", {})
            rcut = float(repinit.get("rcut", desc_cfg.get("rcut", 6.0)))
            rcut_smth = float(repinit.get("rcut_smth", desc_cfg.get("rcut_smth", 5.0)))
            sel_raw = repinit.get("nsel", repinit.get("sel", desc_cfg.get("sel", 120)))
            sel_total = sum(int(x) for x in sel_raw) if isinstance(sel_raw, list) else int(sel_raw)
            resnet_dt = bool(repinit.get("resnet_dt", desc_cfg.get("resnet_dt", False)))
            activation = str(repinit.get("activation_function", "tanh")).lower()
            precision = str(desc_cfg.get("precision", "float64")).lower()
            smoothness_class = "C2" if activation in C6_ELIGIBLE_ACTIVATIONS else "C0"
            strict_sel_invariant = True
            tebd_mode = str(repinit.get("tebd_input_mode", "concat")).lower()
            compressible_stock = (not resnet_dt) and (tebd_mode == "strip")
            compressible_leandp = tebd_mode == "strip"
            unlock_category = (
                "dpa2_repinit_resnet_dt_ban_lifted"
                if (tebd_mode == "strip" and resnet_dt)
                else (
                    "dpa2_repinit_fp32_horner"
                    if tebd_mode == "strip"
                    else "dpa2_concat_tebd_repformer"
                )
            )
            table_memory_reduction_factor = 2.0 if tebd_mode == "strip" else None
            stat_pairs: list[tuple[np.ndarray, np.ndarray]] = []
            for k, v in tensors.items():
                if v.ndim >= 2 and v.shape[-1] == 4:
                    if k.endswith("davg"):
                        sk = f"{k[:-4]}dstd"
                        if sk in tensors and tensors[sk].shape == v.shape:
                            stat_pairs.append((v, tensors[sk]))
                    elif k.endswith("repinit.mean"):
                        sk = f"{k[:-4]}stddev"
                        if sk in tensors and tensors[sk].shape == v.shape:
                            stat_pairs.append((v, tensors[sk]))
            if stat_pairs:
                o3_isotropic = all(
                    bool(
                        np.all(np.isfinite(mv))
                        and np.all(np.isfinite(sv))
                        and np.all(sv[..., 1:4] > 0.0)
                        and np.max(np.abs(mv[..., 1:4])) <= 1e-6
                        and np.max(np.abs(sv[..., 1] - sv[..., 2])) <= 1e-6
                        and np.max(np.abs(sv[..., 1] - sv[..., 3])) <= 1e-6
                    )
                    for mv, sv in stat_pairs
                )
                o3_isotropy_status = "pass" if o3_isotropic else "fail"
            else:
                o3_isotropy_status = (
                    "unchecked_torchscript" if kind == "torchscript" else "unchecked"
                )

        elif dtype_str == "dpa3":
            o3_isotropy_status = "not_applicable"
            repflow = desc_cfg.get("repflow", {})
            rcut = float(repflow.get("e_rcut", desc_cfg.get("rcut", 6.0)))
            rcut_smth = float(repflow.get("e_rcut_smth", desc_cfg.get("rcut_smth", 5.0)))
            sel_raw = repflow.get("e_sel", desc_cfg.get("sel", 120))
            sel_total = sum(int(x) for x in sel_raw) if isinstance(sel_raw, list) else int(sel_raw)
            activation = str(desc_cfg.get("activation_function", "silu")).lower()
            precision = str(desc_cfg.get("precision", "float32")).lower()
            smoothness_class = "C2" if activation not in NON_C2_ACTIVATIONS else "C0"
            strict_sel_invariant = True
            unlock_category = "dpa3_line_graph_smoothness_audited"

        else:  # se_e2_a / dpa1 TorchScript or eager .pt
            rcut = float(desc_cfg.get("rcut", 6.0))
            rcut_smth = float(desc_cfg.get("rcut_smth", 5.0))
            sel_raw = desc_cfg.get("sel", [46, 92])
            sel_total = sum(int(x) for x in sel_raw) if isinstance(sel_raw, list) else int(sel_raw)
            resnet_dt = bool(desc_cfg.get("resnet_dt", False))
            activation = str(desc_cfg.get("activation_function", "tanh")).lower()
            precision = str(desc_cfg.get("precision", "float64")).lower()
            smoothness_class = "C2" if activation in C6_ELIGIBLE_ACTIVATIONS else "C0"
            strict_sel_invariant = bool(desc_cfg.get("set_davg_zero", False))
            compressible_stock = not resnet_dt
            compressible_leandp = True
            unlock_category = (
                "resnet_dt_and_fp32_horner_unlocked" if resnet_dt else "fp32_horner_unlocked"
            )
            table_memory_reduction_factor = 2.0

            # Audit davg/dstd O(3) isotropy directly from extracted tensors when present
            davg_t = next((v for k, v in tensors.items() if k.endswith("davg")), None)
            dstd_t = next((v for k, v in tensors.items() if k.endswith("dstd")), None)
            if davg_t is not None and dstd_t is not None and davg_t.shape[-1] == 4:
                o3_isotropic = bool(
                    np.all(np.isfinite(davg_t))
                    and np.all(np.isfinite(dstd_t))
                    and np.all(dstd_t[..., 1:4] > 0.0)
                    and np.max(np.abs(davg_t[..., 1:4])) <= 1e-6
                    and np.max(np.abs(dstd_t[..., 1] - dstd_t[..., 2])) <= 1e-6
                    and np.max(np.abs(dstd_t[..., 1] - dstd_t[..., 3])) <= 1e-6
                )
                o3_isotropy_status = "pass" if o3_isotropic else "fail"
            else:
                o3_isotropy_status = (
                    "unchecked_torchscript" if kind == "torchscript" else "unchecked"
                )
    elif suffix == ".dp":
        dp_model = load_energy_dpmodel(p)
        ser = dp_model.serialize()
        inner = ser.get("atomic_model", ser)
        desc_cfg = inner["descriptor"]
        type_map = list(inner.get("type_map", []))
        dtype_str = str(desc_cfg.get("type", "se_e2_a")).lower()
        rcut = float(desc_cfg["rcut"])
        rcut_smth = float(desc_cfg["rcut_smth"])
        sel_raw = desc_cfg["sel"]
        sel_total = sum(int(x) for x in sel_raw) if isinstance(sel_raw, list) else int(sel_raw)
        resnet_dt = bool(desc_cfg.get("resnet_dt", False))
        activation = str(desc_cfg.get("activation_function", "tanh")).lower()
        precision = str(desc_cfg.get("precision", "float64")).lower()

        wf = audit_dp_well_formedness(dp_model)
        o3_isotropic = wf.angular_zero_mean_and_isotropy
        o3_isotropy_status = "pass" if wf.angular_zero_mean_and_isotropy else "fail"
        slot_uniform = wf.within_species_slot_uniformity
        strict_sel_invariant = wf.strict_sel_invariance_mu0_zero
        smoothness_class = "C2" if wf.c6_eligible_activations else "C0"
        compressible_stock = not resnet_dt
        compressible_leandp = True
        unlock_category = (
            "resnet_dt_and_fp32_horner_unlocked" if resnet_dt else "fp32_horner_unlocked"
        )
        st_err, ln_err, gain, t_bytes = _probe_se_fp32_precision_gain(dp_model, rcut)
        stock_fp32_force_err = st_err
        leandp_fp32_force_err = ln_err
        fp32_precision_gain_factor = gain
        active_table_kb = t_bytes / 1024.0
        table_memory_reduction_factor = 2.0
    else:
        raise ValueError(f"Unsupported checkpoint extension: {p}")

    is_graph_native_unbounded = dtype_str == "dpa4c"
    rho_crit = None if is_graph_native_unbounded else _critical_overflow_density(rcut, sel_total)
    density_margin = None if rho_crit is None else (rho_crit / spec.reference_density_ang3)
    if "askusk521-cyber/LeanDP" in spec.source_url:
        source_group = "authors_frozen_toy"
    elif "github.com/deepmodeling/deepmd-kit" in spec.source_url:
        source_group = "deepmodeling_fixture"
    else:
        source_group = "community_external"

    return {
        "model_id": spec.model_id,
        "family": spec.family,
        "generation": spec.generation,
        "domain": spec.domain,
        "format": suffix,
        "source_group": source_group,
        "source_url": spec.source_url,
        "sha256": sha256,
        "file_bytes": file_bytes,
        "is_multitask": is_multitask,
        "num_heads": num_heads,
        "ntypes": len(type_map),
        "type_map_preview": type_map[:8],
        "descriptor_type": dtype_str,
        "rcut_angstrom": rcut,
        "rcut_smth_angstrom": rcut_smth,
        "sel_total": None if is_graph_native_unbounded else sel_total,
        "graph_native_unbounded_neighbors": is_graph_native_unbounded,
        "activation_function": activation,
        "precision": precision,
        "resnet_dt": resnet_dt,
        "already_compressed_in_checkpoint": already_compressed,
        # Dimension 2: Symmetry & sel invariance
        "o3_angular_zero_mean_and_isotropy": o3_isotropic,
        "o3_isotropy_status": o3_isotropy_status,
        "within_species_slot_uniformity": slot_uniform,
        "strict_sel_invariance": strict_sel_invariant,
        # Dimension 3: Smoothness, RMSNorm amplification & sel-overflow safety
        "global_smoothness_class": smoothness_class,
        "dpa4_edge_norm": edge_norm_flag,
        "dpa4_sandwich_rms_stages": sandwich_rms_stages,
        "rmsnorm_dimer_boundary_amplification": rmsnorm_amp,
        "rmsnorm_boundary_diverges": rmsnorm_boundary_diverges,
        "rmsnorm_amp_is_static_formula": rmsnorm_amp_is_static_formula,
        "critical_overflow_density_ang3": rho_crit,
        "reference_condensed_density_ang3": spec.reference_density_ang3,
        "sel_overflow_safety_margin": density_margin,
        "high_tp_sel_overflow_risk": (False if density_margin is None else (density_margin < 1.15)),
        "high_tp_sel_overflow_risk_lt_1_15": (
            False if density_margin is None else (density_margin < 1.15)
        ),
        "high_tp_sel_overflow_risk_lt_1_35": (
            False if density_margin is None else (density_margin < 1.35)
        ),
        # Dimension 4: Constructive Unlocking & Cache-Accuracy Pareto Gains
        "compressible_in_stock_deepmd": compressible_stock,
        "compressible_with_leandp": compressible_leandp,
        "unlock_category": unlock_category,
        "stock_dpa4c_low_rank_active": stock_low_rank_active,
        "leandp_dpa4c_low_rank_active": leandp_low_rank_active,
        "pr6255_dpa4c_low_rank_active": pr6255_low_rank_active,
        "active_table_kb": active_table_kb,
        "table_memory_reduction_factor": table_memory_reduction_factor,
        "stock_fp32_force_error_ev_a": stock_fp32_force_err,
        "leandp_fp32_force_error_ev_a": leandp_fp32_force_err,
        "fp32_precision_gain_factor": fp32_precision_gain_factor,
    }


def run_community_corpus_audit(
    corpus_root: Path,
    manifests_dir: Path,
    *,
    write_manifest: bool = True,
) -> dict[str, Any]:
    """Audit all available checkpoints in `COMMUNITY_CORPUS_CATALOG` and archive JSON ledger."""
    records: list[dict[str, Any]] = []
    for spec in COMMUNITY_CORPUS_CATALOG:
        p = Path(spec.rel_or_abs_path)
        if not p.is_absolute():
            p = corpus_root / p
        if p.is_file():
            records.append(audit_single_corpus_entry(spec, corpus_root))

    if len(records) < 20:
        raise RuntimeError(f"Expected >= 20 real community checkpoints, found {len(records)}")

    comp_leandp = [r for r in records if r["compressible_with_leandp"]]
    comp_stock = [r for r in records if r["compressible_in_stock_deepmd"]]
    resnet_dt_rescued = [
        r
        for r in records
        if r["compressible_with_leandp"] and not r["compressible_in_stock_deepmd"]
    ]
    dpa4c_lr_eligible = [
        r
        for r in records
        if r["stock_dpa4c_low_rank_active"] is not None and r["leandp_dpa4c_low_rank_active"]
    ]
    fp32_gains = [
        r["fp32_precision_gain_factor"]
        for r in records
        if r["fp32_precision_gain_factor"] is not None
    ]
    sel_risk_models_1_15 = [
        r["model_id"] for r in records if r["high_tp_sel_overflow_risk_lt_1_15"]
    ]
    sel_risk_models_1_35 = [
        r["model_id"] for r in records if r["high_tp_sel_overflow_risk_lt_1_35"]
    ]
    dpa4_boundary_models = [
        r["model_id"]
        for r in records
        if r["rmsnorm_boundary_diverges"]
        or (
            r["rmsnorm_dimer_boundary_amplification"] is not None
            and r["rmsnorm_dimer_boundary_amplification"] > 1.0
        )
    ]
    source_group_counts = dict(sorted(Counter(r["source_group"] for r in records).items()))

    generations = sorted({r["generation"] for r in records})
    manifest: dict[str, Any] = {
        "manifest_version": "2.1",
        "benchmark": (
            "LeanDP v2.1 Cross-Generational Open-Source Community MLIP Health & Unlock Census"
        ),
        "total_models_audited": len(records),
        "generations_covered": generations,
        "summary_statistics": {
            "source_group_counts": source_group_counts,
            "compressible_in_stock_deepmd_count": len(comp_stock),
            "compressible_with_leandp_count": len(comp_leandp),
            "resnet_dt_models_unlocked_count": len(resnet_dt_rescued),
            "dpa4c_stock_low_rank_activated_count": sum(
                1 for r in records if r["stock_dpa4c_low_rank_active"] is True
            ),
            "dpa4c_leandp_low_rank_activated_count": len(dpa4c_lr_eligible),
            "dpa4c_pr6255_low_rank_activated_count": sum(
                1 for r in records if r["pr6255_dpa4c_low_rank_active"] is True
            ),
            "median_fp32_horner_precision_gain_factor": (
                float(np.median(fp32_gains)) if fp32_gains else 0.0
            ),
            "max_fp32_horner_precision_gain_factor": (
                float(np.max(fp32_gains)) if fp32_gains else 0.0
            ),
            "o3_isotropy_pass_count": sum(
                1 for r in records if r["o3_angular_zero_mean_and_isotropy"] is True
            ),
            "o3_isotropy_fail_count": sum(
                1 for r in records if r["o3_angular_zero_mean_and_isotropy"] is False
            ),
            "o3_isotropy_unchecked_count": sum(
                1 for r in records if str(r["o3_isotropy_status"]).startswith("unchecked")
            ),
            "o3_isotropy_not_applicable_count": sum(
                1 for r in records if r["o3_isotropy_status"] == "not_applicable"
            ),
            "strict_sel_invariant_count": sum(1 for r in records if r["strict_sel_invariance"]),
            "high_tp_sel_overflow_risk_count": len(sel_risk_models_1_15),
            "high_tp_sel_overflow_risk_models": sel_risk_models_1_15,
            "high_tp_sel_overflow_risk_count_below_1_15": len(sel_risk_models_1_15),
            "high_tp_sel_overflow_risk_count_below_1_35": len(sel_risk_models_1_35),
            "high_tp_sel_overflow_risk_models_below_1_35": sel_risk_models_1_35,
            "dpa4_rmsnorm_boundary_layer_models_count": len(dpa4_boundary_models),
        },
        "models": records,
    }

    if write_manifest:
        manifests_dir.mkdir(parents=True, exist_ok=True)
        (manifests_dir / "community_corpus_audit.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return manifest
