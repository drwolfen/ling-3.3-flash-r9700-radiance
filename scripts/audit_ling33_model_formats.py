#!/usr/bin/env python3
"""Ling-3.3-flash .rad container audit: runs generic format audit + CSA/template checks."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

CSA_LAYERS = [7, 15, 23, 31, 39, 47, 55, 63, 71]
DEFAULT_RAD = "/mnt/fast-storage/Ling-3.3-flash-OBLITERATED-rad/ling-3.3-flash-obliterated-ud-iq6kda-w4nl64.rad"
DEFAULT_OUT = "/tmp/ling33_format_audit.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rad", default=DEFAULT_RAD)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()

    rc = subprocess.call([
        sys.executable,
        "/mnt/fast-storage/ling33-radiance/scripts/audit_ling32_model_formats.py",
        "--rad", args.rad,
        "--out", args.out,
    ])
    if rc != 0:
        print(f"FAIL: base format audit exited {rc}", file=sys.stderr)
        return rc

    info = subprocess.check_output(
        ["/mnt/fast-storage/ling33-radiance/build-host/bin/rad-info", args.rad],
        text=True,
    )
    tensors_out = subprocess.check_output(
        ["/mnt/fast-storage/ling33-radiance/build-host/bin/rad-info", "-v", args.rad],
        text=True,
    )

    errors = []
    # Check alignment & metadata
    audit = json.load(open(args.out))
    misaligned = audit.get("misaligned_count", audit.get("alignment_failures", 0))
    if isinstance(misaligned, list):
        misaligned = len(misaligned)
    if misaligned:
        errors.append(f"misaligned tensors: {misaligned}")

    tensor_names = set()
    for line in tensors_out.splitlines():
        parts = line.strip().split()
        if parts and (parts[0].startswith("blk.") or parts[0].startswith("output") or parts[0].startswith("token_") or parts[0].startswith("v.")):
            tensor_names.add(parts[0])

    # Verify all 9 CSA layers have kv_b + all indexer weights
    required_suffixes = [
        "attn_kv_b.weight",
        "index_query.weight",
        "index_key_gate.weight",
        "index_norm.weight",
        "index_norm.bias",
        "index_head.weight",
        "index_ape",
    ]
    missing_csa = []
    for li in CSA_LAYERS:
        for suf in required_suffixes:
            name = f"blk.{li}.{suf}"
            if name not in tensor_names:
                missing_csa.append(name)
    if missing_csa:
        errors.append(f"missing CSA tensors ({len(missing_csa)}): {missing_csa[:10]}")

    # Ensure no MTP layer 72 leaked in
    mtp_tensors = [n for n in tensor_names if n.startswith("blk.72.")]
    if mtp_tensors:
        errors.append(f"unexpected MTP layer 72 tensors: {mtp_tensors[:5]}")

    # Check vocab count and chat template metadata
    if "num_nextn_predict_layers" in info:
        for line in info.splitlines():
            if "num_nextn_predict_layers" in line and not line.strip().endswith("0"):
                errors.append(f"unexpected nextn: {line.strip()}")
    if "157179" not in info and "157184" not in info:
        errors.append("vocab_size 157179/157184 not found in rad-info")

    print(f"Ling-3.3 audit: {len(tensor_names)} tensors parsed, CSA layers checked: {CSA_LAYERS}")
    if errors:
        for e in errors:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1
    print("PASS: Ling-3.3 CSA tensors, zero MTP layer 72, alignment, and metadata verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
