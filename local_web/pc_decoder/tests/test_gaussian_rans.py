from __future__ import annotations

import sys
import json
import struct
import tempfile
import zlib
from pathlib import Path

import numpy as np
import torch


PC_DECODER = Path(__file__).resolve().parents[1]
if str(PC_DECODER) not in sys.path:
    sys.path.insert(0, str(PC_DECODER))

from compressai_nano.gaussian_rans import decode_gaussian_rans, encode_gaussian_rans
from decode_hyper_ms_npz import HMS_HEADER_FORMAT, load_hms


def main() -> None:
    rng = np.random.default_rng(7)
    scales = rng.uniform(0.15, 4.0, size=(1, 12, 16, 16)).astype(np.float32)
    symbols = np.rint(rng.normal(0.0, scales)).astype(np.int32)
    payload, stats = encode_gaussian_rans(
        torch.from_numpy(symbols),
        torch.from_numpy(scales),
        quant_step=1.0,
        block_size=8,
    )
    restored = decode_gaussian_rans(payload, expected_shape=symbols.shape)
    if not torch.equal(restored, torch.from_numpy(symbols)):
        raise AssertionError("Gaussian rANS round trip mismatch")

    z_symbols = np.zeros((1, 4, 4, 4), dtype=np.int8)
    z_raw = z_symbols.tobytes()
    z_payload = zlib.compress(z_raw, 1)
    metadata = {
        "y_shape": list(symbols.shape),
        "z_shape": list(z_symbols.shape),
        "y_entropy": "gaussian-rans",
    }
    metadata_bytes = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
    hms_header = struct.pack(
        HMS_HEADER_FORMAT,
        b"HMS1",
        1,
        len(metadata_bytes),
        2,
        6,
        3,
        symbols.size,
        len(z_raw),
        len(payload),
        len(z_payload),
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        hms_path = Path(temp_dir) / "roundtrip.hms"
        hms_path.write_bytes(hms_header + metadata_bytes + payload + z_payload)
        hms_y, hms_z, hms_metadata = load_hms(hms_path)
    if not torch.equal(hms_y, torch.from_numpy(symbols)):
        raise AssertionError("HMS Gaussian y stream round trip mismatch")
    if not torch.equal(hms_z, torch.from_numpy(z_symbols.astype(np.int32))):
        raise AssertionError("HMS z stream round trip mismatch")
    if hms_metadata.get("y_entropy") != "gaussian-rans":
        raise AssertionError("HMS Gaussian metadata was not preserved")

    legacy_y = symbols.astype(np.int8)
    legacy_y_raw = legacy_y.tobytes()
    legacy_y_payload = zlib.compress(legacy_y_raw, 1)
    legacy_header = struct.pack(
        HMS_HEADER_FORMAT,
        b"HMS1",
        1,
        len(metadata_bytes),
        2,
        3,
        3,
        len(legacy_y_raw),
        len(z_raw),
        len(legacy_y_payload),
        len(z_payload),
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        legacy_path = Path(temp_dir) / "legacy.hms"
        legacy_path.write_bytes(
            legacy_header + metadata_bytes + legacy_y_payload + z_payload
        )
        decoded_legacy_y, decoded_legacy_z, _ = load_hms(legacy_path)
    if not torch.equal(decoded_legacy_y, torch.from_numpy(symbols)):
        raise AssertionError("legacy HMS y stream compatibility failed")
    if not torch.equal(decoded_legacy_z, torch.from_numpy(z_symbols.astype(np.int32))):
        raise AssertionError("legacy HMS z stream compatibility failed")
    print(
        "ok",
        f"payload={len(payload)}",
        f"tables={stats.table_count}",
        f"contexts={stats.context_count}",
        f"range=[{stats.min_symbol},{stats.max_symbol}]",
    )


if __name__ == "__main__":
    main()
