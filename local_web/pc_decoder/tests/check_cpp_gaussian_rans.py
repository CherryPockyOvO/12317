from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


PC_DECODER = Path(__file__).resolve().parents[1]
if str(PC_DECODER) not in sys.path:
    sys.path.insert(0, str(PC_DECODER))

from compressai_nano.gaussian_rans import decode_gaussian_rans


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: check_cpp_gaussian_rans.py PAYLOAD")
    payload = Path(sys.argv[1]).read_bytes()
    decoded = decode_gaussian_rans(payload, expected_shape=(1, 12, 16, 16)).numpy()
    expected = (np.arange(12 * 16 * 16, dtype=np.int32) % 25 - 12).reshape(1, 12, 16, 16)
    if not np.array_equal(decoded, expected):
        raise AssertionError("C++ encoder and Python decoder disagree")
    print(f"ok cpp_to_python payload={len(payload)}")


if __name__ == "__main__":
    main()
