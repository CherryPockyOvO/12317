from __future__ import annotations

import runpy
import sys
from pathlib import Path


def main() -> None:
    repo_hyper = Path(__file__).resolve().parents[1]
    if str(repo_hyper) not in sys.path:
        sys.path.insert(0, str(repo_hyper))
    script = repo_hyper / "decode_hyper_ms_npz.py"
    if not script.exists():
        raise SystemExit(f"missing decoder script: {script}")
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
