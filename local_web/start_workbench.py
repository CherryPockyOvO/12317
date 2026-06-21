from __future__ import annotations

import getpass
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable


DEFAULT_ENV = {
    "BOARD_SSH_HOST": "192.168.137.3",
    "BOARD_SSH_PORT": "22",
    "BOARD_SSH_USER": "elf",
    "BOARD_IP": "192.168.137.3",
    "BOARD_WORK_DIR": "/home/elf/Desktop/board_hyper",
    "BOARD_WORKER_SERVER_URL": "http://192.168.137.1:8000",
    "BOARD_WORKER_PID": "rk3588_worker.pid",
    "BOARD_CORE_MASKS": "0,1,2",
    "BOARD_WORKERS_PER_CORE": "4",
    "BOARD_IMAGE_WORKERS": "2",
    "BOARD_QUEUE_DEPTH": "128",
    "BOARD_TILE_OVERLAP": "4",
    "BOARD_CROP_WORKERS": "4",
    "BOARD_ENTROPY_WORKERS": "6",
    "BOARD_ZLIB_LEVEL": "6",
    "BOARD_ENTROPY_EFFORT": "balanced",
    "BOARD_Y_ENTROPY": "gaussian-rans",
    "BOARD_PACKAGE_GZIP_LEVEL": "3",
    "BOARD_UPLOAD_WORKERS": "1",
    "WORKBENCH_FILES_DIR": str(ROOT / "files"),
    "SERVER_URL": "http://127.0.0.1:8000",
    "PC_DECODE_WORKERS": "1",
}

MANAGED_TUNING_KEYS = {
    "BOARD_CORE_MASKS",
    "BOARD_WORKERS_PER_CORE",
    "BOARD_IMAGE_WORKERS",
    "BOARD_QUEUE_DEPTH",
    "BOARD_TILE_OVERLAP",
    "BOARD_CROP_WORKERS",
    "BOARD_ENTROPY_WORKERS",
    "BOARD_ZLIB_LEVEL",
    "BOARD_ENTROPY_EFFORT",
    "BOARD_Y_ENTROPY",
    "BOARD_PACKAGE_GZIP_LEVEL",
    "BOARD_UPLOAD_WORKERS",
}


def apply_defaults(env: dict[str, str]) -> None:
    for key, value in DEFAULT_ENV.items():
        if key in MANAGED_TUNING_KEYS:
            env[key] = value
        else:
            env.setdefault(key, value)


def ensure_passwords(env: dict[str, str]) -> None:
    if not env.get("BOARD_SSH_PASSWORD"):
        password = getpass.getpass("Board SSH password: ")
        if not password:
            raise SystemExit("BOARD_SSH_PASSWORD is required.")
        env["BOARD_SSH_PASSWORD"] = password

    if not env.get("NPU_SUDO_PASSWORD"):
        password = getpass.getpass("NPU sudo password (Enter = SSH password): ")
        env["NPU_SUDO_PASSWORD"] = password or env["BOARD_SSH_PASSWORD"]


def start_processes(env: dict[str, str]) -> list[subprocess.Popen[bytes]]:
    web_cmd = [PYTHON, str(ROOT / "server" / "main.py")]
    decoder_cmd = [PYTHON, str(ROOT / "pc_decoder" / "pc_client_hyper.py")]

    print("[start] local web relay: http://127.0.0.1:8000")
    web_proc = subprocess.Popen(web_cmd, cwd=str(ROOT), env=env)
    time.sleep(1.0)

    print("[start] PC hyper decode listener")
    decoder_proc = subprocess.Popen(decoder_cmd, cwd=str(ROOT / "pc_decoder"), env=env)
    return [web_proc, decoder_proc]


def stop_processes(processes: list[subprocess.Popen[bytes]]) -> None:
    for process in processes:
        if process.poll() is None:
            process.terminate()
    deadline = time.time() + 5.0
    for process in processes:
        while process.poll() is None and time.time() < deadline:
            time.sleep(0.1)
        if process.poll() is None:
            process.kill()


def main() -> int:
    env = dict(os.environ)
    apply_defaults(env)
    ensure_passwords(env)

    print("[config] board:", env["BOARD_SSH_USER"] + "@" + env["BOARD_SSH_HOST"])
    print("[config] board work dir:", env["BOARD_WORK_DIR"])
    print("[config] server url:", env["SERVER_URL"])
    print(
        "[config] board pipeline:",
        f"core_masks={env['BOARD_CORE_MASKS']}",
        f"workers_per_core={env['BOARD_WORKERS_PER_CORE']}",
        f"image_workers={env['BOARD_IMAGE_WORKERS']}",
        f"queue_depth={env['BOARD_QUEUE_DEPTH']}",
        f"tile_overlap={env['BOARD_TILE_OVERLAP']}",
        f"crop_workers={env['BOARD_CROP_WORKERS']}",
        f"entropy_workers={env['BOARD_ENTROPY_WORKERS']}",
        f"entropy_effort={env['BOARD_ENTROPY_EFFORT']}",
        f"y_entropy={env['BOARD_Y_ENTROPY']}",
        f"zlib_level={env['BOARD_ZLIB_LEVEL']}",
        f"package_gzip_level={env['BOARD_PACKAGE_GZIP_LEVEL']}",
        f"upload_workers={env['BOARD_UPLOAD_WORKERS']}",
    )
    print("[config] saved files:", env["WORKBENCH_FILES_DIR"])
    print("[hint] Open http://127.0.0.1:8000 and click Restart Worker.")

    processes = start_processes(env)
    try:
        while True:
            for process in processes:
                code = process.poll()
                if code is not None:
                    raise RuntimeError(f"child process exited with code {code}")
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[stop] stopping local workbench")
        return 0
    except RuntimeError as exc:
        print(f"\n[error] {exc}")
        return 1
    finally:
        stop_processes(processes)


if __name__ == "__main__":
    raise SystemExit(main())
 
