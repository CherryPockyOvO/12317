from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests
import websocket


SERVER_URL = os.environ.get("SERVER_URL", "http://127.0.0.1:8000").rstrip("/")
WS_URL = os.environ.get("WS_URL")
if not WS_URL:
    parsed = urlparse(SERVER_URL)
    ws_scheme = "wss" if parsed.scheme == "https" else "ws"
    WS_URL = f"{ws_scheme}://{parsed.netloc}/ws"

SCRIPT_DIR = Path(__file__).resolve().parent
PYTHON_EXE = sys.executable
TEMP_PARENT_TEXT = os.environ.get("HYPER_PC_TEMP_DIR", "").strip()
TEMP_PARENT = Path(TEMP_PARENT_TEXT).resolve() if TEMP_PARENT_TEXT else None
if TEMP_PARENT is not None:
    TEMP_PARENT.mkdir(parents=True, exist_ok=True)

DECODER = Path(os.environ.get("HYPER_DECODER", SCRIPT_DIR / "decoders" / "decode_hms.py")).resolve()
LARGE_DECODER = Path(os.environ.get("HYPER_LARGE_DECODER", SCRIPT_DIR / "decoders" / "decode_hms_large_image.py")).resolve()
CHECKPOINT = Path(os.environ.get("HYPER_CHECKPOINT", SCRIPT_DIR / "best.pt")).resolve()
DECODE_WORKERS = max(1, int(os.environ.get("PC_DECODE_WORKERS", "1")))
DECODE_DEVICE = os.environ.get("HYPER_DECODE_DEVICE", "cuda")
DECODE_HALF = os.environ.get("HYPER_DECODE_HALF", "1").strip().lower() not in {"0", "false", "no", "off"}
DECODE_CHANNELS_LAST = os.environ.get("HYPER_CHANNELS_LAST", "1").strip().lower() not in {"0", "false", "no", "off"}
RESIZE_TO_SOURCE = os.environ.get("HYPER_RESIZE_TO_SOURCE", "1").strip().lower() not in {"0", "false", "no", "off"}
RESIZE_MODE = os.environ.get("HYPER_RESIZE_MODE", "bicubic")
OUTPUT_FORMAT = os.environ.get("HYPER_OUTPUT_FORMAT", "png").lstrip(".").lower() or "png"

task_queue: "queue.Queue[Tuple[str, str]]" = queue.Queue()
queued_task_ids = set()
queued_task_lock = threading.Lock()
cancelled_task_ids = set()
active_processes: Dict[str, subprocess.Popen] = {}
active_process_lock = threading.Lock()


class DecodeCancelled(RuntimeError):
    pass


def report_error(task_id: str, message: str) -> None:
    try:
        requests.post(
            f"{SERVER_URL}/status",
            json={"task_id": task_id, "status": "error", "message": message},
            timeout=5,
        )
    except Exception:
        pass


def post_status(
    task_id: str,
    status: str,
    metrics: Optional[Dict[str, object]] = None,
    message: Optional[str] = None,
) -> None:
    try:
        requests.post(
            f"{SERVER_URL}/status",
            json={
                "task_id": task_id,
                "status": status,
                "metrics": metrics or {},
                "message": message,
            },
            timeout=5,
        )
    except Exception:
        pass


def is_cancelled(task_id: str) -> bool:
    with queued_task_lock:
        return task_id in cancelled_task_ids


def terminate_process(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        process.terminate()
    except OSError:
        return
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=3)


def cancel_decode_task(task_id: str) -> None:
    with queued_task_lock:
        cancelled_task_ids.add(task_id)
    with active_process_lock:
        process = active_processes.get(task_id)
    if process is not None:
        terminate_process(process)
    post_status(task_id, "decode_stopped", message="Decode stopped by user")
    print(f"[Task {task_id}] Decode stop requested.")


def run_decode_process(task_id: str, cmd: List[str]) -> None:
    if is_cancelled(task_id):
        raise DecodeCancelled("decode stopped before process start")

    print(f"[decode-process] {' '.join(cmd)}")
    process = subprocess.Popen(cmd, cwd=str(SCRIPT_DIR))
    with active_process_lock:
        active_processes[task_id] = process
    try:
        while process.poll() is None:
            if is_cancelled(task_id):
                terminate_process(process)
                raise DecodeCancelled("decode stopped by user")
            time.sleep(0.2)
        if is_cancelled(task_id):
            raise DecodeCancelled("decode stopped by user")
        if process.returncode != 0:
            raise subprocess.CalledProcessError(process.returncode, cmd)
    finally:
        with active_process_lock:
            if active_processes.get(task_id) is process:
                active_processes.pop(task_id, None)


def enqueue_decode_task(task_id: Optional[str], download_url: Optional[str], source: str = "event") -> bool:
    if not task_id or not download_url:
        return False
    with queued_task_lock:
        cancelled_task_ids.discard(task_id)
        if task_id in queued_task_ids:
            return False
        queued_task_ids.add(task_id)
    task_queue.put((task_id, download_url))
    print(f"[Task {task_id}] Queued for PC hyper decode from {source}. Pending: {task_queue.qsize()}")
    return True


def download_payload(task_id: str, download_url: str, work_dir: Path) -> Path:
    filename = download_url.split("/")[-1] or f"{task_id}.hms"
    payload_path = work_dir / filename

    response = requests.get(SERVER_URL + download_url, stream=True, timeout=60)
    if response.status_code != 200:
        raise RuntimeError(f"failed to download payload, HTTP {response.status_code}")
    with payload_path.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if is_cancelled(task_id):
                raise DecodeCancelled("decode stopped during payload download")
            if chunk:
                handle.write(chunk)
    return payload_path


def find_manifest_root(root: Path) -> Optional[Path]:
    candidates = [root / "manifest.json"]
    candidates.extend(sorted(root.rglob("manifest.json")))
    for candidate in candidates:
        if candidate.exists():
            return candidate.parent
    return None


def extract_payload(payload_path: Path, task_id: str, work_dir: Path) -> Tuple[Path, List[Path], Optional[Path]]:
    if payload_path.name.endswith(".tar.gz"):
        extract_dir = work_dir / "package"
        extract_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Task {task_id}] Extracting payload...")
        with tarfile.open(payload_path, "r:gz") as archive:
            base = extract_dir.resolve()
            for member in archive.getmembers():
                target = (extract_dir / member.name).resolve()
                if base not in [target, *target.parents]:
                    raise RuntimeError(f"unsafe tar member path: {member.name}")
            archive.extractall(extract_dir)
        hms_files = sorted(extract_dir.rglob("*.hms"))
        manifest_root = find_manifest_root(extract_dir)
        target_dir = manifest_root or extract_dir
    elif payload_path.suffix.lower() == ".hms":
        hms_files = [payload_path]
        manifest_root = None
        target_dir = payload_path.parent
    else:
        raise RuntimeError(f"unsupported hyper payload extension: {payload_path.name}")

    if not hms_files:
        raise RuntimeError("payload did not contain any .hms file")
    return target_dir, hms_files, manifest_root


def decode_one(task_id: str, hms_path: Path, output_path: Path) -> None:
    cmd = [
        PYTHON_EXE,
        str(DECODER),
        str(hms_path),
        "--checkpoint",
        str(CHECKPOINT),
        "--output",
        str(output_path),
        "--device",
        DECODE_DEVICE,
        "--resize-mode",
        RESIZE_MODE,
        "--timing",
    ]
    if DECODE_HALF:
        cmd.append("--half")
    if not DECODE_CHANNELS_LAST:
        cmd.append("--no-channels-last")
    if RESIZE_TO_SOURCE:
        cmd.append("--resize-to-source")

    run_decode_process(task_id, cmd)


def decode_tiled_package(package_root: Path, output_dir: Path, task_id: str, work_dir: Path) -> None:
    if not LARGE_DECODER.exists():
        raise FileNotFoundError(f"missing large-image decoder script: {LARGE_DECODER}")
    config_path = work_dir / "decode_config.json"
    config_data = {
        "input": str(package_root),
        "checkpoint": str(CHECKPOINT),
        "output_dir": str(output_dir),
        "device": DECODE_DEVICE,
        "half": DECODE_HALF,
        "batch_size": int(os.environ.get("HYPER_TILE_DECODE_BATCH_SIZE", "8")),
        "channels_last": DECODE_CHANNELS_LAST,
        "image_format": OUTPUT_FORMAT,
        "resize_mode": RESIZE_MODE,
    }
    config_path.write_text(json.dumps(config_data, indent=2) + "\n", encoding="utf-8")
    cmd = [PYTHON_EXE, str(LARGE_DECODER), "--config", str(config_path)]
    run_decode_process(task_id, cmd)


def upload_results(task_id: str, output_paths: List[Path], decode_time: float, decoder_name: str) -> None:
    files_to_upload = []
    file_handles = []
    try:
        for image_path in output_paths:
            handle = image_path.open("rb")
            file_handles.append(handle)
            mime = "image/jpeg" if image_path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
            files_to_upload.append(("files", (image_path.name, handle, mime)))

        metrics = {
            "decode_time": round(decode_time, 3),
            "decoded_images": len(output_paths),
            "decoder": decoder_name,
        }
        response = requests.post(
            f"{SERVER_URL}/upload/result",
            data={"task_id": task_id, "metrics": json.dumps(metrics)},
            files=files_to_upload,
            timeout=120,
        )
        response.raise_for_status()
    finally:
        for handle in file_handles:
            handle.close()


def process_task(task_id: str, download_url: str) -> None:
    print(f"\n[Task {task_id}] Downloading hyper payload...")
    if not DECODER.exists():
        raise FileNotFoundError(f"missing decoder script: {DECODER}")
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"missing checkpoint: {CHECKPOINT}")

    temp_parent = str(TEMP_PARENT) if TEMP_PARENT is not None else None
    with tempfile.TemporaryDirectory(prefix=f"rk3588_decode_{task_id}_", dir=temp_parent) as temp_text:
        work_dir = Path(temp_text)
        payload_path = download_payload(task_id, download_url, work_dir)
        package_root, hms_files, manifest_root = extract_payload(payload_path, task_id, work_dir)

        output_dir = work_dir / "restored"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_paths: List[Path] = []

        decoder_name = "hyper_ms_hms_tiled" if manifest_root else "hyper_ms_hms"
        post_status(task_id, "decoding", {"decoder": decoder_name})
        started = time.perf_counter()
        if manifest_root:
            decode_tiled_package(package_root, output_dir, task_id, work_dir)
            output_paths = sorted(
                path
                for path in output_dir.iterdir()
                if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
            )
        else:
            for index, hms_path in enumerate(hms_files):
                suffix = OUTPUT_FORMAT
                stem = hms_path.stem if len(hms_files) > 1 else task_id
                output_path = output_dir / f"{index:04d}_{stem}.{suffix}"
                decode_one(task_id, hms_path, output_path)
                if not output_path.exists():
                    raise FileNotFoundError(f"decoder did not create output: {output_path}")
                output_paths.append(output_path)

        if is_cancelled(task_id):
            raise DecodeCancelled("decode stopped before result upload")
        if not output_paths:
            raise RuntimeError("PC decoder produced no result image")
        decode_time = time.perf_counter() - started

        print(f"[Task {task_id}] Hyper decode finished in {decode_time:.2f}s. Uploading {len(output_paths)} image(s)...")
        upload_results(task_id, output_paths, decode_time, decoder_name)
        print(f"[Task {task_id}] Upload successful.")


def on_message(ws, message: str) -> None:
    data = json.loads(message)
    event = data.get("event")

    if event == "snapshot":
        recovered = 0
        for task_info in (data.get("data", {}) or {}).get("tasks", []):
            if task_info.get("status") not in {"cnz_ready", "decoding"}:
                continue
            if enqueue_decode_task(task_info.get("task_id"), task_info.get("download_url"), source="snapshot"):
                recovered += 1
        if recovered:
            print(f"Recovered {recovered} cnz_ready task(s) from server snapshot.")
        return

    if event == "cnz_uploaded":
        task_info = data.get("data", {})
        enqueue_decode_task(task_info.get("task_id"), task_info.get("download_url"), source="event")
        return

    if event == "decode_control":
        task_info = data.get("data", {}) or {}
        if task_info.get("action") == "cancel" and task_info.get("task_id"):
            cancel_decode_task(str(task_info["task_id"]))


def decode_worker(worker_id: int) -> None:
    while True:
        task_id, download_url = task_queue.get()
        try:
            if is_cancelled(task_id):
                raise DecodeCancelled("decode stopped while queued")
            print(f"[Worker {worker_id}] Starting {task_id}")
            process_task(task_id, download_url)
        except DecodeCancelled as exc:
            print(f"[Worker {worker_id}] Stopped {task_id}: {exc}")
            post_status(task_id, "decode_stopped", message=str(exc))
        except Exception as exc:
            print(f"[Worker {worker_id}] Error for {task_id}: {exc}")
            report_error(task_id, f"PC hyper decode failed: {exc}")
        finally:
            with queued_task_lock:
                queued_task_ids.discard(task_id)
                cancelled_task_ids.discard(task_id)
            task_queue.task_done()


def on_error(ws, error) -> None:
    print("WS Error:", error)


def on_close(ws, close_status_code, close_msg) -> None:
    print("WS Closed, reconnecting in 3 seconds...")
    time.sleep(3)
    start_ws()


def on_open(ws) -> None:
    print(f"Connected to relay server at {SERVER_URL}. Waiting for HMS tasks...")


def start_ws() -> None:
    try:
        ws = websocket.WebSocketApp(
            WS_URL,
            on_open=on_open,
            on_message=on_message,
            on_error=on_error,
            on_close=on_close,
        )
        ws.run_forever()
    except KeyboardInterrupt:
        print("Exiting...")
        sys.exit(0)
    except Exception as exc:
        print("Failed to connect:", exc)
        time.sleep(3)
        start_ws()


if __name__ == "__main__":
    print("=========================================")
    print("  PC Hyper MS Decoding Relay Client")
    print("=========================================")
    print(f"Server: {SERVER_URL}")
    print(f"Decoder: {DECODER}")
    print(f"Large decoder: {LARGE_DECODER}")
    print(f"Checkpoint: {CHECKPOINT}")
    print(f"Device: {DECODE_DEVICE}, half={DECODE_HALF}, resize_to_source={RESIZE_TO_SOURCE}")
    print(f"Decode workers: {DECODE_WORKERS}")
    print(f"Temporary work root: {TEMP_PARENT or 'system temp'}")
    print("\nStarting...")
    for worker_id in range(DECODE_WORKERS):
        threading.Thread(target=decode_worker, args=(worker_id,), daemon=True).start()
    start_ws()
