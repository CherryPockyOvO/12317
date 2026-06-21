#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import requests


DEFAULT_SERVER_URL = os.environ.get("SERVER_URL", "http://192.168.137.1:8000").rstrip("/")
DEFAULT_BOARD_IP = os.environ.get("BOARD_IP", "192.168.137.3")
DEFAULT_NPU_SUDO_PASSWORD = os.environ.get("NPU_SUDO_PASSWORD", "elf")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def safe_filename(name: str, fallback: str = "image") -> str:
    base = Path((name or "").replace("\\", "/")).name or fallback
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return (cleaned or fallback)[:160]


def unique_paths(paths: Iterable[Path]) -> List[Path]:
    seen = set()
    result: List[Path] = []
    for path in paths:
        resolved = path.resolve()
        key = str(resolved)
        if key not in seen:
            seen.add(key)
            result.append(resolved)
    return result


def search_roots(explicit_root: Optional[Path] = None) -> List[Path]:
    anchors: List[Path] = []
    if explicit_root is not None:
        anchors.append(explicit_root)
    anchors.extend([Path(__file__).resolve().parent, Path.cwd()])

    candidates: List[Path] = []
    for anchor in anchors:
        resolved = anchor.resolve()
        candidates.append(resolved)
        candidates.extend(resolved.parents)
    return unique_paths(candidates)


def first_existing(candidates: Iterable[Path], label: str) -> Path:
    tried: List[Path] = []
    for candidate in candidates:
        tried.append(candidate)
        if candidate.exists():
            return candidate.resolve()
    rendered = "\n  ".join(str(item) for item in tried)
    raise FileNotFoundError(f"{label} not found. Tried:\n  {rendered}")


def binary_candidates(explicit_root: Optional[Path] = None) -> List[Path]:
    candidates: List[Path] = []
    for root in search_roots(explicit_root):
        candidates.extend(
            [
                root / "rknn_hyper_ms_compress",
                root / "build" / "rknn_hyper_ms_compress",
                root / "board" / "rknn_hyper_ms_compress",
                root / "board" / "build" / "rknn_hyper_ms_compress",
                root / "hyper" / "board" / "build" / "rknn_hyper_ms_compress",
            ]
        )
    return unique_paths(candidates)


def rknn_candidates(explicit_root: Optional[Path] = None) -> List[Path]:
    candidates: List[Path] = []
    for root in search_roots(explicit_root):
        candidates.extend(
            [
                root / "encode.rknn",
                root / "analysis_hyper_ms_nano_qat8_full_512x512_fp16.rknn",
                root / "board" / "encode.rknn",
                root / "hyper" / "encode.rknn",
            ]
        )
    return unique_paths(candidates)


def params_candidates(explicit_root: Optional[Path] = None) -> List[Path]:
    candidates: List[Path] = []
    for root in search_roots(explicit_root):
        candidates.extend(
            [
                root / "encode.json",
                root / "hyper_ms_nano_qat8_full_entropy_params.json",
                root / "board" / "encode.json",
                root / "hyper" / "encode.json",
            ]
        )
    return unique_paths(candidates)


def default_board_ip() -> str:
    if DEFAULT_BOARD_IP:
        return DEFAULT_BOARD_IP
    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return "192.168.137.3"


def post_json(server_url: str, path: str, payload: Dict[str, Any], timeout: float = 5.0) -> None:
    try:
        requests.post(f"{server_url}{path}", json=payload, timeout=timeout)
    except Exception as exc:
        print(f"[warn] POST {path} failed: {exc}")


def post_status(
    server_url: str,
    task_id: str,
    status: str,
    metrics: Optional[Dict[str, Any]] = None,
    message: Optional[str] = None,
) -> None:
    payload: Dict[str, Any] = {
        "task_id": task_id,
        "status": status,
        "metrics": metrics or {},
    }
    if message:
        payload["message"] = message
    post_json(server_url, "/status", payload)


def read_text(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return None


def read_text_with_sudo(path: Path, sudo_password: Optional[str]) -> Optional[str]:
    sudo = shutil.which("sudo")
    if not sudo or not sudo_password:
        return None
    try:
        result = subprocess.run(
            [sudo, "-S", "-p", "", "cat", str(path)],
            input=f"{sudo_password}\n",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=1.0,
            check=False,
        )
    except Exception:
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


class CpuSampler:
    def __init__(self) -> None:
        self.previous: Optional[Tuple[int, int]] = None

    def sample(self) -> Optional[float]:
        text = read_text(Path("/proc/stat"))
        if not text:
            return None
        first = text.splitlines()[0].split()
        if not first or first[0] != "cpu":
            return None
        values = [int(float(item)) for item in first[1:]]
        idle = values[3] + (values[4] if len(values) > 4 else 0)
        total = sum(values)
        if self.previous is None:
            self.previous = (idle, total)
            return None
        prev_idle, prev_total = self.previous
        self.previous = (idle, total)
        idle_delta = idle - prev_idle
        total_delta = total - prev_total
        if total_delta <= 0:
            return None
        return round(max(0.0, min(100.0, 100.0 * (1.0 - idle_delta / total_delta))), 1)


def read_memory_percent() -> Optional[float]:
    text = read_text(Path("/proc/meminfo"))
    if not text:
        return None
    values: Dict[str, float] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            values[parts[0].rstrip(":")] = float(parts[1])
    total = values.get("MemTotal")
    available = values.get("MemAvailable")
    if not total or available is None:
        return None
    return round(max(0.0, min(100.0, 100.0 * (1.0 - available / total))), 1)


def read_cpu_temp_c() -> Optional[float]:
    temps: List[float] = []
    for path in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
        text = read_text(path)
        if not text:
            continue
        try:
            value = float(text)
        except ValueError:
            continue
        if value > 1000:
            value /= 1000.0
        if 0.0 < value < 150.0:
            temps.append(value)
    if not temps:
        return None
    return round(max(temps), 1)


def parse_percent_from_text(text: str) -> Optional[float]:
    values = [float(item) for item in re.findall(r"(\d+(?:\.\d+)?)\s*%", text)]
    if not values:
        values = [float(item) for item in re.findall(r"(\d+(?:\.\d+)?)\s*@", text)]
    if not values:
        numbers = [float(item) for item in re.findall(r"\d+(?:\.\d+)?", text)]
        values = [item for item in numbers if 0.0 <= item <= 100.0]
    if not values:
        return None
    return round(sum(values) / len(values), 1)


def parse_npu_core_loads(text: str) -> List[Dict[str, Any]]:
    core_loads: List[Dict[str, Any]] = []
    for match in re.finditer(r"Core\s*(\d+)\s*:\s*(\d+(?:\.\d+)?)\s*%", text, flags=re.IGNORECASE):
        core_loads.append({"core": int(match.group(1)), "percent": round(float(match.group(2)), 1)})
    core_loads.sort(key=lambda item: int(item["core"]))
    return core_loads


def read_npu_load(sudo_password: Optional[str] = None) -> Tuple[Optional[float], Optional[str], List[Dict[str, Any]], Optional[str]]:
    for path in [Path("/sys/kernel/debug/rknpu/load")]:
        text = read_text(path) or read_text_with_sudo(path, sudo_password)
        if not text:
            continue
        core_loads = parse_npu_core_loads(text)
        if core_loads:
            values = [float(item["percent"]) for item in core_loads]
            return round(sum(values) / len(values), 1), text, core_loads, str(path)
        value = parse_percent_from_text(text)
        if value is not None:
            return value, text, [], str(path)

    candidates = [
        Path("/sys/class/devfreq/fdab0000.npu/load"),
        Path("/sys/class/devfreq/fdab0000.npu/device/load"),
    ]
    candidates.extend(Path("/sys/class/devfreq").glob("*npu*/load"))
    for path in candidates:
        text = read_text(path)
        if not text:
            continue
        value = parse_percent_from_text(text)
        if value is not None:
            return value, text, [], str(path)
    return None, None, [], None


def read_npu_freq_mhz() -> Optional[float]:
    candidates = [Path("/sys/class/devfreq/fdab0000.npu/cur_freq")]
    candidates.extend(Path("/sys/class/devfreq").glob("*npu*/cur_freq"))
    for path in candidates:
        text = read_text(path)
        if not text:
            continue
        try:
            value = float(text)
        except ValueError:
            continue
        if value > 1_000_000:
            value /= 1_000_000.0
        elif value > 1_000:
            value /= 1_000.0
        return round(value, 1)
    return None


def metrics_payload(args: argparse.Namespace) -> Dict[str, Any]:
    npu_percent, npu_raw, npu_core_loads, npu_source = read_npu_load(args.npu_sudo_password)
    payload: Dict[str, Any] = {
        "board_id": args.board_id,
        "board_ip": args.board_ip,
        "cpu_percent": args.cpu_sampler.sample(),
        "memory_percent": read_memory_percent(),
        "cpu_temp_c": read_cpu_temp_c(),
        "npu_load_percent": npu_percent,
        "npu_load_raw": npu_raw,
        "npu_load_source": npu_source,
        "npu_core_loads": npu_core_loads,
        "npu_freq_mhz": read_npu_freq_mhz(),
        "timestamp": time.time(),
    }
    return payload


def metrics_loop(args: argparse.Namespace, stop_event: threading.Event) -> None:
    while not stop_event.is_set():
        try:
            requests.post(f"{args.server_url}/metrics/board", json=metrics_payload(args), timeout=2)
        except Exception:
            pass
        stop_event.wait(args.metrics_interval)


def download_source(server_url: str, task: Dict[str, Any], input_dir: Path) -> Path:
    input_dir.mkdir(parents=True, exist_ok=True)
    filename = safe_filename(str(task.get("source_filename") or task.get("original_name") or "image.png"))
    if Path(filename).suffix.lower() not in IMAGE_SUFFIXES:
        filename = f"{Path(filename).stem or 'image'}.png"
    target = input_dir / filename

    with requests.get(f"{server_url}{task['download_url']}", stream=True, timeout=30) as response:
        response.raise_for_status()
        with target.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    return target


def make_tar_gz(source_dir: Path, payload_path: Path, compresslevel: int) -> None:
    compresslevel = max(1, min(9, int(compresslevel)))
    with tarfile.open(payload_path, "w:gz", compresslevel=compresslevel) as archive:
        archive.add(source_dir, arcname=source_dir.name)


def tiled_common_command(
    args: argparse.Namespace,
    binary: Path,
    rknn: Path,
    params: Path,
) -> List[str]:
    cmd = [
        str(binary),
        "--rknn",
        str(rknn),
        "--params",
        str(params),
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--tile-overlap",
        str(args.tile_overlap),
        "--core-masks",
        str(args.core_masks),
        "--workers-per-core",
        str(args.workers_per_core),
        "--queue-depth",
        str(args.queue_depth),
        "--crop-workers",
        str(args.crop_workers),
        "--entropy-workers",
        str(args.entropy_workers),
        "--codec",
        str(args.codec),
        "--zlib-level",
        str(args.zlib_level),
        "--entropy-effort",
        str(args.entropy_effort),
        "--y-entropy",
        str(args.y_entropy),
    ]
    return cmd


class TiledCompressorDaemon:
    READY_MARKER = "@@HYPER_SERVER_READY@@"
    DONE_MARKER = "@@HYPER_JOB_DONE@@"

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.binary = args.binary.resolve() if args.binary else first_existing(
            binary_candidates(args.project_root), "rknn_hyper_ms_compress"
        )
        self.rknn = args.rknn.resolve() if args.rknn else first_existing(
            rknn_candidates(args.project_root), "hyper encoder RKNN"
        )
        self.params = args.params.resolve() if args.params else first_existing(
            params_candidates(args.project_root), "hyper entropy params JSON"
        )
        self.process: Optional[subprocess.Popen[str]] = None
        self.ready_event = threading.Event()
        self.reader_thread: Optional[threading.Thread] = None
        self.start_lock = threading.Lock()
        self.pending_lock = threading.Lock()
        self.pending: Dict[str, "queue.Queue[int]"] = {}
        self.write_lock = threading.Lock()

    def start(self) -> None:
        with self.start_lock:
            if self.process is not None and self.process.poll() is None:
                return

            self.ready_event.clear()
            with self.pending_lock:
                self.pending.clear()
            cmd = tiled_common_command(self.args, self.binary, self.rknn, self.params)
            cmd.append("--tiled-server")
            print(f"[compress-server] {' '.join(cmd)}")
            self.process = subprocess.Popen(
                cmd,
                cwd=str(self.binary.parent),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            self.reader_thread = threading.Thread(
                target=self._read_output,
                daemon=True,
                name="hms-compressor-output",
            )
            self.reader_thread.start()

            deadline = time.monotonic() + 120.0
            while not self.ready_event.wait(0.1):
                if self.process.poll() is not None:
                    raise RuntimeError(f"persistent compressor exited during startup with code {self.process.returncode}")
                if time.monotonic() >= deadline:
                    self.close()
                    raise TimeoutError("persistent compressor did not initialize within 120 seconds")

    def _read_output(self) -> None:
        process = self.process
        if process is None or process.stdout is None:
            return
        for line in process.stdout:
            text = line.rstrip("\r\n")
            print(text)
            if text.startswith(self.READY_MARKER):
                self.ready_event.set()
                continue
            if not text.startswith(self.DONE_MARKER):
                continue
            fields = text.split("\t")
            if len(fields) != 3:
                continue
            try:
                return_code = int(fields[2])
            except ValueError:
                return_code = 1
            with self.pending_lock:
                response_queue = self.pending.pop(fields[1], None)
            if response_queue is not None:
                response_queue.put(return_code)

    def run(self, task_id: str, source_path: Path, package_dir: Path) -> float:
        for value, label in ((task_id, "task id"), (str(source_path), "source path"), (str(package_dir), "output path")):
            if "\t" in value or "\n" in value or "\r" in value:
                raise ValueError(f"{label} contains an unsupported tab or newline")

        self.start()
        process = self.process
        if process is None or process.stdin is None:
            raise RuntimeError("persistent compressor stdin is unavailable")

        response_queue: "queue.Queue[int]" = queue.Queue(maxsize=1)
        with self.pending_lock:
            if task_id in self.pending:
                raise RuntimeError(f"persistent compressor already has task {task_id}")
            self.pending[task_id] = response_queue

        started = time.perf_counter()
        try:
            with self.write_lock:
                process.stdin.write(f"{task_id}\t{source_path}\t{package_dir}\n")
                process.stdin.flush()

            while True:
                try:
                    return_code = response_queue.get(timeout=0.2)
                except queue.Empty:
                    if process.poll() is not None:
                        raise RuntimeError(f"persistent compressor exited with code {process.returncode}")
                    continue
                if return_code != 0:
                    raise RuntimeError(f"persistent compressor failed for {task_id} with code {return_code}")
                return time.perf_counter() - started
        finally:
            with self.pending_lock:
                self.pending.pop(task_id, None)

    def close(self) -> None:
        process = self.process
        self.process = None
        if process is None:
            return
        try:
            if process.stdin is not None:
                process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        if self.reader_thread is not None:
            self.reader_thread.join(timeout=1.0)
        self.reader_thread = None


def run_hyper_compress(
    args: argparse.Namespace,
    source_path: Path,
    output_path: Path,
    core_mask: Optional[str] = None,
) -> float:
    binary = args.binary.resolve() if args.binary else first_existing(binary_candidates(args.project_root), "rknn_hyper_ms_compress")
    rknn = args.rknn.resolve() if args.rknn else first_existing(rknn_candidates(args.project_root), "hyper encoder RKNN")
    params = args.params.resolve() if args.params else first_existing(params_candidates(args.project_root), "hyper entropy params JSON")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(binary),
        "--rknn",
        str(rknn),
        "--params",
        str(params),
        "--input",
        str(source_path),
        "--output",
        str(output_path),
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--core-mask",
        str(core_mask or args.core_mask),
        "--codec",
        str(args.codec),
        "--zlib-level",
        str(args.zlib_level),
        "--entropy-effort",
        str(args.entropy_effort),
        "--y-entropy",
        str(args.y_entropy),
    ]

    print(f"[compress] {' '.join(cmd)}")
    started = time.perf_counter()
    process = subprocess.Popen(cmd, cwd=str(binary.parent))
    process.wait()
    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, cmd)
    if not output_path.exists():
        raise FileNotFoundError(f"compressor did not create output: {output_path}")
    return time.perf_counter() - started


def run_tiled_hyper_compress(
    args: argparse.Namespace,
    task_id: str,
    source_path: Path,
    package_dir: Path,
    source_name: str,
) -> Tuple[float, Dict[str, Any]]:
    if package_dir.exists():
        shutil.rmtree(package_dir)
    package_dir.mkdir(parents=True, exist_ok=True)

    binary = args.binary.resolve() if args.binary else first_existing(binary_candidates(args.project_root), "rknn_hyper_ms_compress")
    rknn = args.rknn.resolve() if args.rknn else first_existing(rknn_candidates(args.project_root), "hyper encoder RKNN")
    params = args.params.resolve() if args.params else first_existing(params_candidates(args.project_root), "hyper entropy params JSON")

    daemon = getattr(args, "tiled_daemon", None)
    if daemon is not None:
        print(f"[compress-tiled-server] {task_id} {source_path} -> {package_dir}")
        encode_time = daemon.run(task_id, source_path, package_dir)
    else:
        cmd = tiled_common_command(args, binary, rknn, params)
        cmd.extend(
            [
        "--input",
        str(source_path),
        "--output",
        str(package_dir),
        "--tile-large-images",
            ]
        )
        print(f"[compress-tiled-cpp] {' '.join(cmd)}")
        started = time.perf_counter()
        process = subprocess.Popen(cmd, cwd=str(binary.parent))
        process.wait()
        if process.returncode != 0:
            raise subprocess.CalledProcessError(process.returncode, cmd)
        encode_time = time.perf_counter() - started

    manifest_path = package_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"C++ tiled compressor did not create manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return encode_time, manifest


def upload_payload(server_url: str, task_id: str, payload_path: Path, metrics: Dict[str, Any]) -> None:
    with payload_path.open("rb") as handle:
        files = {"file": (payload_path.name, handle, "application/octet-stream")}
        data = {"task_id": task_id, "metrics": json.dumps(metrics)}
        response = requests.post(f"{server_url}/upload/cnz", data=data, files=files, timeout=120)
        response.raise_for_status()


def upload_worker_loop(args: argparse.Namespace, upload_queue: "queue.Queue[Optional[Dict[str, Any]]]") -> None:
    while True:
        job = upload_queue.get()
        if job is None:
            upload_queue.task_done()
            break

        task_id = str(job["task_id"])
        payload_path = Path(str(job["payload_path"]))
        task_root = Path(str(job["task_root"]))
        package_dir_value = job.get("package_dir")
        package_dir = Path(str(package_dir_value)) if package_dir_value else None
        metrics = dict(job["metrics"])
        try:
            if package_dir is not None:
                package_started = time.perf_counter()
                make_tar_gz(package_dir, payload_path, args.package_gzip_level)
                metrics["package_time"] = round(time.perf_counter() - package_started, 3)
                metrics["package_gzip_level"] = int(args.package_gzip_level)
                print(f"[package] {task_id} created {payload_path.name}")

            metrics["payload_size_kb"] = round(payload_path.stat().st_size / 1024.0, 2)
            post_status(args.server_url, task_id, "transmitting_cnz", metrics)
            upload_payload(args.server_url, task_id, payload_path, metrics)
            print(f"[upload] {task_id} uploaded {payload_path.name} ({metrics.get('payload_size_kb')} KB)")
        except Exception as exc:
            post_status(args.server_url, task_id, "error", message=f"HMS package/upload failed: {exc}")
            print(f"[error] package/upload {task_id}: {exc}", file=sys.stderr)
        finally:
            if not args.keep_work:
                shutil.rmtree(task_root, ignore_errors=True)
            upload_queue.task_done()


def prepare_claimed_task(args: argparse.Namespace, task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    task_id = str(task["task_id"])
    task_root = args.work_dir.resolve() / task_id
    input_dir = task_root / "input"
    task_root.mkdir(parents=True, exist_ok=True)

    try:
        started = time.perf_counter()
        source_path = download_source(args.server_url, task, input_dir)
        download_time = time.perf_counter() - started
        source_size_kb = round(source_path.stat().st_size / 1024.0, 2)
        print(
            f"[prefetch] {task_id} downloaded {source_path.name} "
            f"({source_size_kb} KB) in {download_time:.3f}s"
        )
        return {
            "task": task,
            "task_root": task_root,
            "source_path": source_path,
            "source_size_kb": source_size_kb,
            "download_time": download_time,
        }
    except Exception as exc:
        post_status(args.server_url, task_id, "error", message=f"Source prefetch failed: {exc}")
        print(f"[error] prefetch {task_id}: {exc}", file=sys.stderr)
        if not args.keep_work:
            shutil.rmtree(task_root, ignore_errors=True)
        return None


def prefetch_worker_loop(
    args: argparse.Namespace,
    prepared_queue: "queue.Queue[Dict[str, Any]]",
    stop_event: threading.Event,
) -> None:
    while not stop_event.is_set():
        if prepared_queue.full():
            stop_event.wait(0.05)
            continue

        try:
            task = claim_next_task(args)
        except Exception as exc:
            print(f"[warn] prefetch claim failed: {exc}")
            stop_event.wait(args.poll_interval)
            continue

        if not task:
            stop_event.wait(args.poll_interval)
            continue

        prepared = prepare_claimed_task(args, task)
        if prepared is None:
            continue

        while not stop_event.is_set():
            try:
                prepared_queue.put(prepared, timeout=0.2)
                break
            except queue.Full:
                continue
        else:
            if not args.keep_work:
                shutil.rmtree(Path(prepared["task_root"]), ignore_errors=True)


def process_prepared_task(
    args: argparse.Namespace,
    prepared: Dict[str, Any],
    upload_queue: "queue.Queue[Optional[Dict[str, Any]]]",
) -> None:
    task = dict(prepared["task"])
    task_id = str(task["task_id"])
    task_root = Path(prepared["task_root"])
    source_path = Path(prepared["source_path"])
    source_size_kb = float(prepared["source_size_kb"])
    download_time = float(prepared["download_time"])

    print(f"\n[task] {task_id} {task.get('relative_path') or task.get('original_name')}")
    try:
        post_status(
            args.server_url,
            task_id,
            "compressing",
            {
                "board_ip": args.board_ip,
                "image_index": task.get("image_index"),
                "image_count": task.get("image_count"),
                "codec": "hms",
                "core_masks": args.core_masks,
                "workers_per_core": args.workers_per_core,
                "queue_depth": args.queue_depth,
                "tile_overlap": args.tile_overlap,
                "entropy_workers": args.entropy_workers,
                "entropy_effort": args.entropy_effort,
                "zlib_level": args.zlib_level,
                "download_time": round(download_time, 3),
            },
        )

        if args.tile_large_images:
            package_dir = task_root / "out_hms_tiled"
            payload_path = task_root / f"{task_id}.tar.gz"
            encode_time, manifest = run_tiled_hyper_compress(
                args,
                task_id,
                source_path,
                package_dir,
                str(task.get("relative_path") or task.get("original_name") or source_path.name),
            )
            payload_metrics = {
                "package_format": "hms_tiled",
                "tile_count": int(manifest.get("frame_count", 0)),
                "source_h": int((manifest.get("images") or [{}])[0].get("source_h", 0)),
                "source_w": int((manifest.get("images") or [{}])[0].get("source_w", 0)),
            }
        else:
            package_dir = None
            payload_path = task_root / f"{task_id}.hms"
            encode_time = run_hyper_compress(args, source_path, payload_path, core_mask=args.core_mask)
            payload_metrics = {"package_format": "hms_single", "tile_count": 1}

        upload_queue.put(
            {
                "task_id": task_id,
                "payload_path": str(payload_path),
                "task_root": str(task_root),
                "package_dir": str(package_dir) if package_dir is not None else None,
                "metrics": {
                    "board_ip": args.board_ip,
                    "encode_time": round(encode_time, 3),
                    "download_time": round(download_time, 3),
                    "source_size_kb": source_size_kb,
                    "height": int(args.height),
                    "width": int(args.width),
                    "codec": "hms",
                    "core_masks": args.core_masks,
                    "workers_per_core": int(args.workers_per_core),
                    "queue_depth": int(args.queue_depth),
                    "tile_overlap": int(args.tile_overlap),
                    "entropy_workers": int(args.entropy_workers),
                    "entropy_effort": args.entropy_effort,
                    "zlib_level": int(args.zlib_level),
                    **payload_metrics,
                },
            }
        )
        next_stage = "package/upload" if package_dir is not None else "upload"
        print(f"[task] queued {next_stage} for {payload_path.name}")
    except Exception as exc:
        post_status(args.server_url, task_id, "error", message=str(exc))
        print(f"[error] task {task_id}: {exc}", file=sys.stderr)
        if not args.keep_work:
            shutil.rmtree(task_root, ignore_errors=True)


def compression_worker_loop(
    args: argparse.Namespace,
    prepared_queue: "queue.Queue[Optional[Dict[str, Any]]]",
    upload_queue: "queue.Queue[Optional[Dict[str, Any]]]",
) -> None:
    while True:
        prepared = prepared_queue.get()
        if prepared is None:
            prepared_queue.task_done()
            break
        try:
            process_prepared_task(args, prepared, upload_queue)
        finally:
            prepared_queue.task_done()


def claim_next_task(args: argparse.Namespace) -> Optional[Dict[str, Any]]:
    payload = {"board_id": args.board_id, "board_ip": args.board_ip}
    response = requests.post(f"{args.server_url}/board/claim", json=payload, timeout=10)
    response.raise_for_status()
    data = response.json()
    task = data.get("task")
    return task if isinstance(task, dict) else None


def run_worker(args: argparse.Namespace) -> None:
    args.server_url = args.server_url.rstrip("/")
    args.board_ip = args.board_ip or default_board_ip()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.cpu_sampler = CpuSampler()

    stop_event = threading.Event()
    monitor = threading.Thread(
        target=metrics_loop,
        args=(args, stop_event),
        daemon=True,
        name="npu-metrics",
    )
    monitor.start()

    args.tiled_daemon = TiledCompressorDaemon(args) if args.tile_large_images else None
    if args.tiled_daemon is not None:
        args.tiled_daemon.start()

    upload_queue: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue(maxsize=max(1, args.max_pending_uploads))
    upload_threads = [
        threading.Thread(target=upload_worker_loop, args=(args, upload_queue), daemon=True, name=f"hms-upload-{index}")
        for index in range(max(1, args.upload_workers))
    ]
    for thread in upload_threads:
        thread.start()

    prepared_queue: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue(maxsize=max(1, args.image_workers))
    compression_threads = [
        threading.Thread(
            target=compression_worker_loop,
            args=(args, prepared_queue, upload_queue),
            daemon=True,
            name=f"hms-image-{index}",
        )
        for index in range(max(1, args.image_workers))
    ]
    for thread in compression_threads:
        thread.start()

    prefetch_thread = threading.Thread(
        target=prefetch_worker_loop,
        args=(args, prepared_queue, stop_event),
        daemon=True,
        name="input-prefetch",
    )
    prefetch_thread.start()

    print("=========================================")
    print("  RK3588 Hyper MS Web Queue Worker")
    print(f"  Server: {args.server_url}")
    print(f"  Board:  {args.board_id} ({args.board_ip})")
    print(f"  Core masks: {args.core_masks}")
    print(f"  Workers/core: {args.workers_per_core}")
    print(
        f"  Tile mode: {args.tile_large_images} overlap={args.tile_overlap} "
        f"queue_depth={args.queue_depth} crop_workers={args.crop_workers} "
        f"entropy_workers={args.entropy_workers}"
    )
    print(
        f"  Entropy: effort={args.entropy_effort} zlib_level={args.zlib_level} "
        f"package_gzip_level={args.package_gzip_level}"
    )
    print(f"  Inter-image pipeline: {args.image_workers} images")
    print(f"  Work:   {args.work_dir.resolve()}")
    print("=========================================")

    try:
        while not stop_event.is_set():
            stop_event.wait(0.5)
    except KeyboardInterrupt:
        print("\nExiting worker...")
    finally:
        stop_event.set()
        prefetch_thread.join(timeout=1.0)
        for _ in compression_threads:
            prepared_queue.put(None)
        prepared_queue.join()
        for thread in compression_threads:
            thread.join(timeout=1.0)
        if args.tiled_daemon is not None:
            args.tiled_daemon.close()
        for _ in upload_threads:
            upload_queue.put(None)
        upload_queue.join()
        monitor.join(timeout=max(1.0, args.metrics_interval + 0.5))
        for thread in upload_threads:
            thread.join(timeout=1.0)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RK3588 hyperprior client for the web compression dashboard.")
    subparsers = parser.add_subparsers(dest="command")

    worker = subparsers.add_parser("worker", help="Poll web-uploaded image tasks and compress them to HMS.")
    worker.add_argument("--server-url", default=DEFAULT_SERVER_URL)
    worker.add_argument("--board-id", default=os.environ.get("BOARD_ID", "rk3588-hyper"))
    worker.add_argument("--board-ip", default=DEFAULT_BOARD_IP)
    worker.add_argument("--project-root", type=Path, default=None)
    worker.add_argument("--work-dir", type=Path, default=Path("rk3588_hyper_work"))
    worker.add_argument("--poll-interval", type=float, default=1.0)
    worker.add_argument("--metrics-interval", type=float, default=0.2)
    worker.add_argument("--npu-sudo-password", default=DEFAULT_NPU_SUDO_PASSWORD)
    worker.add_argument("--upload-workers", type=int, default=1)
    worker.add_argument("--max-pending-uploads", type=int, default=2)
    worker.add_argument("--image-workers", type=int, default=int(os.environ.get("HYPER_IMAGE_WORKERS", "2")))
    worker.add_argument("--height", type=int, default=512)
    worker.add_argument("--width", type=int, default=512)
    worker.add_argument("--core-mask", default=os.environ.get("RKNN_CORE_MASK", "auto"))
    worker.add_argument("--core-masks", default=os.environ.get("RKNN_CORE_MASKS", os.environ.get("RKNN_CORE_MASK", "0,1,2")))
    worker.add_argument("--workers-per-core", type=int, default=int(os.environ.get("WORKERS_PER_CORE", "4")))
    worker.add_argument("--queue-depth", type=int, default=int(os.environ.get("TILE_QUEUE_DEPTH", "128")))
    worker.add_argument("--tile-overlap", type=int, default=int(os.environ.get("TILE_OVERLAP", "4")))
    worker.add_argument("--tile-large-images", dest="tile_large_images", action="store_true", default=True)
    worker.add_argument("--no-tile-large-images", dest="tile_large_images", action="store_false")
    worker.add_argument("--codec", choices=("none", "zlib"), default="zlib")
    worker.add_argument("--crop-workers", type=int, default=int(os.environ.get("HYPER_CROP_WORKERS", "4")))
    worker.add_argument("--entropy-workers", type=int, default=int(os.environ.get("HYPER_ENTROPY_WORKERS", "6")))
    worker.add_argument("--zlib-level", type=int, default=int(os.environ.get("HYPER_ZLIB_LEVEL", "6")))
    worker.add_argument("--package-gzip-level", type=int, default=int(os.environ.get("HYPER_PACKAGE_GZIP_LEVEL", "3")))
    worker.add_argument(
        "--entropy-effort",
        choices=("fast", "balanced", "max"),
        default=os.environ.get("HYPER_ENTROPY_EFFORT", "balanced"),
    )
    worker.add_argument(
        "--y-entropy",
        choices=("gaussian-rans", "zlib"),
        default=os.environ.get("HYPER_Y_ENTROPY", "gaussian-rans"),
    )
    worker.add_argument("--binary", type=Path, default=None)
    worker.add_argument("--rknn", type=Path, default=None)
    worker.add_argument("--params", type=Path, default=None)
    worker.add_argument("--keep-work", action="store_true")

    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        raise SystemExit(2)
    if getattr(args, "workers_per_core", 1) <= 0:
        raise SystemExit("--workers-per-core must be > 0")
    if getattr(args, "image_workers", 1) <= 0:
        raise SystemExit("--image-workers must be > 0")
    if getattr(args, "queue_depth", 1) <= 0:
        raise SystemExit("--queue-depth must be > 0")
    if getattr(args, "crop_workers", 1) <= 0:
        raise SystemExit("--crop-workers must be > 0")
    if getattr(args, "entropy_workers", 1) <= 0:
        raise SystemExit("--entropy-workers must be > 0")
    if getattr(args, "zlib_level", 1) <= 0:
        raise SystemExit("--zlib-level must be > 0")
    if getattr(args, "package_gzip_level", 1) <= 0:
        raise SystemExit("--package-gzip-level must be > 0")
    if getattr(args, "tile_overlap", 0) < 0:
        raise SystemExit("--tile-overlap must be >= 0")
    if getattr(args, "tile_overlap", 0) >= min(getattr(args, "height", 512), getattr(args, "width", 512)):
        raise SystemExit("--tile-overlap must be smaller than tile height and width")
    return args


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(line_buffering=True)
    args = parse_args()
    if args.command == "worker":
        run_worker(args)


if __name__ == "__main__":
    main()
