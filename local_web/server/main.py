from __future__ import annotations

import asyncio
import hashlib
import json
import mimetypes
import os
import re
import shlex
import shutil
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

try:
    import paramiko
except ImportError:  # pragma: no cover - optional runtime dependency
    paramiko = None

try:
    import numpy as np
    from PIL import Image
except ImportError:  # pragma: no cover - optional quality metrics dependency
    np = None
    Image = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FILES_DIR = Path(env_path).resolve() if (env_path := os.environ.get("WORKBENCH_FILES_DIR", "").strip()) else PROJECT_ROOT / "files"
SOURCE_DIR = FILES_DIR / "source"
CNZ_DIR = FILES_DIR / "pending"
RESULTS_DIR = FILES_DIR / "restored"
BATCH_META_DIR = FILES_DIR / ".batches"
STATIC_DIR = Path(__file__).resolve().parent / "static"
LEGACY_HISTORY_ROOTS = (
    PROJECT_ROOT / "cloud_server" / "storage" / "results",
    PROJECT_ROOT / "server" / "storage" / "results",
    PROJECT_ROOT / "storage" / "results",
    PROJECT_ROOT / "compressai" / "pc_hyper_work_dir",
    PROJECT_ROOT / "pc_decoder" / "pc_hyper_work_dir",
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
IMAGE_MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".bmp": "image/bmp",
    ".webp": "image/webp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}
TASK_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")
BOARD_ACTIVE_STATUSES = {"assigned", "compressing", "transmitting_cnz"}
DECODE_ACTIVE_STATUSES = {"cnz_ready", "decoding", "cancel_requested"}
STOPPABLE_STATUSES = {"queued", "retry", *BOARD_ACTIVE_STATUSES, *DECODE_ACTIVE_STATUSES}

for directory in (SOURCE_DIR, CNZ_DIR, RESULTS_DIR, BATCH_META_DIR):
    directory.mkdir(parents=True, exist_ok=True)


app = FastAPI(title="RK3588 Compression Relay Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ConnectionManager:
    def __init__(self) -> None:
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: Dict[str, Any]) -> None:
        stale: List[WebSocket] = []
        for connection in list(self.active_connections):
            try:
                await connection.send_json(message)
            except Exception:
                stale.append(connection)
        for connection in stale:
            self.disconnect(connection)


manager = ConnectionManager()


class StatusUpdate(BaseModel):
    task_id: str
    status: str
    metrics: Dict[str, Any] = Field(default_factory=dict)
    message: Optional[str] = None


class BoardClaimRequest(BaseModel):
    board_id: str = "rk3588"
    board_ip: Optional[str] = None


tasks_db: Dict[str, Dict[str, Any]] = {}
pending_image_tasks: Deque[str] = deque()
queue_lock = asyncio.Lock()
latest_board_metrics: Dict[str, Any] = {}
deleted_task_ids: set[str] = set()
history_file_index: Dict[str, Path] = {}
history_batch_index: Dict[str, Dict[str, Any]] = {}
quality_metric_cache: Dict[str, Dict[str, Any]] = {}


def env_value(name: str, fallback: str) -> str:
    value = os.environ.get(name)
    return value if value else fallback


def now_ts() -> float:
    return time.time()


def parse_metrics(metrics: str) -> Dict[str, Any]:
    try:
        data = json.loads(metrics or "{}")
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def safe_filename(name: str, fallback: str = "image") -> str:
    normalized = (name or "").replace("\\", "/")
    base = Path(normalized).name or fallback
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return (cleaned or fallback)[:160]


def safe_display_name(name: str, fallback: str = "folder") -> str:
    normalized = str(name or "").replace("\\", "/").strip().strip("/")
    base = normalized.split("/")[0].strip() if normalized else ""
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", "", base).strip()
    return (cleaned or fallback)[:160]


def safe_storage_component(name: str, fallback: str = "folder") -> str:
    display = safe_display_name(name, fallback=fallback)
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f]+', "_", display).rstrip(" .")
    return (cleaned or fallback)[:120]


def safe_id_component(name: str, fallback: str = "upload") -> str:
    text = str(name or "").strip()
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("._-")
    if cleaned:
        return cleaned[:80]
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]
    return f"{fallback}_{digest}"


def unique_batch_storage_name(folder_name: str) -> str:
    base = safe_storage_component(folder_name, fallback="Uploaded Folder")
    candidate = base
    suffix = 2
    while any((root / candidate).exists() for root in (SOURCE_DIR, CNZ_DIR, RESULTS_DIR)):
        candidate = f"{base} ({suffix})"
        suffix += 1
    return candidate


def unique_batch_id(storage_name: str) -> str:
    base = f"batch_{safe_id_component(storage_name, fallback='folder')}"
    candidate = base
    suffix = 2
    existing_ids = {
        str(task.get("batch_id"))
        for task in tasks_db.values()
        if task.get("batch_id")
    }
    existing_ids.update(path.stem for path in BATCH_META_DIR.glob("*.json"))
    while candidate in existing_ids:
        candidate = f"{base}_{suffix}"
        suffix += 1
    return candidate


def task_storage_filename(task: Dict[str, Any], suffix: str) -> str:
    image_index = int(task.get("image_index") or 0)
    original_name = str(task.get("original_name") or "image")
    stem = safe_storage_component(Path(original_name).stem, fallback="image")
    return f"{image_index:04d}_{stem}{suffix}"


def history_id_for_path(path: Path) -> str:
    resolved = path.resolve()
    history_id = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:24]
    history_file_index[history_id] = resolved
    return history_id


def write_batch_metadata(
    batch_id: str,
    batch_name: str,
    storage_name: str,
    tasks: List[Dict[str, Any]],
) -> None:
    payload = {
        "batch_id": batch_id,
        "batch_name": batch_name,
        "storage_name": storage_name,
        "created_at": now_ts(),
        "tasks": [
            {
                "task_id": task["task_id"],
                "image_index": task.get("image_index"),
                "relative_path": task.get("relative_path"),
                "original_name": task.get("original_name"),
                "source_filename": task.get("source_filename"),
            }
            for task in tasks
        ],
    }
    target = BATCH_META_DIR / f"{batch_id}.json"
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def require_safe_id(value: str, label: str) -> str:
    if not TASK_ID_PATTERN.fullmatch(value):
        raise HTTPException(status_code=400, detail=f"Invalid {label}")
    return value


def is_image_name(name: str) -> bool:
    return Path(name).suffix.lower() in IMAGE_SUFFIXES


def image_media_type(path: Path) -> str:
    guessed = mimetypes.guess_type(path.name)[0]
    return IMAGE_MEDIA_TYPES.get(path.suffix.lower()) or guessed or "application/octet-stream"


def inline_image_response(path: Path, filename: Optional[str] = None) -> FileResponse:
    return FileResponse(
        path,
        media_type=image_media_type(path),
        filename=filename or path.name,
        content_disposition_type="inline",
    )


def merge_task(task_id: str, **updates: Any) -> Dict[str, Any]:
    existing = dict(tasks_db.get(task_id, {}))
    existing.setdefault("task_id", task_id)

    incoming_metrics = updates.pop("metrics", None)
    if incoming_metrics is not None:
        merged_metrics = dict(existing.get("metrics") or {})
        merged_metrics.update(incoming_metrics)
        existing["metrics"] = merged_metrics
    else:
        existing.setdefault("metrics", {})

    for key, value in updates.items():
        if value is not None:
            existing[key] = value
    existing["updated_at"] = now_ts()
    tasks_db[task_id] = existing
    return existing


def public_task(task: Dict[str, Any]) -> Dict[str, Any]:
    hidden = {"source_path", "cnz_path", "result_paths"}
    public = {key: value for key, value in task.items() if key not in hidden}
    task_id = str(task.get("task_id", ""))
    source_path = Path(str(task.get("source_path", "")))
    cnz_path = Path(str(task.get("cnz_path", "")))
    public["has_source"] = bool(task.get("source_path")) and source_path.is_file()
    public["has_payload"] = bool(task.get("cnz_path")) and cnz_path.is_file()
    public["has_result"] = bool(task.get("result_urls"))
    if task_id and public["has_source"]:
        public["source_url"] = f"/download/source/{task_id}"
    return public


def cleanup_empty_dirs(start: Path, stop: Path) -> None:
    try:
        current = start.resolve()
        boundary = stop.resolve()
    except OSError:
        return
    while current != boundary and boundary in current.parents:
        try:
            current.rmdir()
        except OSError:
            return
        current = current.parent


def cleanup_file(path: Path, base_dir: Path) -> bool:
    try:
        resolved = path.resolve()
        base = base_dir.resolve()
    except OSError:
        return False
    if base != resolved and base not in resolved.parents:
        return False
    try:
        resolved.unlink()
    except FileNotFoundError:
        return False
    cleanup_empty_dirs(resolved.parent, base)
    return True


def cleanup_source_file(task_id: str, path_text: str) -> None:
    if not path_text:
        return
    if cleanup_file(Path(path_text), SOURCE_DIR):
        task = tasks_db.get(task_id)
        if task and str(task.get("source_path", "")) == path_text:
            merge_task(task_id, source_path="", source_deleted_at=now_ts())


def cleanup_cnz_file(task_id: str, path_text: str) -> None:
    if not path_text:
        return
    if cleanup_file(Path(path_text), CNZ_DIR):
        task = tasks_db.get(task_id)
        if task and str(task.get("cnz_path", "")) == path_text:
            merge_task(task_id, cnz_path="", cnz_deleted_at=now_ts())


def cleanup_task_intermediates(task_id: str) -> None:
    task = tasks_db.get(task_id) or {}
    cleanup_cnz_file(task_id, str(task.get("cnz_path", "")))


def find_task_by_result_filename(filename: str) -> Optional[str]:
    for task_id in tasks_db:
        if filename.startswith(f"{task_id}_"):
            return task_id
    return None


def remove_pending_task_ids(task_ids: set[str]) -> None:
    if not task_ids:
        return
    kept = [task_id for task_id in pending_image_tasks if task_id not in task_ids]
    pending_image_tasks.clear()
    pending_image_tasks.extend(kept)


def task_id_from_result(path: Path) -> Optional[str]:
    try:
        resolved = path.resolve()
        results_root = RESULTS_DIR.resolve()
    except OSError:
        resolved = path
        results_root = RESULTS_DIR
    if results_root in resolved.parents and resolved.parent != results_root:
        index_match = re.match(r"^(\d{4})_", path.name)
        if index_match:
            image_index = int(index_match.group(1))
            for task_id, task in tasks_db.items():
                if (
                    str(task.get("batch_storage_name") or "") == path.parent.name
                    and int(task.get("image_index") or 0) == image_index
                ):
                    return task_id
    match = re.match(r"^(batch_[A-Za-z0-9]+_\d{4})_", path.name)
    if match:
        return match.group(1)
    if path.parent.name.endswith("_output"):
        candidate = path.parent.name[:-7]
        if TASK_ID_PATTERN.fullmatch(candidate):
            return candidate
    return None


def allowed_history_roots() -> List[Path]:
    return [RESULTS_DIR, *LEGACY_HISTORY_ROOTS]


def history_root_for_path(path: Path) -> Optional[Path]:
    try:
        resolved = path.resolve()
    except OSError:
        return None
    for root in allowed_history_roots():
        try:
            root_resolved = root.resolve()
        except OSError:
            continue
        if resolved == root_resolved or root_resolved in resolved.parents:
            return root_resolved
    return None


def iter_history_files() -> List[Path]:
    candidates: List[Path] = []
    if RESULTS_DIR.exists():
        candidates.extend(path for path in RESULTS_DIR.rglob("*") if path.is_file() and is_image_name(path.name))

    for root in LEGACY_HISTORY_ROOTS:
        if not root.exists():
            continue
        if root.name == "pc_hyper_work_dir":
            for output_dir in root.glob("*_output"):
                if output_dir.is_dir():
                    candidates.extend(
                        path for path in output_dir.iterdir() if path.is_file() and is_image_name(path.name)
                    )
        else:
            candidates.extend(path for path in root.rglob("*") if path.is_file() and is_image_name(path.name))

    unique: Dict[str, Path] = {}
    for path in candidates:
        try:
            unique[str(path.resolve())] = path
        except OSError:
            continue
    return list(unique.values())


def file_metric_signature(path: Path) -> str:
    stat = path.stat()
    return f"{path.resolve()}:{stat.st_mtime_ns}:{stat.st_size}"


def align_restored_for_quality(source: Any, restored: Any) -> tuple[Any, Any, bool]:
    resized_restored = False
    if restored.size != source.size:
        restored = restored.resize(source.size, Image.Resampling.BICUBIC)
        resized_restored = True
    return source, restored, resized_restored


def compute_global_ssim(source_gray: Any, restored_gray: Any) -> float:
    source_mean = float(source_gray.mean())
    restored_mean = float(restored_gray.mean())
    source_var = float(((source_gray - source_mean) ** 2).mean())
    restored_var = float(((restored_gray - restored_mean) ** 2).mean())
    covariance = float(((source_gray - source_mean) * (restored_gray - restored_mean)).mean())
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    numerator = (2.0 * source_mean * restored_mean + c1) * (2.0 * covariance + c2)
    denominator = (source_mean**2 + restored_mean**2 + c1) * (source_var + restored_var + c2)
    if denominator == 0.0:
        return 1.0 if numerator == 0.0 else 0.0
    return max(-1.0, min(1.0, numerator / denominator))


def compute_quality_metrics(
    source_path: Path,
    restored_path: Path,
) -> Dict[str, Any]:
    if Image is None or np is None:
        return {
            "available": False,
            "reason": "Pillow/numpy is not installed",
        }
    if not source_path.is_file():
        return {"available": False, "reason": "Source image unavailable"}
    if not restored_path.is_file():
        return {"available": False, "reason": "Restored image unavailable"}

    try:
        cache_key = f"full|{file_metric_signature(source_path)}|{file_metric_signature(restored_path)}"
    except OSError:
        return {"available": False, "reason": "Image file unavailable"}
    cached = quality_metric_cache.get(cache_key)
    if cached is not None:
        return cached

    try:
        with Image.open(source_path) as source_image, Image.open(restored_path) as restored_image:
            original_source_size = [int(source_image.width), int(source_image.height)]
            original_restored_size = [int(restored_image.width), int(restored_image.height)]
            source_rgb = source_image.convert("RGB")
            restored_rgb = restored_image.convert("RGB")
            source_rgb, restored_rgb, resized_restored = align_restored_for_quality(source_rgb, restored_rgb)
            source = np.asarray(source_rgb, dtype=np.float32)
            restored = np.asarray(restored_rgb, dtype=np.float32)
    except Exception as exc:
        return {"available": False, "reason": f"Metric calculation failed: {exc}"}

    diff = restored - source
    abs_diff = np.abs(diff)
    mse = float(np.mean(diff * diff))
    mae = float(np.mean(abs_diff))
    normalized_loss = mse / (255.0 * 255.0)
    color_delta = float(np.mean(np.sqrt(np.sum(diff * diff, axis=2))))
    max_color_delta = (3.0 * 255.0 * 255.0) ** 0.5
    color_delta_percent = color_delta * 100.0 / max_color_delta
    psnr = 99.0 if mse <= 1.0e-12 else 20.0 * np.log10(255.0 / (mse**0.5))
    source_gray = 0.299 * source[:, :, 0] + 0.587 * source[:, :, 1] + 0.114 * source[:, :, 2]
    restored_gray = 0.299 * restored[:, :, 0] + 0.587 * restored[:, :, 1] + 0.114 * restored[:, :, 2]
    ssim = compute_global_ssim(source_gray, restored_gray)

    result = {
        "available": True,
        "mode": "full",
        "ssim": round(ssim, 4),
        "mse": round(mse, 3),
        "mae": round(mae, 3),
        "loss": round(normalized_loss, 6),
        "psnr": round(float(psnr), 2),
        "color_delta": round(color_delta, 3),
        "color_delta_percent": round(color_delta_percent, 3),
        "source_size": original_source_size,
        "restored_size": original_restored_size,
        "metric_size": [int(source.shape[1]), int(source.shape[0])],
        "restored_resized": resized_restored,
    }
    quality_metric_cache[cache_key] = result
    return result


def payload_bpp_for_task(task: Dict[str, Any], source_pixels: int) -> Optional[float]:
    if source_pixels <= 0:
        return None

    payload_bytes: Optional[float] = None
    payload_path_text = str(task.get("cnz_path") or "")
    if payload_path_text:
        payload_path = Path(payload_path_text)
        if payload_path.is_file():
            try:
                payload_bytes = float(payload_path.stat().st_size)
            except OSError:
                payload_bytes = None

    if payload_bytes is None:
        task_metrics = task.get("metrics") or {}
        payload_size_kb = task_metrics.get("payload_size_kb")
        try:
            payload_bytes = float(payload_size_kb) * 1024.0
        except (TypeError, ValueError):
            payload_bytes = None

    if payload_bytes is None or payload_bytes <= 0:
        return None
    return payload_bytes * 8.0 / float(source_pixels)


def refresh_history_index() -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    history_file_index.clear()
    history_batch_index.clear()
    for path in iter_history_files():
        try:
            stat = path.stat()
            resolved = path.resolve()
        except OSError:
            continue
        history_id = history_id_for_path(resolved)
        task_id = task_id_from_result(path)
        task = tasks_db.get(task_id or "") or {}
        if RESULTS_DIR.resolve() in resolved.parents:
            disk_batch_name = resolved.parent.name if resolved.parent != RESULTS_DIR.resolve() else ""
        else:
            disk_batch_name = ""
        batch_name = str(
            task.get("batch_name")
            or disk_batch_name
            or task.get("batch_id")
            or "Legacy outputs"
        )
        batch_id = str(task.get("batch_id") or "")
        batch_key = batch_id if TASK_ID_PATTERN.fullmatch(batch_id) else (
            "history_" + hashlib.sha256(batch_name.encode("utf-8")).hexdigest()[:16]
        )
        entry = {
                "history_id": history_id,
                "task_id": task_id,
                "filename": path.name,
                "original_name": task.get("original_name") or path.name,
                "relative_path": task.get("relative_path"),
                "batch_id": batch_id or None,
                "batch_key": batch_key,
                "batch_name": batch_name,
                "result_url": f"/download/history/{history_id}",
                "source_url": f"/download/source/{task_id}" if task_id and task.get("source_path") else None,
                "quality_url": f"/api/history/{history_id}/quality" if task_id and task.get("source_path") else None,
                "size_kb": round(stat.st_size / 1024.0, 2),
                "modified_at": stat.st_mtime,
                "legacy": RESULTS_DIR.resolve() not in resolved.parents,
            }
        entries.append(entry)
        batch = history_batch_index.setdefault(
            batch_key,
            {
                "batch_key": batch_key,
                "batch_id": batch_id or None,
                "batch_name": batch_name,
                "history_ids": [],
                "task_ids": set(),
                "storage_names": set(),
                "modified_at": 0.0,
            },
        )
        batch["history_ids"].append(history_id)
        if task_id:
            batch["task_ids"].add(task_id)
        if disk_batch_name:
            batch["storage_names"].add(disk_batch_name)
        batch["modified_at"] = max(float(batch["modified_at"]), stat.st_mtime)
    entries.sort(key=lambda item: float(item.get("modified_at") or 0), reverse=True)
    return entries


def delete_history_file(history_id: str) -> Optional[Path]:
    refresh_history_index()
    path = history_file_index.get(history_id)
    if path is None or not path.is_file():
        return None
    root = history_root_for_path(path)
    if root is None:
        return None
    path.unlink()
    cleanup_empty_dirs(path.parent, root)
    history_file_index.pop(history_id, None)
    return path


def result_paths_for_task(task_id: str, task: Optional[Dict[str, Any]] = None) -> List[Path]:
    paths: Dict[str, Path] = {}
    current = task or tasks_db.get(task_id) or {}
    for path_text in current.get("result_paths") or []:
        candidate = Path(str(path_text))
        if candidate.is_file():
            paths[str(candidate.resolve())] = candidate
    for url in current.get("result_urls") or []:
        url_text = str(url)
        if url_text.startswith("/download/history/"):
            history_id = url_text.rsplit("/", 1)[-1]
            refresh_history_index()
            candidate = history_file_index.get(history_id)
            if candidate and candidate.is_file():
                paths[str(candidate.resolve())] = candidate
        else:
            filename = url_text.split("/")[-1]
            candidate = RESULTS_DIR / safe_filename(filename)
            if candidate.is_file():
                paths[str(candidate.resolve())] = candidate
    for candidate in RESULTS_DIR.glob(f"{task_id}_*"):
        if candidate.is_file() and is_image_name(candidate.name):
            paths[str(candidate.resolve())] = candidate
    for entry in refresh_history_index():
        if entry.get("task_id") == task_id:
            candidate = history_file_index.get(str(entry["history_id"]))
            if candidate and candidate.is_file():
                paths[str(candidate.resolve())] = candidate
    return list(paths.values())


def delete_task_files(task_id: str, task: Optional[Dict[str, Any]] = None) -> int:
    current = task or tasks_db.get(task_id) or {}
    deleted = 0
    source_text = str(current.get("source_path", ""))
    payload_text = str(current.get("cnz_path", ""))
    if source_text and cleanup_file(Path(source_text), SOURCE_DIR):
        deleted += 1
    if payload_text and cleanup_file(Path(payload_text), CNZ_DIR):
        deleted += 1
    for result_path in result_paths_for_task(task_id, current):
        root = history_root_for_path(result_path)
        if root is None:
            continue
        try:
            result_path.unlink()
            deleted += 1
        except FileNotFoundError:
            continue
        cleanup_empty_dirs(result_path.parent, root)
    return deleted


def recover_tasks_from_disk() -> None:
    metadata_by_storage: Dict[str, Dict[str, Any]] = {}
    for metadata_path in BATCH_META_DIR.glob("*.json"):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(metadata, dict) and metadata.get("storage_name"):
            metadata_by_storage[str(metadata["storage_name"])] = metadata

    for batch_dir in SOURCE_DIR.iterdir():
        if not batch_dir.is_dir():
            continue
        metadata = metadata_by_storage.get(batch_dir.name) or {}
        metadata_tasks = {
            int(item.get("image_index") or 0): item
            for item in metadata.get("tasks") or []
            if isinstance(item, dict)
        }
        for source_path in batch_dir.iterdir():
            if not source_path.is_file() or not is_image_name(source_path.name):
                continue
            match = re.match(r"^(\d{4})_(.+)$", source_path.name)
            if not match:
                continue
            image_index = int(match.group(1))
            metadata_task = metadata_tasks.get(image_index) or {}
            task_id = str(metadata_task.get("task_id") or f"{batch_dir.name}_{match.group(1)}")
            if not TASK_ID_PATTERN.fullmatch(task_id):
                continue
            batch_id = str(metadata.get("batch_id") or batch_dir.name)
            batch_name = str(metadata.get("batch_name") or batch_dir.name)
            merge_task(
                task_id,
                batch_id=batch_id,
                batch_name=batch_name,
                batch_storage_name=batch_dir.name,
                image_index=image_index,
                status=(tasks_db.get(task_id) or {}).get("status", "stored"),
                relative_path=metadata_task.get("relative_path"),
                original_name=metadata_task.get("original_name") or match.group(2),
                source_filename=metadata_task.get("source_filename") or match.group(2),
                source_path=str(source_path),
                source_url=f"/download/source/{task_id}",
                metrics={"source_size_kb": round(source_path.stat().st_size / 1024.0, 2)},
            )

    for payload_path in CNZ_DIR.rglob("*"):
        if not payload_path.is_file():
            continue
        if payload_path.parent == CNZ_DIR:
            task_id = payload_path.name[:-7] if payload_path.name.endswith(".tar.gz") else payload_path.stem
        else:
            index_match = re.match(r"^(\d{4})_", payload_path.name)
            task_id = ""
            if index_match:
                image_index = int(index_match.group(1))
                for candidate_id, task in tasks_db.items():
                    if (
                        str(task.get("batch_storage_name") or "") == payload_path.parent.name
                        and int(task.get("image_index") or 0) == image_index
                    ):
                        task_id = candidate_id
                        break
        if not TASK_ID_PATTERN.fullmatch(task_id):
            continue
        merge_task(
            task_id,
            status="cnz_ready",
            cnz_path=str(payload_path),
            download_url=(
                f"/download/cnz/{payload_path.name}"
                if payload_path.parent == CNZ_DIR
                else f"/download/cnz-task/{task_id}/{payload_path.name}"
            ),
            metrics={"payload_size_kb": round(payload_path.stat().st_size / 1024.0, 2)},
        )

    grouped_results: Dict[str, List[Path]] = {}
    for result_path in RESULTS_DIR.rglob("*"):
        if not result_path.is_file() or not is_image_name(result_path.name):
            continue
        task_id = task_id_from_result(result_path)
        if not task_id:
            continue
        grouped_results.setdefault(task_id, []).append(result_path)

    for task_id, result_paths in grouped_results.items():
        sorted_paths = sorted(result_paths)
        result_urls = [f"/download/history/{history_id_for_path(path)}" for path in sorted_paths]
        merge_task(
            task_id,
            status="completed",
            result_urls=result_urls,
            result_paths=[str(path) for path in sorted_paths],
        )
        cleanup_task_intermediates(task_id)


recover_tasks_from_disk()


def default_board_worker_command() -> str:
    server_url = env_value("BOARD_WORKER_SERVER_URL", "http://192.168.137.1:8000")
    board_ip = env_value("BOARD_IP", "192.168.137.3")
    sudo_password = os.environ.get("NPU_SUDO_PASSWORD", "")
    if not sudo_password:
        raise RuntimeError("NPU_SUDO_PASSWORD is not set")
    core_masks = env_value("BOARD_CORE_MASKS", "0,1,2")
    workers_per_core = env_value("BOARD_WORKERS_PER_CORE", "4")
    image_workers = env_value("BOARD_IMAGE_WORKERS", "2")
    queue_depth = env_value("BOARD_QUEUE_DEPTH", "128")
    tile_overlap = env_value("BOARD_TILE_OVERLAP", "4")
    crop_workers = env_value("BOARD_CROP_WORKERS", "4")
    entropy_workers = env_value("BOARD_ENTROPY_WORKERS", "6")
    zlib_level = env_value("BOARD_ZLIB_LEVEL", "6")
    entropy_effort = env_value("BOARD_ENTROPY_EFFORT", "balanced")
    y_entropy = env_value("BOARD_Y_ENTROPY", "gaussian-rans")
    package_gzip_level = env_value("BOARD_PACKAGE_GZIP_LEVEL", "3")
    upload_workers = env_value("BOARD_UPLOAD_WORKERS", "1")
    return (
        "python3 rk3588_hyper_client.py worker "
        f"--server-url {shlex.quote(server_url)} "
        f"--board-ip {shlex.quote(board_ip)} "
        "--metrics-interval 0.2 "
        f"--npu-sudo-password {shlex.quote(sudo_password)} "
        f"--core-masks {shlex.quote(core_masks)} "
        f"--workers-per-core {shlex.quote(workers_per_core)} "
        f"--image-workers {shlex.quote(image_workers)} "
        f"--queue-depth {shlex.quote(queue_depth)} "
        f"--tile-overlap {shlex.quote(tile_overlap)} "
        f"--crop-workers {shlex.quote(crop_workers)} "
        f"--entropy-workers {shlex.quote(entropy_workers)} "
        f"--zlib-level {shlex.quote(zlib_level)} "
        f"--entropy-effort {shlex.quote(entropy_effort)} "
        f"--y-entropy {shlex.quote(y_entropy)} "
        f"--package-gzip-level {shlex.quote(package_gzip_level)} "
        f"--upload-workers {shlex.quote(upload_workers)} "
        "--max-pending-uploads 4"
    )


def board_source_sync_files(work_dir: str) -> List[tuple[Path, str]]:
    local_project_root = Path(__file__).resolve().parents[2]
    remote_root = work_dir.rstrip("/")
    return [
        (
            local_project_root / "board_hyper" / "rk3588_hyper_client.py",
            f"{remote_root}/rk3588_hyper_client.py",
        ),
        (
            local_project_root / "board_hyper" / "board" / "src" / "rknn_hyper_ms_compress.cpp",
            f"{remote_root}/board/src/rknn_hyper_ms_compress.cpp",
        ),
        (
            local_project_root / "board_hyper" / "board" / "src" / "cnz_codec.cpp",
            f"{remote_root}/board/src/cnz_codec.cpp",
        ),
        (
            local_project_root / "board_hyper" / "board" / "include" / "cnz_codec.h",
            f"{remote_root}/board/include/cnz_codec.h",
        ),
    ]


def update_board_worker_via_ssh() -> Dict[str, Any]:
    if paramiko is None:
        raise RuntimeError("paramiko is not installed. Run: pip install paramiko")

    host = env_value("BOARD_SSH_HOST", "192.168.137.3")
    port = int(env_value("BOARD_SSH_PORT", "22"))
    user = env_value("BOARD_SSH_USER", "elf")
    password = os.environ.get("BOARD_SSH_PASSWORD", "")
    if not password:
        raise RuntimeError("BOARD_SSH_PASSWORD is not set")

    work_dir = env_value("BOARD_WORK_DIR", "/home/elf/Desktop/board_hyper")
    sync_files = board_source_sync_files(work_dir)
    remote_script = "\n".join(
        [
            "set -e",
            f"cd {shlex.quote(work_dir)}",
            "cmake -S board -B board/build -DCMAKE_BUILD_TYPE=Release",
            "cmake --build board/build -j4",
        ]
    )

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        client.connect(
            hostname=host,
            port=port,
            username=user,
            password=password,
            timeout=8,
            banner_timeout=8,
            auth_timeout=8,
        )
        with client.open_sftp() as sftp:
            for local_path, remote_path in sync_files:
                if not local_path.exists():
                    raise RuntimeError(f"local board source not found: {local_path}")
                sftp.put(str(local_path), remote_path)
        stdin, stdout, stderr = client.exec_command(f"bash -lc {shlex.quote(remote_script)}", timeout=180)
        _ = stdin
        output = stdout.read().decode("utf-8", errors="replace").strip()
        error = stderr.read().decode("utf-8", errors="replace").strip()
        exit_code = stdout.channel.recv_exit_status()
    finally:
        client.close()

    if exit_code != 0:
        raise RuntimeError(error or output or f"remote update failed with exit code {exit_code}")

    return {
        "status": "updated",
        "message": "sources uploaded and incremental build completed",
        "board_ip": host,
        "work_dir": work_dir,
        "build_output": output[-4000:],
        "timestamp": now_ts(),
    }


def restart_board_worker_via_ssh() -> Dict[str, Any]:
    if paramiko is None:
        raise RuntimeError("paramiko is not installed. Run: pip install paramiko")

    host = env_value("BOARD_SSH_HOST", "192.168.137.3")
    port = int(env_value("BOARD_SSH_PORT", "22"))
    user = env_value("BOARD_SSH_USER", "elf")
    password = os.environ.get("BOARD_SSH_PASSWORD", "")
    if not password:
        raise RuntimeError("BOARD_SSH_PASSWORD is not set")
    work_dir = env_value("BOARD_WORK_DIR", "/home/elf/Desktop/board_hyper")
    log_path = env_value("BOARD_WORKER_LOG", "rk3588_worker.log")
    pid_path = env_value("BOARD_WORKER_PID", "rk3588_worker.pid")
    worker_command = env_value("BOARD_WORKER_COMMAND", default_board_worker_command())
    start_summary = (
        "[web-start] "
        f"core_masks={env_value('BOARD_CORE_MASKS', '0,1,2')} "
        f"workers_per_core={env_value('BOARD_WORKERS_PER_CORE', '4')} "
        f"image_workers={env_value('BOARD_IMAGE_WORKERS', '2')} "
        f"queue_depth={env_value('BOARD_QUEUE_DEPTH', '128')} "
        f"tile_overlap={env_value('BOARD_TILE_OVERLAP', '4')} "
        f"crop_workers={env_value('BOARD_CROP_WORKERS', '4')} "
        f"entropy_workers={env_value('BOARD_ENTROPY_WORKERS', '6')} "
        f"entropy_effort={env_value('BOARD_ENTROPY_EFFORT', 'balanced')} "
        f"zlib_level={env_value('BOARD_ZLIB_LEVEL', '6')} "
        f"package_gzip_level={env_value('BOARD_PACKAGE_GZIP_LEVEL', '3')} "
        f"upload_workers={env_value('BOARD_UPLOAD_WORKERS', '1')}"
    )

    remote_script = "\n".join(
        [
            "set -e",
            f"cd {shlex.quote(work_dir)}",
            f"pid_file={shlex.quote(pid_path)}",
            'if [ -s "$pid_file" ]; then',
            '  old_pid="$(cat "$pid_file" 2>/dev/null || true)"',
            '  case "$old_pid" in',
            '    ""|*[!0-9]*) ;;',
            '    *)',
            '      pkill -TERM -P "$old_pid" 2>/dev/null || true',
            '      kill "$old_pid" 2>/dev/null || true',
            "      sleep 0.5",
            '      pkill -KILL -P "$old_pid" 2>/dev/null || true',
            '      kill -9 "$old_pid" 2>/dev/null || true',
            "      ;;",
            "  esac",
            "fi",
            "pkill -TERM -f '[r]knn_hyper_ms_compress.*--tiled-server' 2>/dev/null || true",
            "sleep 0.5",
            f"printf '%s\\n' {shlex.quote(start_summary)} > {shlex.quote(log_path)}",
            f"nohup {worker_command} >> {shlex.quote(log_path)} 2>&1 < /dev/null &",
            "pid=$!",
            'echo "$pid" > "$pid_file"',
            "sleep 0.5",
            'if ! kill -0 "$pid" 2>/dev/null; then',
            '  echo "worker exited immediately" >&2',
            f"  tail -n 80 {shlex.quote(log_path)} >&2 || true",
            "  exit 1",
            "fi",
            'echo "$pid"',
        ]
    )

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        client.connect(
            hostname=host,
            port=port,
            username=user,
            password=password,
            timeout=8,
            banner_timeout=8,
            auth_timeout=8,
        )
        stdin, stdout, stderr = client.exec_command(f"bash -lc {shlex.quote(remote_script)}", timeout=20)
        _ = stdin
        output = stdout.read().decode("utf-8", errors="replace").strip()
        error = stderr.read().decode("utf-8", errors="replace").strip()
        exit_code = stdout.channel.recv_exit_status()
    finally:
        client.close()

    if exit_code not in (0, -1) or not output:
        raise RuntimeError(error or output or f"remote restart failed with exit code {exit_code}")

    pid = output.splitlines()[-1].strip() if output else ""
    return {
        "status": "restarted",
        "board_ip": host,
        "pid": pid,
        "work_dir": work_dir,
        "log_path": log_path,
        "pid_path": pid_path,
        "command": worker_command,
        "timestamp": now_ts(),
    }


def read_board_worker_log_via_ssh(lines: int = 120) -> Dict[str, Any]:
    if paramiko is None:
        raise RuntimeError("paramiko is not installed. Run: pip install paramiko")

    host = env_value("BOARD_SSH_HOST", "192.168.137.3")
    port = int(env_value("BOARD_SSH_PORT", "22"))
    user = env_value("BOARD_SSH_USER", "elf")
    password = os.environ.get("BOARD_SSH_PASSWORD", "")
    if not password:
        raise RuntimeError("BOARD_SSH_PASSWORD is not set")

    work_dir = env_value("BOARD_WORK_DIR", "/home/elf/Desktop/board_hyper")
    log_path = env_value("BOARD_WORKER_LOG", "rk3588_worker.log")
    safe_lines = max(20, min(500, int(lines)))
    remote_script = "\n".join(
        [
            f"cd {shlex.quote(work_dir)}",
            f"if [ -f {shlex.quote(log_path)} ]; then",
            f"  tail -n {safe_lines} {shlex.quote(log_path)}",
            "else",
            f"  echo 'log file not found: {log_path}'",
            "fi",
        ]
    )

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        client.connect(
            hostname=host,
            port=port,
            username=user,
            password=password,
            timeout=8,
            banner_timeout=8,
            auth_timeout=8,
        )
        stdin, stdout, stderr = client.exec_command(f"bash -lc {shlex.quote(remote_script)}", timeout=10)
        _ = stdin
        output = stdout.read().decode("utf-8", errors="replace")
        error = stderr.read().decode("utf-8", errors="replace").strip()
        exit_code = stdout.channel.recv_exit_status()
    finally:
        client.close()

    if exit_code != 0:
        raise RuntimeError(error or f"remote log read failed with exit code {exit_code}")

    return {
        "board_ip": host,
        "work_dir": work_dir,
        "log_path": log_path,
        "lines": safe_lines,
        "text": output,
        "timestamp": now_ts(),
    }


def stop_board_worker_via_ssh() -> Dict[str, Any]:
    if paramiko is None:
        raise RuntimeError("paramiko is not installed. Run: pip install paramiko")

    host = env_value("BOARD_SSH_HOST", "192.168.137.3")
    port = int(env_value("BOARD_SSH_PORT", "22"))
    user = env_value("BOARD_SSH_USER", "elf")
    password = os.environ.get("BOARD_SSH_PASSWORD", "")
    if not password:
        raise RuntimeError("BOARD_SSH_PASSWORD is not set")

    work_dir = env_value("BOARD_WORK_DIR", "/home/elf/Desktop/board_hyper")
    pid_path = env_value("BOARD_WORKER_PID", "rk3588_worker.pid")
    remote_script = "\n".join(
        [
            "set -e",
            f"cd {shlex.quote(work_dir)}",
            f"pid_file={shlex.quote(pid_path)}",
            "pkill -TERM -f '[r]knn_hyper_ms_compress.*--tiled-server' 2>/dev/null || true",
            'if [ ! -s "$pid_file" ]; then',
            "  echo not_running",
            "  exit 0",
            "fi",
            'pid="$(cat "$pid_file" 2>/dev/null || true)"',
            'case "$pid" in',
            '  ""|*[!0-9]*) rm -f "$pid_file"; echo invalid_pid; exit 0 ;;',
            "esac",
            'if kill -0 "$pid" 2>/dev/null; then',
            '  pkill -TERM -P "$pid" 2>/dev/null || true',
            '  kill "$pid" 2>/dev/null || true',
            "  sleep 0.8",
            '  pkill -KILL -P "$pid" 2>/dev/null || true',
            '  kill -9 "$pid" 2>/dev/null || true',
            '  rm -f "$pid_file"',
            '  echo "stopped $pid"',
            "else",
            '  rm -f "$pid_file"',
            '  echo "not_running $pid"',
            "fi",
        ]
    )

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        client.connect(
            hostname=host,
            port=port,
            username=user,
            password=password,
            timeout=8,
            banner_timeout=8,
            auth_timeout=8,
        )
        stdin, stdout, stderr = client.exec_command(f"bash -lc {shlex.quote(remote_script)}", timeout=12)
        _ = stdin
        output = stdout.read().decode("utf-8", errors="replace").strip()
        error = stderr.read().decode("utf-8", errors="replace").strip()
        exit_code = stdout.channel.recv_exit_status()
    finally:
        client.close()

    if exit_code != 0:
        raise RuntimeError(error or output or f"remote stop failed with exit code {exit_code}")

    return {
        "status": "stopped" if output.startswith("stopped") else "not_running",
        "message": output,
        "board_ip": host,
        "work_dir": work_dir,
        "pid_path": pid_path,
        "timestamp": now_ts(),
    }


@app.get("/")
async def root():
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return HTMLResponse("<h1>Dashboard not found</h1>", status_code=404)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    await manager.connect(websocket)
    try:
        await websocket.send_json(
            {
                "event": "snapshot",
                "data": {
                    "tasks": [public_task(task) for task in tasks_db.values()],
                    "board_metrics": latest_board_metrics,
                },
            }
        )
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)


@app.post("/upload/source-folder")
async def upload_source_folder(
    files: List[UploadFile] = File(...),
    relative_paths: Optional[List[str]] = Form(None),
    folder_name: Optional[str] = Form(None),
) -> Dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")

    relative_paths = relative_paths or []
    inferred_folder = ""
    if relative_paths:
        inferred_folder = str(relative_paths[0] or "").replace("\\", "/").split("/")[0]
    requested_batch_name = safe_display_name(folder_name or inferred_folder, fallback="Uploaded Folder")
    storage_name = unique_batch_storage_name(requested_batch_name)
    batch_name = storage_name

    batch_id = unique_batch_id(storage_name)
    batch_dir = SOURCE_DIR / storage_name
    batch_dir.mkdir(parents=True, exist_ok=True)

    created_tasks: List[Dict[str, Any]] = []

    for upload_index, upload in enumerate(files):
        client_rel = relative_paths[upload_index] if upload_index < len(relative_paths) else upload.filename
        rel_path = str(client_rel or upload.filename or f"image_{upload_index:04d}")
        if not is_image_name(rel_path):
            continue

        original_name = Path(rel_path.replace("\\", "/")).name
        safe_name = safe_storage_component(original_name, fallback=f"image_{upload_index:04d}")
        task_id = f"{batch_id}_{len(created_tasks):04d}"
        deleted_task_ids.discard(task_id)
        saved_name = f"{len(created_tasks):04d}_{safe_name}"
        source_path = batch_dir / saved_name

        with source_path.open("wb") as buffer:
            shutil.copyfileobj(upload.file, buffer)

        source_size_kb = round(source_path.stat().st_size / 1024.0, 2)
        task = merge_task(
            task_id,
            batch_id=batch_id,
            batch_name=batch_name,
            batch_storage_name=storage_name,
            image_index=len(created_tasks),
            status="queued",
            mode="large",
            relative_path=rel_path,
            original_name=original_name,
            source_filename=safe_name,
            source_path=str(source_path),
            source_url=f"/download/source/{task_id}",
            download_url=f"/download/source/{task_id}",
            created_at=now_ts(),
            metrics={"source_size_kb": source_size_kb},
        )
        created_tasks.append(task)

    if not created_tasks:
        raise HTTPException(status_code=400, detail="No supported image files found")

    image_count = len(created_tasks)
    write_batch_metadata(batch_id, batch_name, storage_name, created_tasks)
    async with queue_lock:
        for task in created_tasks:
            task = merge_task(task["task_id"], image_count=image_count)
            pending_image_tasks.append(task["task_id"])

    public_tasks = [public_task(tasks_db[task["task_id"]]) for task in created_tasks]
    await manager.broadcast(
        {
            "event": "batch_created",
            "data": {
                "batch_id": batch_id,
                "batch_name": batch_name,
                "image_count": image_count,
                "tasks": public_tasks,
                "queue_depth": len(pending_image_tasks),
            },
        }
    )

    return {
        "batch_id": batch_id,
        "batch_name": batch_name,
        "image_count": image_count,
        "tasks": public_tasks,
    }


@app.post("/board/claim")
async def claim_board_task(request: BoardClaimRequest) -> Dict[str, Any]:
    claimed: Optional[Dict[str, Any]] = None

    async with queue_lock:
        while pending_image_tasks:
            task_id = pending_image_tasks.popleft()
            task = tasks_db.get(task_id)
            if not task or task.get("status") not in {"queued", "retry"}:
                continue
            claimed = merge_task(
                task_id,
                status="assigned",
                board_id=request.board_id,
                board_ip=request.board_ip,
            )
            break

    if claimed is None:
        return {"task": None, "queue_depth": len(pending_image_tasks)}

    public = public_task(claimed)
    await manager.broadcast({"event": "status_update", "data": public})
    return {"task": public, "queue_depth": len(pending_image_tasks)}


@app.post("/status")
async def update_status(update: StatusUpdate) -> Dict[str, Any]:
    if update.task_id in deleted_task_ids:
        return {"message": "Task was deleted; status ignored", "ignored": True}
    task = merge_task(
        update.task_id,
        status=update.status,
        metrics=update.metrics,
        message=update.message,
    )
    public = public_task(task)
    await manager.broadcast({"event": "status_update", "data": public})
    return {"message": "Status updated successfully", "task": public}


@app.post("/metrics/board")
async def update_board_metrics(payload: Dict[str, Any]) -> Dict[str, Any]:
    global latest_board_metrics
    merged = dict(latest_board_metrics)
    for key, value in payload.items():
        if value is not None:
            merged[key] = value
    latest_board_metrics = merged
    latest_board_metrics.setdefault("board_ip", "192.168.137.3")
    latest_board_metrics["received_at"] = now_ts()
    await manager.broadcast({"event": "board_metrics", "data": latest_board_metrics})
    return {"message": "Board metrics updated"}


@app.get("/metrics/board/latest")
async def get_latest_board_metrics() -> Dict[str, Any]:
    return latest_board_metrics


@app.post("/board/restart-worker")
async def restart_board_worker() -> Dict[str, Any]:
    try:
        result = await asyncio.to_thread(restart_board_worker_via_ssh)
    except Exception as exc:
        print(f"[board restart error] {exc}", flush=True)
        result = {
            "status": "error",
            "message": str(exc),
            "board_ip": env_value("BOARD_SSH_HOST", "192.168.137.3"),
            "timestamp": now_ts(),
        }
        await manager.broadcast({"event": "board_control", "data": result})
        raise HTTPException(status_code=500, detail=result["message"])

    await manager.broadcast({"event": "board_control", "data": result})
    return result


@app.post("/board/update-worker")
async def update_board_worker() -> Dict[str, Any]:
    try:
        result = await asyncio.to_thread(update_board_worker_via_ssh)
    except Exception as exc:
        print(f"[board update error] {exc}", flush=True)
        result = {
            "status": "error",
            "message": str(exc),
            "board_ip": env_value("BOARD_SSH_HOST", "192.168.137.3"),
            "timestamp": now_ts(),
        }
        await manager.broadcast({"event": "board_control", "data": result})
        raise HTTPException(status_code=500, detail=result["message"])

    await manager.broadcast({"event": "board_control", "data": result})
    return result


@app.post("/board/stop-worker")
async def stop_board_worker() -> Dict[str, Any]:
    try:
        result = await asyncio.to_thread(stop_board_worker_via_ssh)
    except Exception as exc:
        result = {
            "status": "error",
            "message": str(exc),
            "board_ip": env_value("BOARD_SSH_HOST", "192.168.137.3"),
            "timestamp": now_ts(),
        }
        await manager.broadcast({"event": "board_control", "data": result})
        raise HTTPException(status_code=500, detail=result["message"])

    interrupted: List[Dict[str, Any]] = []
    for task_id, task in list(tasks_db.items()):
        if str(task.get("status")) in {"assigned", "compressing", "transmitting_cnz"}:
            interrupted_task = merge_task(
                task_id,
                status="error",
                message="Board worker stopped",
            )
            interrupted.append(public_task(interrupted_task))

    await manager.broadcast({"event": "board_control", "data": result})
    for task in interrupted:
        await manager.broadcast({"event": "status_update", "data": task})
    result["interrupted_tasks"] = len(interrupted)
    return result


@app.get("/board/worker-log")
async def get_board_worker_log(lines: int = Query(120, ge=20, le=500)) -> Dict[str, Any]:
    try:
        return await asyncio.to_thread(read_board_worker_log_via_ssh, lines)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/upload/cnz")
async def upload_cnz(
    task_id: str = Form(...),
    file: UploadFile = File(...),
    metrics: str = Form("{}"),
) -> Dict[str, Any]:
    require_safe_id(task_id, "task_id")
    if task_id in deleted_task_ids:
        raise HTTPException(status_code=410, detail="Task was deleted")
    task = tasks_db.get(task_id) or {}

    filename = safe_filename(file.filename, fallback=f"{task_id}.tar.gz")
    if filename.endswith(".tar.gz"):
        ext = ".tar.gz"
    else:
        ext = Path(filename).suffix or ".cnz"

    storage_name = safe_storage_component(str(task.get("batch_storage_name") or task.get("batch_name") or task_id))
    payload_dir = CNZ_DIR / storage_name
    payload_dir.mkdir(parents=True, exist_ok=True)
    saved_filename = task_storage_filename(task, ext)
    file_path = payload_dir / saved_filename
    with file_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    metrics_dict = parse_metrics(metrics)
    metrics_dict.setdefault("payload_size_kb", round(file_path.stat().st_size / 1024.0, 2))

    task = merge_task(
        task_id,
        status="cnz_ready",
        metrics=metrics_dict,
        download_url=f"/download/cnz-task/{task_id}/{saved_filename}",
        cnz_path=str(file_path),
    )
    public = public_task(task)

    await manager.broadcast({"event": "cnz_uploaded", "data": public})
    return {"message": "CNZ payload uploaded successfully", "task_id": task_id}


@app.post("/upload/result")
async def upload_result(
    task_id: str = Form(...),
    files: List[UploadFile] = File(...),
    metrics: str = Form("{}"),
) -> Dict[str, Any]:
    require_safe_id(task_id, "task_id")
    if task_id in deleted_task_ids:
        raise HTTPException(status_code=410, detail="Task was deleted")
    if not files:
        raise HTTPException(status_code=400, detail="No result files uploaded")

    task = tasks_db.get(task_id) or {}
    storage_name = safe_storage_component(str(task.get("batch_storage_name") or task.get("batch_name") or task_id))
    result_dir = RESULTS_DIR / storage_name
    result_dir.mkdir(parents=True, exist_ok=True)
    result_urls: List[str] = []
    result_paths: List[str] = []
    for result_index, upload in enumerate(files):
        upload_suffix = Path(safe_filename(upload.filename, fallback="result.png")).suffix.lower() or ".png"
        saved_filename = task_storage_filename(task, upload_suffix)
        if len(files) > 1:
            stem = Path(saved_filename).stem
            saved_filename = f"{stem}_{result_index:02d}{upload_suffix}"
        file_path = result_dir / saved_filename
        with file_path.open("wb") as buffer:
            shutil.copyfileobj(upload.file, buffer)
        history_id = history_id_for_path(file_path)
        result_urls.append(f"/download/history/{history_id}")
        result_paths.append(str(file_path))

    metrics_dict = parse_metrics(metrics)
    metrics_dict.setdefault("result_count", len(result_urls))

    task = merge_task(
        task_id,
        status="completed",
        metrics=metrics_dict,
        result_urls=result_urls,
        result_paths=result_paths,
    )
    cleanup_task_intermediates(task_id)
    public = public_task(task)

    await manager.broadcast({"event": "task_completed", "data": public})
    await manager.broadcast({"event": "history_updated", "data": {"task_id": task_id}})
    return {"message": f"{len(files)} result images uploaded successfully"}


@app.get("/download/source/{task_id}")
async def download_source(task_id: str):
    require_safe_id(task_id, "task_id")
    task = tasks_db.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    source_path = Path(str(task.get("source_path", "")))
    if not source_path.exists():
        raise HTTPException(status_code=404, detail="Source image not found")

    return inline_image_response(source_path, str(task.get("source_filename") or source_path.name))


@app.get("/download/cnz/{filename}")
async def download_cnz(filename: str):
    safe = safe_filename(filename)
    if safe != filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    file_path = CNZ_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    task_id = filename[:-7] if filename.endswith(".tar.gz") else Path(filename).stem
    task = merge_task(task_id, status="decoding")
    await manager.broadcast({"event": "status_update", "data": public_task(task)})
    return FileResponse(file_path, media_type="application/octet-stream", filename=filename)


@app.get("/download/cnz-task/{task_id}/{filename}")
async def download_task_cnz(task_id: str, filename: str):
    require_safe_id(task_id, "task_id")
    task = tasks_db.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    file_path = Path(str(task.get("cnz_path", "")))
    if not file_path.is_file() or file_path.name != filename:
        raise HTTPException(status_code=404, detail="Payload not found")
    task = merge_task(task_id, status="decoding")
    await manager.broadcast({"event": "status_update", "data": public_task(task)})
    return FileResponse(file_path, media_type="application/octet-stream", filename=filename)


@app.get("/download/result/{filename}")
async def download_result(filename: str):
    safe = safe_filename(filename)
    if safe != filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    file_path = RESULTS_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return inline_image_response(file_path)


@app.get("/download/history/{history_id}")
async def download_history(history_id: str):
    if not re.fullmatch(r"[a-f0-9]{24}", history_id):
        raise HTTPException(status_code=400, detail="Invalid history id")
    refresh_history_index()
    file_path = history_file_index.get(history_id)
    if file_path is None or not file_path.is_file():
        raise HTTPException(status_code=404, detail="History image not found")
    return inline_image_response(file_path)


@app.get("/api/history")
async def list_history() -> Dict[str, Any]:
    entries = refresh_history_index()
    entries_by_batch: Dict[str, List[Dict[str, Any]]] = {}
    for entry in entries:
        entries_by_batch.setdefault(str(entry["batch_key"]), []).append(entry)
    batches = []
    for batch_key, batch in history_batch_index.items():
        items = entries_by_batch.get(batch_key, [])
        batches.append(
            {
                "batch_key": batch_key,
                "batch_id": batch.get("batch_id"),
                "batch_name": batch.get("batch_name"),
                "modified_at": batch.get("modified_at"),
                "image_count": len(items),
                "items": items,
            }
        )
    batches.sort(key=lambda item: float(item.get("modified_at") or 0), reverse=True)
    return {"batches": batches, "items": entries, "count": len(entries)}


@app.get("/api/history/{history_id}/quality")
async def history_quality(history_id: str) -> Dict[str, Any]:
    if not re.fullmatch(r"[a-f0-9]{24}", history_id):
        raise HTTPException(status_code=400, detail="Invalid history id")
    refresh_history_index()
    restored_path = history_file_index.get(history_id)
    if restored_path is None or not restored_path.is_file():
        raise HTTPException(status_code=404, detail="History image not found")

    task_id = task_id_from_result(restored_path)
    task = tasks_db.get(task_id or "") or {}
    source_path_text = str(task.get("source_path") or "")
    if not source_path_text:
        return {"available": False, "reason": "Source image unavailable"}
    source_path = Path(source_path_text)
    metrics = dict(await asyncio.to_thread(compute_quality_metrics, source_path, restored_path))
    if metrics.get("available"):
        source_size = metrics.get("source_size")
        if isinstance(source_size, list) and len(source_size) == 2:
            source_pixels = int(source_size[0]) * int(source_size[1])
            bpp = payload_bpp_for_task(task, source_pixels)
            metrics["bpp"] = round(bpp, 4) if bpp is not None else None
    metrics["history_id"] = history_id
    metrics["task_id"] = task_id
    return metrics


@app.delete("/api/history/batch/{batch_key}")
async def delete_history_batch(batch_key: str) -> Dict[str, Any]:
    if not TASK_ID_PATTERN.fullmatch(batch_key):
        raise HTTPException(status_code=400, detail="Invalid batch key")
    refresh_history_index()
    batch = history_batch_index.get(batch_key)
    if not batch:
        raise HTTPException(status_code=404, detail="History batch not found")

    task_ids = set(str(item) for item in batch.get("task_ids") or [])
    batch_id = str(batch.get("batch_id") or "")
    if batch_id:
        task_ids.update(
            task_id
            for task_id, task in tasks_db.items()
            if str(task.get("batch_id") or "") == batch_id
        )

    deleted_files = 0
    async with queue_lock:
        remove_pending_task_ids(task_ids)
        for task_id in task_ids:
            task = tasks_db.get(task_id)
            deleted_files += delete_task_files(task_id, task)
            tasks_db.pop(task_id, None)
            deleted_task_ids.add(task_id)

    for history_id in list(batch.get("history_ids") or []):
        path = history_file_index.get(str(history_id))
        if path and path.is_file():
            root = history_root_for_path(path)
            if root is not None:
                path.unlink()
                cleanup_empty_dirs(path.parent, root)
                deleted_files += 1

    for storage_name in batch.get("storage_names") or []:
        for root in (SOURCE_DIR, CNZ_DIR, RESULTS_DIR):
            directory = root / str(storage_name)
            if directory.is_dir():
                shutil.rmtree(directory)

    if batch_id:
        metadata_path = BATCH_META_DIR / f"{batch_id}.json"
        metadata_path.unlink(missing_ok=True)

    await manager.broadcast(
        {
            "event": "history_updated",
            "data": {"deleted_batch_key": batch_key, "task_ids": sorted(task_ids)},
        }
    )
    await manager.broadcast(
        {
            "event": "tasks_deleted",
            "data": {"task_ids": sorted(task_ids), "batch_key": batch_key},
        }
    )
    return {
        "deleted_batch_key": batch_key,
        "deleted_tasks": len(task_ids),
        "deleted_files": deleted_files,
    }


@app.delete("/api/history/{history_id}")
async def delete_history(history_id: str) -> Dict[str, Any]:
    if not re.fullmatch(r"[a-f0-9]{24}", history_id):
        raise HTTPException(status_code=400, detail="Invalid history id")
    refresh_history_index()
    path = history_file_index.get(history_id)
    task_id = task_id_from_result(path) if path else None
    deleted_path = delete_history_file(history_id)
    if deleted_path is None:
        raise HTTPException(status_code=404, detail="History image not found")

    if task_id and task_id in tasks_db:
        remaining = result_paths_for_task(task_id)
        task = tasks_db[task_id]
        remaining_urls = [f"/download/history/{history_id_for_path(path)}" for path in remaining]
        merge_task(
            task_id,
            result_urls=remaining_urls,
            result_paths=[str(path) for path in remaining],
            status="completed" if remaining_urls else ("stored" if task.get("source_path") else "deleted"),
        )
    await manager.broadcast({"event": "history_updated", "data": {"deleted_history_id": history_id}})
    return {"deleted": 1, "history_id": history_id, "filename": deleted_path.name}


@app.get("/api/tasks")
async def list_tasks() -> Dict[str, Any]:
    return {
        "tasks": [public_task(task) for task in tasks_db.values()],
        "queue_depth": len(pending_image_tasks),
        "board_metrics": latest_board_metrics,
    }


@app.delete("/api/tasks")
async def clear_tasks(status: Optional[str] = Query(None)) -> Dict[str, Any]:
    if status is None:
        removable_ids = set(tasks_db.keys())
    else:
        removable_ids = {
            task_id
            for task_id, task in tasks_db.items()
            if str(task.get("status")) == status
        }

    async with queue_lock:
        remove_pending_task_ids(removable_ids)
        for task_id in removable_ids:
            tasks_db.pop(task_id, None)

    await manager.broadcast(
        {
            "event": "tasks_deleted",
            "data": {"task_ids": sorted(removable_ids), "status": status},
        }
    )
    return {"deleted": len(removable_ids), "task_ids": sorted(removable_ids)}


@app.post("/api/tasks/stop-all")
async def stop_all_tasks() -> Dict[str, Any]:
    stopped_tasks: List[Dict[str, Any]] = []
    stopped_ids: List[str] = []
    decode_task_ids: List[str] = []
    board_task_ids: List[str] = []

    async with queue_lock:
        task_ids = [
            task_id
            for task_id, task in tasks_db.items()
            if str(task.get("status")) in STOPPABLE_STATUSES
        ]
        remove_pending_task_ids(set(task_ids))

        for task_id in task_ids:
            task = tasks_db.get(task_id) or {}
            status = str(task.get("status"))
            if status in DECODE_ACTIVE_STATUSES:
                decode_task_ids.append(task_id)
            if status in BOARD_ACTIVE_STATUSES:
                board_task_ids.append(task_id)

            stopped = merge_task(
                task_id,
                status="stopped",
                message="Stopped by user",
            )
            deleted_task_ids.add(task_id)
            stopped_ids.append(task_id)
            stopped_tasks.append(public_task(stopped))

    for task_id in decode_task_ids:
        await manager.broadcast(
            {
                "event": "decode_control",
                "data": {"action": "cancel", "task_id": task_id},
            }
        )

    board_result: Optional[Dict[str, Any]] = None
    if board_task_ids:
        try:
            board_result = await asyncio.to_thread(stop_board_worker_via_ssh)
        except Exception as exc:
            board_result = {
                "status": "error",
                "message": str(exc),
                "board_ip": env_value("BOARD_SSH_HOST", "192.168.137.3"),
                "timestamp": now_ts(),
            }
        await manager.broadcast({"event": "board_control", "data": board_result})

    for task in stopped_tasks:
        await manager.broadcast({"event": "status_update", "data": task})

    return {
        "stopped": len(stopped_ids),
        "task_ids": stopped_ids,
        "tasks": stopped_tasks,
        "decode_cancelled": len(decode_task_ids),
        "board_interrupted": len(board_task_ids),
        "board_result": board_result,
    }


@app.post("/api/tasks/retry-errors")
async def retry_error_tasks() -> Dict[str, Any]:
    retried: List[Dict[str, Any]] = []

    async with queue_lock:
        queued_ids = set(pending_image_tasks)
        for task_id, task in list(tasks_db.items()):
            if str(task.get("status")) != "error":
                continue
            source_path = Path(str(task.get("source_path", "")))
            if not source_path.exists():
                continue
            task = merge_task(task_id, status="queued", message="", result_urls=[])
            if task_id not in queued_ids:
                pending_image_tasks.append(task_id)
                queued_ids.add(task_id)
            retried.append(public_task(task))

    for task in retried:
        await manager.broadcast({"event": "status_update", "data": task})

    return {"retried": len(retried), "tasks": retried, "queue_depth": len(pending_image_tasks)}


@app.post("/api/tasks/{task_id}/stop-decode")
async def stop_decode_task(task_id: str) -> Dict[str, Any]:
    require_safe_id(task_id, "task_id")
    task = tasks_db.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    if str(task.get("status")) not in {"cnz_ready", "decoding", "cancel_requested"}:
        raise HTTPException(status_code=409, detail="Task is not waiting for or running decode")

    task = merge_task(task_id, status="cancel_requested", message="Stopping PC decode")
    public = public_task(task)
    await manager.broadcast({"event": "status_update", "data": public})
    await manager.broadcast(
        {
            "event": "decode_control",
            "data": {"action": "cancel", "task_id": task_id},
        }
    )
    return {"message": "Decode stop requested", "task": public}


@app.delete("/api/tasks/{task_id}")
async def delete_task(task_id: str) -> Dict[str, Any]:
    require_safe_id(task_id, "task_id")
    task = tasks_db.get(task_id)
    if task and str(task.get("status")) in {"cnz_ready", "decoding", "cancel_requested"}:
        await manager.broadcast(
            {
                "event": "decode_control",
                "data": {"action": "cancel", "task_id": task_id},
            }
        )

    async with queue_lock:
        remove_pending_task_ids({task_id})
        task = tasks_db.pop(task_id, task)
        deleted_task_ids.add(task_id)

    deleted_files = await asyncio.to_thread(delete_task_files, task_id, task)
    if task is None and deleted_files == 0:
        raise HTTPException(status_code=404, detail="Task not found")

    await manager.broadcast({"event": "tasks_deleted", "data": {"task_ids": [task_id]}})
    await manager.broadcast({"event": "history_updated", "data": {"task_id": task_id}})
    return {"deleted": 1, "deleted_files": deleted_files, "task_id": task_id}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
