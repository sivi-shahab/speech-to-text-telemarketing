#!/usr/bin/env python3
# =================================================================
# server.py  —  v4.0 (multithreading)
#
# PERUBAHAN BESAR dari v3 (multiprocessing → multithreading):
#
#   DIHAPUS:
#     - WORKERS_PER_GPU, TOTAL_WORKERS, NUM_GPUS — tidak relevan
#     - MAPPING_FILE (worker_pid_mapping) — tidak ada multi-proses
#     - get_worker_id(), _assign_worker_id_from_pid(), fcntl flock
#     - _STARTUP_ATTEMPT_FILE circuit breaker (tidak perlu: 1 proses)
#     - staggered startup delay (tidak perlu: tidak ada race antar proses)
#     - multiprocessing import — tidak dipakai sama sekali
#     - _cached_worker_id — konsep worker ID tidak relevan
#
#   DIGANTI:
#     - 1 proses uvicorn/gunicorn dengan 1 worker
#     - Konkurensi ditangani oleh asyncio event loop + ThreadPoolExecutor
#     - Model Whisper dan pyannote dimuat SEKALI, di-share via _SHARED_MODELS
#       antar semua thread dalam proses yang sama (in-process sharing benar)
#     - Thread safety dijamin oleh _GPU_TRANSCRIBE_LOCKS & _PYANNOTE_SEMAPHORES
#       yang sudah ada di speech_stt.py
#
# MENGAPA 1 PROSES CUKUP:
#   - asyncio event loop mampu handle ribuan koneksi concurrent (non-blocking I/O)
#   - Transcription berjalan di ThreadPoolExecutor (MAX_TRANSCRIBE_WORKERS=50)
#     di dalam SATU proses → semua thread share 1 instance model
#   - Gunicorn multi-worker = setiap worker load model sendiri → OOM
#     (model 6.5GB × 3 worker = 19.5GB VRAM — crash di luar GPU kecil)
#
# DEPLOYMENT:
#   Gunakan: gunicorn server:app -k uvicorn.workers.UvicornWorker -w 1
#   ATAU:    uvicorn server:app --workers 1
#   BUKAN:   gunicorn server:app -w 4  ← ini yang menyebabkan OOM
# =================================================================

import os
import sys
import json
from dotenv import load_dotenv
load_dotenv()

os.environ["TMPDIR"] = os.getenv("TMPDIR", "/data/tmp")
import tempfile
tempfile.tempdir = os.environ["TMPDIR"]

# =================================================================
# CUDA isolation — set SEBELUM import torch
# Setiap server instance (port 8000/8001) dijalankan sebagai proses
# terpisah dengan ASSIGNED_GPU yang berbeda di env/supervisor config.
# =================================================================
ASSIGNED_GPU = int(os.getenv("ASSIGNED_GPU", "0"))
os.environ["CUDA_VISIBLE_DEVICES"] = str(ASSIGNED_GPU)

# =================================================================
# Cache paths
# =================================================================
os.environ["HF_HOME"]               = "/data/.cache/huggingface"
os.environ["HUGGINGFACE_HUB_CACHE"] = "/data/.cache/huggingface/hub"
os.environ["TRANSFORMERS_CACHE"]    = "/data/.cache/huggingface/transformers"
os.environ["TORCH_HOME"]            = "/data/.cache/torch"

# =================================================================
# Imports
# =================================================================
import asyncio
import time
import logging
import threading
from contextlib import asynccontextmanager

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from routes import speech_routes
from utils.vars import PORT, MAX_FILE_SIZE, MODEL_WHISPER

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("server")

# =================================================================
# Konstanta — disederhanakan
# GPU logical index selalu 0 karena CUDA_VISIBLE_DEVICES isolation
# =================================================================
LOGICAL_GPU_INDEX          = 0
ESTIMATED_MODEL_MEMORY_GB  = float(os.getenv("ESTIMATED_MODEL_MEMORY_GB", "4.0"))
DEPLOYMENT_MODE            = os.getenv("DEPLOYMENT_MODE", "dev").lower()

logger.info(
    "Server v4.0 | ASSIGNED_GPU=%d | CUDA_VISIBLE_DEVICES='%s' | PORT=%d",
    ASSIGNED_GPU, os.environ["CUDA_VISIBLE_DEVICES"], PORT,
)

# =================================================================
# Singleton STT — 1 instance per proses, di-share semua thread
# Thread safety ditangani di dalam speech_stt.py via:
#   - _GPU_TRANSCRIBE_LOCKS  : serialisasi BatchedInferencePipeline
#   - _PYANNOTE_SEMAPHORES   : max 2 diarization concurrent
# =================================================================
_stt_instance: "SpeechSTT | None" = None
_stt_lock     = threading.Lock()


def get_stt() -> "SpeechSTT":
    """
    Return singleton SpeechSTT untuk proses ini.
    Thread-safe via double-checked locking.
    Semua thread dalam proses share instance yang sama —
    model Whisper dan pyannote hanya dimuat sekali ke VRAM.
    """
    global _stt_instance
    if _stt_instance is not None:
        return _stt_instance

    with _stt_lock:
        if _stt_instance is not None:
            return _stt_instance

        pid = os.getpid()

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(LOGICAL_GPU_INDEX)
            vram_gb  = (
                torch.cuda.get_device_properties(LOGICAL_GPU_INDEX).total_memory
                / 1024 ** 3
            )
            logger.info(
                "[PID:%d] GPU %d (logical:0): %s | %.1f GB VRAM",
                pid, ASSIGNED_GPU, gpu_name, vram_gb,
            )
        else:
            logger.warning("[PID:%d] CUDA tidak tersedia — CPU mode.", pid)

        from model.speech_stt import SpeechSTT

        logger.info("[PID:%d] Loading Whisper + pyannote (sekali untuk semua thread)...", pid)

        instance = SpeechSTT(
            model_name    = MODEL_WHISPER,
            max_file_size = MAX_FILE_SIZE,
            worker_id     = 0,           # selalu 0 — 1 instance per proses
            gpu_id        = LOGICAL_GPU_INDEX,
        )
        instance.load_model()

        _stt_instance = instance

        logger.info(
            "[PID:%d] STT ready — Whisper: shared | pyannote: %s | GPU: %d (physical: %d)",
            pid,
            "OK" if instance.nemo_available else "disabled (set HF_TOKEN)",
            LOGICAL_GPU_INDEX,
            ASSIGNED_GPU,
        )

    return _stt_instance


# =================================================================
# Lifespan — load model saat startup, close saat shutdown
# =================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _stt_instance

    pid = os.getpid()
    logger.info("STARTUP | PID:%d | GPU:%d (physical)", pid, ASSIGNED_GPU)

    try:
        stt = get_stt()
        app.state.stt_instance = stt
        logger.info("STT instance bound to app.state | PID:%d", pid)
    except Exception as e:
        logger.critical(
            "GAGAL load model: %s\n"
            "Pastikan:\n"
            "  1. CUDA tersedia dan GPU tidak OOM\n"
            "  2. Model sudah di-download ke WHISPER_CACHE_DIR\n"
            "  3. HF_TOKEN di-set di .env jika ingin pyannote\n"
            "Aplikasi tidak bisa berjalan tanpa model.",
            e, exc_info=True,
        )
        raise

    yield

    # Shutdown
    if hasattr(app.state, "stt_instance"):
        app.state.stt_instance.close()
    _stt_instance = None
    logger.info("SHUTDOWN complete | PID:%d", pid)


# =================================================================
# FastAPI App
# =================================================================
app = FastAPI(
    title       = "Speech STT API — GPU %d" % ASSIGNED_GPU,
    version     = "4.0.0",
    description = (
        "STT Server | GPU %d | 1 proses + ThreadPoolExecutor | "
        "Whisper + pyannote shared in-process"
        % ASSIGNED_GPU
    ),
    lifespan = lifespan,
)

# =================================================================
# CORS
# =================================================================
CORS_ORIGINS  = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",")]
_has_wildcard = "*" in CORS_ORIGINS

if _has_wildcard and DEPLOYMENT_MODE == "prod":
    logger.critical(
        "CORS_ORIGINS='*' tidak diizinkan di production. "
        "Set CORS_ORIGINS ke domain spesifik di .env"
    )
    sys.exit(1)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = CORS_ORIGINS,
    allow_credentials = not _has_wildcard,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

if _has_wildcard:
    logger.warning("CORS wildcard aktif — hanya untuk development.")


# =================================================================
# Dependency — dipakai oleh speech_routes
# =================================================================
def get_stt_instance(request: Request) -> "SpeechSTT":
    """
    FastAPI dependency: return STT instance dari app.state.
    Fallback ke singleton get_stt() jika state belum di-set
    (edge case: request datang sebelum lifespan selesai).
    """
    stt = getattr(request.app.state, "stt_instance", None)
    if stt is not None:
        return stt
    return get_stt()


# =================================================================
# Route Registration
# =================================================================
app.include_router(
    speech_routes.router,
    prefix = "/api/v1",
    tags   = ["speech"],
)


# =================================================================
# Shared model import untuk status endpoints
# =================================================================
try:
    from model.speech_stt import (
        _SHARED_MODELS,
        _SHARED_MODELS_LOCK,
        _SHARED_PYANNOTE,
    )
except ImportError:
    _SHARED_MODELS      = {}
    _SHARED_MODELS_LOCK = threading.Lock()
    _SHARED_PYANNOTE    = {}


def _get_model_snapshot() -> dict:
    """Ambil snapshot _SHARED_MODELS dengan lock — aman dari race condition read."""
    with _SHARED_MODELS_LOCK:
        data = _SHARED_MODELS.get(LOGICAL_GPU_INDEX)
        return dict(data) if data else {}


# =================================================================
# Health Check
# =================================================================
@app.get("/health")
async def health():
    gpu_info = {}

    if torch.cuda.is_available():
        gid      = LOGICAL_GPU_INDEX
        gpu_info = {
            "physical_gpu":        ASSIGNED_GPU,
            "logical_gpu":         LOGICAL_GPU_INDEX,
            "gpu_name":            torch.cuda.get_device_name(gid),
            "memory_allocated_gb": round(torch.cuda.memory_allocated(gid) / 1024**3, 3),
            "memory_reserved_gb":  round(torch.cuda.memory_reserved(gid)  / 1024**3, 3),
            "memory_total_gb":     round(
                torch.cuda.get_device_properties(gid).total_memory / 1024**3, 3
            ),
        }

    stt = _stt_instance
    pyannote_ok = stt.pyannote_pipeline is not None if stt else False

    return {
        "status":             "healthy",
        "pid":                os.getpid(),
        "assigned_gpu":       ASSIGNED_GPU,
        "port":               PORT,
        "model_loaded":       stt is not None,
        "diarization_engine": "pyannote",
        "pyannote_available": pyannote_ok,
        "concurrency_model":  "1-process + ThreadPoolExecutor",
        "gpu_info":           gpu_info,
    }


# =================================================================
# Queue / Executor Status
# =================================================================
@app.get("/api/v1/queue/status")
async def get_queue_status():
    gpu_info = {}
    if torch.cuda.is_available():
        gid      = LOGICAL_GPU_INDEX
        gpu_info = {
            "physical_gpu_id": ASSIGNED_GPU,
            "logical_gpu_id":  LOGICAL_GPU_INDEX,
            "gpu_name":        torch.cuda.get_device_name(gid),
            "vram_allocated":  "%.2fGB" % (torch.cuda.memory_allocated(gid) / 1024**3),
            "vram_total":      "%.2fGB" % (
                torch.cuda.get_device_properties(gid).total_memory / 1024**3
            ),
        }

    shared = _get_model_snapshot()
    pyannote_ok = _SHARED_PYANNOTE.get(LOGICAL_GPU_INDEX) is not None

    model_status = {
        **gpu_info,
        "whisper_loaded":        bool(shared),
        "pyannote_loaded":       pyannote_ok,
        "pyannote_shared":       True,
        "model_sharing":         "in-process (all threads share 1 instance)",
    } if shared else {**gpu_info, "status": "NOT_INITIALIZED"}

    # Job queue stats
    from routes.speech_routes import job_storage, _webhook_queue, _transcribe_executor
    job_stats = {
        "total":     len(job_storage),
        "by_status": {},
        "webhook_q": _webhook_queue.qsize(),
        "executor_max_workers": _transcribe_executor._max_workers,
    }
    for j in job_storage.values():
        s = j.get("status", "unknown")
        job_stats["by_status"][s] = job_stats["by_status"].get(s, 0) + 1

    return {
        "timestamp":       time.time(),
        "server_port":     PORT,
        "assigned_gpu":    ASSIGNED_GPU,
        "model_status":    model_status,
        "job_queue":       job_stats,
        "architecture":    "1 process + asyncio + ThreadPoolExecutor (no multiprocessing)",
    }


# =================================================================
# GPU Memory
# =================================================================
@app.get("/gpu/memory")
async def gpu_memory_status():
    if not torch.cuda.is_available():
        return {"error": "CUDA not available"}

    gid       = LOGICAL_GPU_INDEX
    allocated = torch.cuda.memory_allocated(gid) / 1024**3
    reserved  = torch.cuda.memory_reserved(gid)  / 1024**3
    total     = torch.cuda.get_device_properties(gid).total_memory / 1024**3
    shared    = _get_model_snapshot()

    return {
        "timestamp":       time.time(),
        "physical_gpu_id": ASSIGNED_GPU,
        "logical_gpu_id":  LOGICAL_GPU_INDEX,
        "total_gb":        round(total,     3),
        "allocated_gb":    round(allocated, 3),
        "reserved_gb":     round(reserved,  3),
        "free_gb":         round(max(0.0, total - allocated), 3),
        "utilization_pct": round((allocated / total) * 100 if total else 0, 2),
        "model_breakdown": {
            "whisper_gb":    ESTIMATED_MODEL_MEMORY_GB,
            "pyannote_gb":   2.5,
            "working_gb":    round(max(0.0, allocated - ESTIMATED_MODEL_MEMORY_GB - 2.5), 3),
        },
        "vs_multiprocessing": {
            "this_setup_gb":     round(allocated, 2),
            "3_workers_would":   round(allocated * 3, 2),
            "vram_saved_gb":     round(allocated * 2, 2),
        },
    }


# =================================================================
# Webhook Callback
# =================================================================
def _is_success_status(v) -> bool:
    if isinstance(v, bool):
        return v is True
    if isinstance(v, str):
        return v.lower() in {"completed", "succeeded", "success", "ok", "done"}
    return False


@app.post("/speech/webhook/callback")
async def webhook_callback(request: Request):
    from pathlib import Path
    payload = {}
    content_type = request.headers.get("content-type", "")
    
    try:
        # Cek apakah yang datang adalah Form-Data (seperti error sebelumnya)
        if "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
            form_data = await request.form()
            metadata_str = form_data.get("metadata")
            
            if metadata_str:
                payload = json.loads(metadata_str) # Ubah string form menjadi JSON
            else:
                logger.error("[WEBHOOK] Form-data diterima, tapi field 'metadata' kosong.")
                return {"status": "error", "message": "missing metadata field"}
                
        # Jika bukan Form-Data, asumsikan itu JSON murni
        else:
            payload = await request.json()

    except json.JSONDecodeError as e:
        logger.error("[WEBHOOK] Gagal parsing string metadata menjadi JSON: %s", e)
        return {"status": "error", "message": "invalid metadata json string"}
    except Exception as e:
        logger.error("[WEBHOOK] Invalid JSON/Request: %s", e)
        return {"status": "error", "message": "invalid request format"}

    # try:
    #     payload = await request.json()
    # except Exception as e:
    #     logger.error("[WEBHOOK] Invalid JSON: %s", e)
    #     return {"status": "error", "message": "invalid json"}

    job_id        = payload.get("job_id")
    status        = payload.get("status")
    error         = payload.get("error")
    worker_pid    = payload.get("worker_pid")
    speaker_count = payload.get("speaker_count")
    original_path = (
        payload.get("original_path")
        or payload.get("file_path")
        or request.query_params.get("original_path")
    )

    logger.info(
        "[WEBHOOK] job=%s status=%s pid=%s gpu=%d speakers=%s",
        job_id, status, worker_pid, ASSIGNED_GPU, speaker_count,
    )

    if _is_success_status(status):
        if original_path:
            src = Path(original_path)
            try:
                if src.exists():
                    await asyncio.to_thread(os.remove, src)
                    logger.info("[WEBHOOK] Deleted audio: %s", src)
            except Exception as e:
                logger.error("[WEBHOOK] Delete failed %s: %s", src, e)

            for marker in [
                Path("%s.queued" % src),
                src.with_suffix(src.suffix + ".queued"),
            ]:
                try:
                    if marker.exists():
                        await asyncio.to_thread(os.remove, marker)
                        logger.info("[WEBHOOK] Deleted marker: %s", marker)
                        break
                except Exception as e:
                    logger.error("[WEBHOOK] Marker delete failed %s: %s", marker, e)
        else:
            logger.warning(
                "[WEBHOOK] Job completed tapi original_path kosong. job_id=%s", job_id
            )
    else:
        readable_error = (
            error
            if (error and str(error).strip().lower() not in ("", "none"))
            else "Unknown error — periksa log (PID: %s)" % worker_pid
        )
        logger.error(
            "[WEBHOOK] Job Failed: job_id=%s | pid=%s | error=%s",
            job_id, worker_pid, readable_error,
        )

    return {"status": "received", "job_id": job_id}


# =================================================================
# Entry Point — DEV only
# Production: gunicorn server:app -k uvicorn.workers.UvicornWorker -w 1
# =================================================================
if __name__ == "__main__":
    print("\n%s" % ("=" * 65))
    print("  STT SERVER v4.0 — GPU %d | PORT %d" % (ASSIGNED_GPU, PORT))
    print("=" * 65)
    print("  Architecture  : 1 process + asyncio + ThreadPoolExecutor")
    print("  Physical GPU  : %d" % ASSIGNED_GPU)
    print("  Logical GPU   : 0 (via CUDA_VISIBLE_DEVICES)")
    print("  Model         : %s (loaded once, shared all threads)" % MODEL_WHISPER)
    print("  Mode          : %s" % DEPLOYMENT_MODE)
    print()
    print("  DEPLOYMENT COMMANDS:")
    print("    Dev  : python server.py")
    print("    Prod : gunicorn server:app \\")
    print("             -k uvicorn.workers.UvicornWorker \\")
    print("             -w 1 \\")
    print("             --bind 0.0.0.0:%d" % PORT)
    print()
    print("  WARNING: Jangan gunakan -w > 1 — setiap worker process")
    print("           akan load model sendiri → OOM!")
    print("=" * 65)

    if DEPLOYMENT_MODE != "dev":
        print("\nGunakan Gunicorn untuk production.\n")
        sys.exit(1)

    uvicorn.run(
        "server:app",
        host               = "0.0.0.0",
        port               = PORT,
        workers            = 1,     # HARUS 1 — jangan ubah
        log_level          = "info",
        timeout_keep_alive = 300,
        limit_concurrency  = 500,
        backlog            = 2048,
    )