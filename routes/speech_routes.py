#!/usr/bin/env python3
# =================================================================
# routes/speech_routes.py  —  v3.0 (final)
#
# BARU di v3 (dari review eksternal):
#   [FIX] _copy_upload_to_temp() dipindahkan ke asyncio.to_thread —
#         sebelumnya dipanggil sync di dalam async def → membekukan event loop
#         untuk seluruh durasi upload (bisa menit untuk file 100MB + koneksi lambat)
#   [FIX] asyncio.to_thread() diganti loop.run_in_executor(dedicated_executor) —
#         asyncio.to_thread pakai default ThreadPoolExecutor Python dengan cap
#         min(32, cpu_count+4). Server 8 core = 12 thread saja, bukan "unlimited".
#         Sekarang pakai ThreadPoolExecutor dedicated MAX_TRANSCRIBE_WORKERS=50.
#   [FIX] Webhook daemon menggunakan _post_with_retry (max 2x, timeout 5s) —
#         sebelumnya fire-and-forget tanpa retry
#   [FIX] _validate_audio_file tetap sync tapi aman karena hanya baca 16 byte
#
# Dipertahankan dari v2:
#   Whisper 1x shared, pyannote 1x shared per GPU
#   job_storage dengan TTL 2 jam + auto-eviction
#   Webhook daemon thread tunggal + queue
#   Magic bytes validation, MAX_PENDING_JOBS guard
#   PDF path dikirim ke API 8010 sebagai JSON {file_path} — API yang upload ke S3
#   Retry exponential backoff untuk upload ke API 8010
# =================================================================

import os
import asyncio
import concurrent.futures
import tempfile
import requests
import time
import threading
import queue as _queue
import traceback
import uuid
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Dict, Any, Annotated
import logging
import psycopg2
from psycopg2 import pool
from urllib.parse import urlparse, unquote


from fastapi import (
    APIRouter, HTTPException, UploadFile,
    Request, Form,
)
from pydantic import BaseModel
import torch

from utils.vars import URL_SAVE_DB
from utils.pdf_builder import create_transcription_pdf
from model.speech_stt import SpeechSTT

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

router = APIRouter()

ALLOWED_AUDIO_TYPES = {
    "audio/wav", "audio/wave", "audio/x-wav",
    "audio/mpeg", "audio/mp3",
    "audio/ogg", "audio/flac",
    "audio/mp4", "audio/m4a",
    "application/octet-stream",
}
ALLOWED_AUDIO_EXTENSIONS = {
    ".wav", ".wave", ".mp3", ".ogg",
    ".flac", ".m4a", ".mp4",
}

AUDIO_MAGIC_BYTES = [
    b"RIFF",
    b"ID3",
    b"\xff\xfb",
    b"\xff\xf3",
    b"\xff\xf2",
    b"OggS",
    b"fLaC",
    b"\x00\x00\x00\x20ftyp",
    b"\x00\x00\x00\x18ftyp",
]

MAX_UPLOAD_SIZE_BYTES = int(os.getenv("MAX_UPLOAD_SIZE_MB",   "1000")) * 1024 * 1024
MAX_PENDING_JOBS      = int(os.getenv("MAX_PENDING_JOBS",      "200"))
_COPY_CHUNK_SIZE      = 1 * 1024 * 1024  # 1 MB

# =================================================================
# FIX [v3]: Dedicated ThreadPoolExecutor untuk transcription jobs
#
# asyncio.to_thread() pakai DEFAULT executor Python:
#   max_workers = min(32, os.cpu_count() + 4)
#   → Server 8 core = 12 thread SAJA
#   → 200 jobs dengan 12 thread → 188 job stuck, endpoint lain ikut macet
#
# Solusi: executor DEDICATED dengan ukuran yang kita kontrol.
# run_in_executor(dedicated_executor, fn) tidak menyentuh default pool.
# =================================================================
MAX_TRANSCRIBE_WORKERS = int(os.getenv("MAX_TRANSCRIBE_WORKERS", "50"))

_transcribe_executor = concurrent.futures.ThreadPoolExecutor(
    max_workers        = MAX_TRANSCRIBE_WORKERS,
    thread_name_prefix = "stt-transcribe",
)

logger.info(
    "Transcribe executor initialized: max_workers=%d", MAX_TRANSCRIBE_WORKERS
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


# =================================================================
# Setup Database Connection Pool
# =================================================================
try:
    # 1. Ambil URL dari environment variable
    database_url = os.getenv("DATABASE_URL")
    
    if not database_url:
        raise ValueError("DATABASE_URL tidak ditemukan di environment variables.")

    # 2. Hapus prefix SQLAlchemy ('+psycopg2') agar format URL standar
    clean_url = database_url.replace("postgresql+psycopg2://", "postgresql://")
    
    # 3. Parsing URL menjadi komponen penyusunnya
    parsed_url = urlparse(clean_url)
    
    # Pengaman jika password kosong
    db_pass = unquote(parsed_url.password) if parsed_url.password else None
    
    # 4. Masukkan hasil parsing ke dalam ThreadedConnectionPool
    db_pool = psycopg2.pool.ThreadedConnectionPool(
        minconn=1,
        maxconn=20,
        host=parsed_url.hostname,
        port=parsed_url.port,
        dbname=parsed_url.path.lstrip('/'),
        user=parsed_url.username,
        password=db_pass
    )
    logger.info("Database Connection Pool berhasil diinisialisasi dari DATABASE_URL.")

except Exception as e:
    logger.error("Gagal inisialisasi Database Pool: %s", e)
    db_pool = None

# =================================================================
# Retry helper — dipakai untuk API 8010 DAN webhook
# =================================================================
def _post_with_retry(
    url:         str,
    payload:     dict = None,
    files:       dict = None,
    data:        dict = None,
    headers:     dict = None,
    max_retries: int  = 3,
    timeout:     int  = 30,
) -> requests.Response:
    last_exc = None
    for attempt in range(max_retries):
        try:
            if files is not None:
                resp = requests.post(
                    url, files=files, data=data,
                    headers=headers, timeout=timeout,
                )
            else:
                h = {"Content-Type": "application/json"}
                if headers:
                    h.update(headers)
                resp = requests.post(url, json=payload, headers=h, timeout=timeout)
            if resp.status_code < 500:
                return resp
            logger.warning(
                "API %s HTTP %d (attempt %d/%d)",
                url, resp.status_code, attempt + 1, max_retries,
            )
        except (requests.Timeout, requests.ConnectionError) as e:
            last_exc = e
            logger.warning(
                "API %s error attempt %d/%d: %s",
                url, attempt + 1, max_retries, e,
            )

        if attempt < max_retries - 1:
            time.sleep(2 ** attempt)

    raise RuntimeError(
        "API %s tidak merespons setelah %d percobaan. Last: %s"
        % (url, max_retries, last_exc)
    )


# =================================================================
# FIX [v3]: Webhook daemon menggunakan _post_with_retry
# Sebelumnya fire-and-forget — notifikasi hilang jika client sedang down sebentar.
# Retry ringan: max 2x, timeout 5s agar daemon tidak blocking terlalu lama.
# =================================================================
_webhook_queue: _queue.Queue = _queue.Queue(maxsize=2000)


def _webhook_daemon():
    while True:
        try:
            item = _webhook_queue.get(timeout=5)
        except _queue.Empty:
            continue
        try:
            _post_with_retry(
                url         = item["url"],
                payload     = item["payload"],
                headers     = {
                    "User-Agent":   "Speech-STT-Worker/%d" % os.getpid(),
                    "Content-Type": "application/json",
                },
                max_retries = 2,   # ringan — tidak agresif
                timeout     = 5,   # singkat agar queue tidak bottleneck
            )
        except Exception as e:
            logger.error(
                "[WEBHOOK] Gagal semua retry ke %s: %s", item["url"], e
            )


_webhook_thread = threading.Thread(
    target=_webhook_daemon, name="WebhookDaemon", daemon=True,
)
_webhook_thread.start()


def send_webhook_notification(
    job_id:        str,
    status:        str,
    webhook_url:   str,
    result:        dict          = None,
    error:         str           = None,
    original_path: Optional[str] = None,
    marker_path:   Optional[str] = None,
    speaker_count: Optional[int] = None,
):
    if not webhook_url:
        return
    payload = {
        "job_id":        job_id,
        "status":        status,
        "created_at":    _now().isoformat(),
        "completed_at":  _now().isoformat(),
        "result":        result,
        "error":         error,
        "original_path": original_path,
        "marker_path":   marker_path,
        "speaker_count": speaker_count,
        "worker_pid":    os.getpid(),
    }
    try:
        _webhook_queue.put_nowait({"url": webhook_url, "payload": payload})
    except _queue.Full:
        logger.warning("[WEBHOOK] Queue penuh, drop job %s", job_id)


# =================================================================
# Job Storage dengan TTL
# =================================================================
class ThreadSafeJobStorage:
    def __init__(self, ttl_seconds: int = 7200):
        self._storage: Dict[str, Dict] = {}
        self._lock    = threading.Lock()
        self._ttl     = ttl_seconds

    def get(self, job_id: str) -> Optional[Dict]:
        with self._lock:
            return self._storage.get(job_id)

    def set(self, job_id: str, job: Dict):
        job = dict(job)
        job.setdefault("_created_at", time.time())
        with self._lock:
            self._storage[job_id] = job
            self._evict_expired_unsafe()

    def delete(self, job_id: str):
        with self._lock:
            self._storage.pop(job_id, None)

    def values(self):
        with self._lock:
            return list(self._storage.values())

    def count_by_status(self, *statuses) -> int:
        with self._lock:
            return sum(
                1 for v in self._storage.values()
                if v.get("status") in statuses
            )

    def _evict_expired_unsafe(self):
        now     = time.time()
        expired = [
            k for k, v in self._storage.items()
            if now - v.get("_created_at", now) > self._ttl
        ]
        for k in expired:
            del self._storage[k]
        if expired:
            logger.debug("Evicted %d expired jobs.", len(expired))

    def __contains__(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._storage

    def __len__(self) -> int:
        with self._lock:
            return len(self._storage)


job_storage = ThreadSafeJobStorage(ttl_seconds=7200)


# =================================================================
# Pydantic Models
# =================================================================
class JobResponse(BaseModel):
    job_id:     str
    status:     str
    message:    str
    worker_pid: Optional[int] = None


# =================================================================
# Validation & Helpers
# =================================================================
def _validate_audio_file(audio_file: UploadFile) -> None:
    """
    Validasi extension, Content-Type, dan magic bytes.
    16-byte read untuk magic bytes: ~0.0001s — aman di event loop.
    """
    ext = Path(audio_file.filename or "").suffix.lower()
    ct  = (audio_file.content_type or "").lower()

    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Ekstensi tidak didukung: '%s'. Gunakan: %s"
                   % (ext, ", ".join(sorted(ALLOWED_AUDIO_EXTENSIONS))),
        )
    if ct and ct not in ALLOWED_AUDIO_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Content-Type tidak didukung: '%s'." % ct,
        )

    try:
        header = audio_file.file.read(16)
        audio_file.file.seek(0)
        if not any(header.startswith(magic) for magic in AUDIO_MAGIC_BYTES):
            raise HTTPException(
                status_code=415,
                detail="File bukan audio valid (magic bytes tidak dikenali).",
            )
    except HTTPException:
        raise
    except Exception:
        pass  # stream tidak seekable — lanjut, ffmpeg yang akan validasi


def _copy_upload_to_temp(audio_file: UploadFile, fd: int) -> int:
    """
    Sync blocking — HARUS dipanggil via asyncio.to_thread() dari endpoint async.
    Menulis chunk-by-chunk ke fd, return total bytes ditulis.
    """
    total_written = 0
    with os.fdopen(fd, "wb") as tmp:
        while True:
            chunk = audio_file.file.read(_COPY_CHUNK_SIZE)
            if not chunk:
                break
            total_written += len(chunk)
            if total_written > MAX_UPLOAD_SIZE_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail="Ukuran file melebihi batas %d MB."
                           % (MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)),
                )
            tmp.write(chunk)
    return total_written


def _cleanup_temp_file(path: str):
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except Exception:
        pass


def get_stt_instance(request: Request) -> SpeechSTT:
    stt = getattr(request.app.state, "stt_instance", None)
    if stt is not None:
        return stt
    try:
        from server import get_worker_stt
        return get_worker_stt()
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail="STT Engine belum siap: %s" % str(e),
        )
def _get_dynamic_prompt_from_db(ticket_id: str) -> Optional[str]:
    if db_pool is None:
        return None

    conn = None
    try:
        # Pindahkan getconn ke dalam try agar aman dari PoolError
        conn = db_pool.getconn()
        if conn:
            with conn.cursor() as cursor:
                query = """
                    SELECT context, campaign
                    FROM dashboard.recording_tms_api
                    WHERE tiket_id = %s 
                      AND DATE(load_date) = CURRENT_DATE - INTERVAL '1 day'
                      AND processed_at IS NULL
                    LIMIT 1;
                """
                cursor.execute(query, (ticket_id,))
                result = cursor.fetchone()
                
                if result:
                    context_val = str(result[0] or "").lower()
                    campaign_val = str(result[1] or "").lower()
                    
                    if "cashline" in context_val or "cashline" in campaign_val:
                        logger.info("[PROMPT] Mega Cashline terdeteksi, tiket: %s", ticket_id)
                        return (
                            "Percakapan telemarketing Bank Mega menawarkan Mega Cashline. "
                            "Agen melakukan konfirmasi kesediaan waktu CH sesuai regulasi PDP. "
                            "Penawaran limit terundang dengan cicilan tenor 12, 24, dan 36 bulan. "
                            "Bunga 1,75%, 2.09%, 2,20%, dan 2,50% perbulan dari effective rate. "
                            "Biaya administrasi dan provisi 2%. "
                            "Penawaran asuransi Mega Ultima Shield dari PFI Megalife Insurance dengan premi 0,68% dari tagihan terhutang. "
                            "Agen memverifikasi data nasabah. Nomor handphone dicatat dengan format standar seperti 0812-0000-0000. "
                            "Nomor NIK KTP dicatat 16 digit angka berurutan seperti 3170000000000000. "
                            "Nomor NPWP dicatat dengan format titik dan strip, contohnya 12.345.678.9-012.000. "
                            "Alamat dicatat lengkap beserta RT, RW, Kelurahan, dan kode pos. "
                            "Alamat email ditulis menggunakan simbol titik dan @, merubah ejaan verbal 'dot' dan 'at', contohnya: nama.nasabah@gmail.com. "
                            "Penjelasan mengenai Health Declaration, pengiriman RIPLAY, dan informasi claim. "
                            "Pembayaran via Joint Or atau Virtual Account ke BCA, Mandiri, BSI, BRI, Bank Mega, Bank Mega Syariah, atau BNI. "
                            "Tanggal cetak 16 atau 25. Nasabah mengucapkan setuju."
                        )
                return None
    except Exception as e:
        logger.error("[DB ERROR] Gagal query tiket %s: %s", ticket_id, e)
        return None
    finally:
        # Kembalikan koneksi jika sebelumnya berhasil diambil
        if conn:
            db_pool.putconn(conn)

# =================================================================
# Background Job Processor
# Berjalan di dalam _transcribe_executor thread, bukan event loop.
# =================================================================
def process_and_upload_with_webhook(
    app_state,
    job_id:             str,
    temp_audio_path:    str,
    original_filename:  str,
    enable_diarization: bool,
    language:           str,
    webhook_url:        Optional[str] = None,
    original_path:      Optional[str] = None,
    marker_path:        Optional[str] = None,
):
    worker_pid = os.getpid()

    stt = getattr(app_state, "stt_instance", None)
    if stt is None:
        try:
            from server import get_worker_stt
            stt = get_worker_stt()
        except Exception:
            pass

    if stt is None:
        error_msg = "STT instance tidak ditemukan."
        logger.error("[JOB:%s] %s", job_id, error_msg)
        job_storage.set(job_id, {"status": "failed", "error_message": error_msg})
        send_webhook_notification(
            job_id, "failed", webhook_url,
            error=error_msg, original_path=original_path,
        )
        _cleanup_temp_file(temp_audio_path)
        return

    if enable_diarization and stt.pyannote_pipeline is None:
        logger.warning("[JOB:%s] pyannote tidak tersedia, lanjut tanpa diarization.", job_id)
        enable_diarization = False

    temp_pdf_path = None
    try:
        job_storage.set(job_id, {"status": "processing", "worker_pid": worker_pid})
        send_webhook_notification(
            job_id, "processing", webhook_url, original_path=original_path
        )

        logger.info(
            "[JOB:%s] Transkripsi dimulai (diarization=%s, lang=%s)",
            job_id, enable_diarization, language,
        )
        tiket_id = Path(original_filename).stem 
        dynamic_prompt = _get_dynamic_prompt_from_db(tiket_id)

        if enable_diarization:
            transcribed_text, confidence, metadata = stt.transcribe_with_diarization(
                temp_audio_path, language, initial_prompt=dynamic_prompt
            )
        else:
            transcribed_text, confidence, metadata = stt.transcribe_simple_complete(
                temp_audio_path, language, initial_prompt=dynamic_prompt
            )

        logger.info(
            "[JOB:%s] Transkripsi selesai | speaker_count=%s",
            job_id, metadata.get("speaker_count") if metadata else "N/A",
        )

        if metadata:
            job_data = job_storage.get(job_id) or {}
            job_data["speaker_count"] = metadata.get("speaker_count", 1)
            job_storage.set(job_id, job_data)

        # Buat PDF
        logger.info("[JOB:%s] Membuat PDF...", job_id)
        try:
            pdf_buffer = create_transcription_pdf(
                transcribed_text, original_filename, metadata=metadata
            )
        except Exception as pdf_err:
            logger.warning("[JOB:%s] PDF gagal (%s), retry tanpa metadata.", job_id, pdf_err)
            pdf_buffer = create_transcription_pdf(transcribed_text, original_filename)

        with tempfile.NamedTemporaryFile(
            suffix=".pdf",
            prefix="transcription_%d_" % worker_pid,
            delete=False,
        ) as tmp:
            tmp.write(pdf_buffer.getvalue())
            temp_pdf_path = tmp.name

        logger.info("[JOB:%s] PDF tersimpan: %s", job_id, temp_pdf_path)

        # Upload ke API 8010 — kirim file_path, API yang baca dan upload ke S3
        api_url = "%s%s" % (URL_SAVE_DB, Path(original_filename).stem)
        meta_payload = {
            "confidence":          confidence,
            "language":            language,
            "diarization_enabled": enable_diarization,
            "speaker_count":       metadata.get("speaker_count", 1) if metadata else 1,
            "worker_pid":          worker_pid,
        }

        logger.info("[JOB:%s] Upload ke %s | file_path=%s", job_id, api_url, temp_pdf_path)
        # API 8010 endpoint: POST /upload-pdf/{ticket_id}
        # Body: {"file_path": "/path/to/file.pdf"}  (FilePathRequest Pydantic model)
        # API 8010 yang buka file dan upload ke S3 — kita hanya kirim path-nya.
        # Tidak perlu baca binary, tidak perlu base64, tidak perlu multipart.
        resp = _post_with_retry(
            url     = api_url,
            payload = {"file_path": temp_pdf_path},
            max_retries = 3,
            timeout     = 30,
        )

        logger.info("[JOB:%s] API response: HTTP %d", job_id, resp.status_code)

        if 200 <= resp.status_code < 300:
            job_storage.set(job_id, {"status": "completed"})
            logger.info("[JOB:%s] Selesai.", job_id)
            send_webhook_notification(
                job_id, "completed", webhook_url,
                result        = {"message": "PDF uploaded"},
                original_path = original_path,
                speaker_count = metadata.get("speaker_count") if metadata else None,
            )
        else:
            error_msg = "API HTTP %d: %s" % (resp.status_code, resp.text[:400])
            logger.error("[JOB:%s] %s", job_id, error_msg)
            job_storage.set(job_id, {"status": "failed", "error_message": error_msg})
            send_webhook_notification(
                job_id, "failed", webhook_url,
                error=error_msg, original_path=original_path,
            )

    except Exception as e:
        error_msg = "Runtime Error: %s" % str(e)
        logger.error("[PID:%d] FATAL Job %s:\n%s", worker_pid, job_id, traceback.format_exc())
        job_storage.set(job_id, {"status": "failed", "error_message": error_msg})
        send_webhook_notification(
            job_id, "failed", webhook_url,
            error=error_msg, original_path=original_path,
        )

    finally:
        _cleanup_temp_file(temp_audio_path)
        if temp_pdf_path:
            _cleanup_temp_file(temp_pdf_path)


# =================================================================
# Endpoints
# =================================================================
@router.post("/speech/stt/save", response_model=JobResponse)
async def speech_to_text_save(
    request:            Request,
    audio_file:         UploadFile,
    enable_diarization: Annotated[bool, Form()] = False,
    language:           Annotated[str,  Form()] = "id",
    webhook_url:        Annotated[Optional[str], Form()] = None,
    original_path:      Annotated[Optional[str], Form()] = None,
    marker_path:        Annotated[Optional[str], Form()] = None,
):
    # Validasi extension, Content-Type, magic bytes
    _validate_audio_file(audio_file)

    worker_pid      = os.getpid()
    temp_audio_path = None

    # Guard: tolak jika server overload
    pending_count = job_storage.count_by_status("pending", "processing")
    if pending_count >= MAX_PENDING_JOBS:
        raise HTTPException(
            status_code=503,
            detail="Server overload (%d jobs aktif). Coba lagi nanti." % pending_count,
        )

    try:
        job_id = str(uuid.uuid4())
        job_storage.set(job_id, {"status": "pending", "worker_pid": worker_pid})

        fd, temp_audio_path = tempfile.mkstemp(
            suffix = Path(audio_file.filename or "audio").suffix or ".wav",
            prefix = "upload_%d_" % worker_pid,
        )

        # FIX [v3]: _copy_upload_to_temp dipanggil via asyncio.to_thread —
        # tidak membekukan event loop selama upload berlangsung.
        # Sebelumnya dipanggil sync → server beku untuk seluruh durasi upload.
        try:
            written = await asyncio.to_thread(_copy_upload_to_temp, audio_file, fd)
        except HTTPException:
            _cleanup_temp_file(temp_audio_path)
            raise
        except Exception as e:
            _cleanup_temp_file(temp_audio_path)
            raise HTTPException(500, "Gagal menyimpan upload: %s" % e)

        if written == 0:
            _cleanup_temp_file(temp_audio_path)
            raise HTTPException(400, "File kosong.")

        # FIX [v3]: run_in_executor dengan dedicated _transcribe_executor —
        # asyncio.to_thread() pakai default pool (min(32, cpu+4) → ~12 thread),
        # bukan "unlimited". Dedicated executor dengan MAX_TRANSCRIBE_WORKERS=50
        # memastikan tidak ada cap tersembunyi yang menyebabkan queue stuck.
        loop = asyncio.get_event_loop()
        asyncio.ensure_future(
            loop.run_in_executor(
                _transcribe_executor,
                process_and_upload_with_webhook,
                request.app.state,
                job_id,
                temp_audio_path,
                audio_file.filename,
                bool(enable_diarization),
                language,
                webhook_url,
                original_path,
                marker_path,
            )
        )

        return JobResponse(
            job_id     = job_id,
            status     = "accepted",
            message    = "Processing started (%d jobs aktif)" % (pending_count + 1),
            worker_pid = worker_pid,
        )

    except HTTPException:
        if webhook_url:
            send_webhook_notification(
                job_id if "job_id" in locals() else "unknown",
                "failed", webhook_url,
                original_path=original_path,
            )
        raise

    except Exception as e:
        if temp_audio_path:
            _cleanup_temp_file(temp_audio_path)
        if webhook_url:
            send_webhook_notification(
                job_id if "job_id" in locals() else "unknown",
                "failed", webhook_url,
                error=str(e), original_path=original_path,
            )
        raise HTTPException(500, "Gagal menjadwalkan job: %s" % e)

@router.get("/speech/job/{job_id}", response_model=JobResponse)
async def get_single_job_status(job_id: str):
    job = job_storage.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job tidak ditemukan")
    
    return JobResponse(
        job_id=job_id,
        status=job.get("status", "unknown"),
        message=job.get("error_message", "Status retrieved"),
        worker_pid=job.get("worker_pid")
    )

@router.get("/speech/jobs/status")
async def list_job_statuses():
    all_jobs = job_storage.values()
    by_status: Dict[str, int] = {}
    for j in all_jobs:
        s = j.get("status", "unknown")
        by_status[s] = by_status.get(s, 0) + 1

    return {
        "total_jobs_in_storage":    len(all_jobs),
        "by_status":                by_status,
        "webhook_queue_size":       _webhook_queue.qsize(),
        "max_pending_jobs":         MAX_PENDING_JOBS,
        "transcribe_executor_size": MAX_TRANSCRIBE_WORKERS,
    }
    
# @router.get("/speech/stt/status/{job_id}")
# async def get_single_job_status(job_id: str):
#     job = job_storage.get(job_id)
#     if not job:
#         raise HTTPException(status_code=404, detail="Job tidak ditemukan atau sudah kadaluarsa")
    
#     return {
#         "job_id": job_id,
#         "status": job.get("status", "unknown"),
#         "error_message": job.get("error_message")
#     }


@router.get("/speech/stt/status/{job_id}")
async def get_single_job_stt_status(job_id: str): # <--- Ubah nama fungsi ini
    job = job_storage.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job tidak ditemukan atau sudah kadaluarsa")
    
    return {
        "job_id": job_id,
        "status": job.get("status", "unknown"),
        "error_message": job.get("error_message")
    }