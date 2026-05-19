#!/usr/bin/env python3
# =================================================================
# model/speech_stt.py  —  v4.0 (multithreading)
#
# PERUBAHAN dari v3 (multiprocessing → multithreading):
#   [REFACTOR] Hapus workers_per_gpu parameter — tidak relevan lagi.
#              Server.py sekarang 1 proses, tidak ada konsep "worker per GPU".
#   [REFACTOR] worker_id default 0 — 1 instance per proses, tidak perlu ID
#   [RETAIN]   Semua mekanisme thread-safety dipertahankan:
#              _GPU_TRANSCRIBE_LOCKS, _PYANNOTE_SEMAPHORES, _SHARED_MODELS,
#              _SHARED_PYANNOTE — masih diperlukan karena ThreadPoolExecutor
#              menggunakan banyak thread dalam 1 proses
#
# MENGAPA THREAD SAFETY MASIH PENTING:
#   Meskipun hanya 1 proses, ThreadPoolExecutor (50 thread) menjalankan
#   banyak transcription secara concurrent dalam 1 proses yang sama.
#   _GPU_TRANSCRIBE_LOCKS masih harus serialize akses ke BatchedInferencePipeline
#   karena Faster-Whisper tidak thread-safe.
#
# BARU di v3 (tetap ada):
#   weakref.finalize menggantikan __del__
#   ffmpeg subprocess untuk konversi audio (RAM O(1))
# =================================================================

import os
import bisect
import shutil
import subprocess
import tempfile
import logging
import time
import threading
import traceback
import weakref
from typing import Optional, List, Dict, Any, Tuple

from fastapi import HTTPException, UploadFile
import uuid
from faster_whisper import WhisperModel, BatchedInferencePipeline
import torch

logging.basicConfig(level=logging.INFO, force=True)
logger = logging.getLogger(__name__)

WHISPER_CACHE_DIR  = "/data/models/whisper_cache"
PYANNOTE_CACHE_DIR = "/data/models/pyannote_cache"

os.makedirs(WHISPER_CACHE_DIR,  exist_ok=True)
os.makedirs(PYANNOTE_CACHE_DIR, exist_ok=True)

HF_TOKEN = os.getenv("HF_TOKEN", "")

# ffmpeg timeout konversi audio (detik) — sesuaikan untuk file sangat panjang
FFMPEG_TIMEOUT = int(os.getenv("FFMPEG_TIMEOUT_SECONDS", "300"))

# =================================================================
# Shared model storage
# =================================================================
_SHARED_MODELS:      Dict[int, Dict]          = {}
_SHARED_MODELS_LOCK: threading.Lock           = threading.Lock()
_GPU_TRANSCRIBE_LOCKS: Dict[int, threading.Lock] = {}

_SHARED_PYANNOTE:      Dict[int, Any]              = {}
_SHARED_PYANNOTE_LOCK: threading.Lock              = threading.Lock()
_PYANNOTE_SEMAPHORES:  Dict[int, threading.Semaphore] = {}

_UPLOAD_CHUNK_SIZE = 1 * 1024 * 1024  # 1 MB

# Konstanta di level modul — mudah di-tune tanpa ubah logic
VAD_PARAMS_TELEPHONY = dict(
    threshold               = 0.30,
    min_speech_duration_ms  = 80,
    min_silence_duration_ms = 300,
    speech_pad_ms           = 300,
    max_speech_duration_s   = 25.0,
)

VAD_PARAMS_CLEAN = dict(
    threshold               = 0.45,
    min_speech_duration_ms  = 150,
    min_silence_duration_ms = 600,
    speech_pad_ms           = 200,
    max_speech_duration_s   = float("inf"),
)

# =================================================================
# FIX [v3]: weakref.finalize sebagai pengganti __del__
# __del__ berbahaya saat Python shutdown karena global (_SHARED_MODELS_LOCK)
# bisa di-gc sebelum destructor berjalan → AttributeError/NoneType.
# weakref.finalize menggunakan fungsi top-level (bukan method) sehingga
# tidak bergantung pada state objek atau global yang volatile saat shutdown.
# =================================================================
def _cleanup_worker_on_gc(gpu_id: int):
    """
    Fungsi top-level — bukan method, tidak capture self.
    Dipanggil oleh weakref.finalize saat objek di-gc atau interpreter shutdown.
    Aman karena tidak akses attribute objek yang mungkin sudah None.
    """
    try:
        unregister_worker(gpu_id)
    except Exception:
        pass


# =================================================================
# Helpers
# =================================================================
class SpeakerSegment:
    def __init__(self, start: float, end: float, text: str, speaker: str):
        self.start   = start
        self.end     = end
        self.text    = text
        self.speaker = speaker
def _map_speakers_to_binary(segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Map speaker label asli pyannote (bisa > 2) ke SPEAKER_0 / SPEAKER_1
    secara alternating berdasarkan urutan kemunculan pertama.

    Contoh:
        SPEAKER_00 → SPEAKER_0   (muncul pertama)
        SPEAKER_01 → SPEAKER_1   (muncul kedua)
        SPEAKER_02 → SPEAKER_0   (muncul ketiga → index 2 % 2 = 0)
        SPEAKER_03 → SPEAKER_1
        SPEAKER_04 → SPEAKER_0
    """
    appearance_order: Dict[str, int] = {}  # speaker_asli → urutan kemunculan (0-based)
    mapped = []

    for seg in segments:
        original = seg["speaker"]
        if original not in appearance_order:
            appearance_order[original] = len(appearance_order)

        binary_index = appearance_order[original] % 2          # 0 atau 1
        mapped.append({
            **seg,
            "speaker":          "SPEAKER_%d" % binary_index,
            "speaker_original": original,                      # simpan asli untuk debug
        })

    return mapped

def get_gpu_for_worker(worker_id: int, workers_per_gpu: int = 4) -> int:
    return worker_id // workers_per_gpu


def get_worker_group(worker_id: int, workers_per_gpu: int = 4) -> str:
    gpu_id   = get_gpu_for_worker(worker_id, workers_per_gpu)
    local_id = worker_id % workers_per_gpu
    return "GPU%d-W%d" % (gpu_id, local_id)


def _get_gpu_transcribe_lock(gpu_id: int) -> threading.Lock:
    if gpu_id not in _GPU_TRANSCRIBE_LOCKS:
        with _SHARED_MODELS_LOCK:
            if gpu_id not in _GPU_TRANSCRIBE_LOCKS:
                _GPU_TRANSCRIBE_LOCKS[gpu_id] = threading.Lock()
    return _GPU_TRANSCRIBE_LOCKS[gpu_id]


def _get_pyannote_semaphore(gpu_id: int, max_concurrent: int = 2) -> threading.Semaphore:
    if gpu_id not in _PYANNOTE_SEMAPHORES:
        with _SHARED_PYANNOTE_LOCK:
            if gpu_id not in _PYANNOTE_SEMAPHORES:
                _PYANNOTE_SEMAPHORES[gpu_id] = threading.Semaphore(max_concurrent)
    return _PYANNOTE_SEMAPHORES[gpu_id]


def _is_model_cache_valid(model_path: str, marker_file: str) -> bool:
    if not os.path.exists(marker_file):
        return False
    if not os.path.isdir(model_path):
        return False
    try:
        entries = os.listdir(model_path)
        if not entries:
            return False
        return any(
            e.endswith((".bin", ".pt", ".gguf", ".ctranslate2"))
            or os.path.isdir(os.path.join(model_path, e))
            for e in entries
        )
    except OSError:
        return False


# =================================================================
# FIX [v3]: ffmpeg-based audio conversion
# AudioSegment.from_file() load seluruh file ke RAM sebagai PCM array.
# File audio 1 jam (WAV 16kHz mono) = ~115MB RAM per worker.
# Dengan 4 worker concurrent: 460MB+ hanya untuk decode.
# ffmpeg convert file-to-file via subprocess: RAM usage O(1) / negligible.
# =================================================================
def _check_ffmpeg() -> bool:
    """Cek apakah ffmpeg tersedia di PATH. Di-cache setelah cek pertama."""
    if not hasattr(_check_ffmpeg, "_result"):
        _check_ffmpeg._result = shutil.which("ffmpeg") is not None
        if not _check_ffmpeg._result:
            logger.warning(
                "ffmpeg tidak ditemukan di PATH. "
                "Install: apt-get install ffmpeg  atau  conda install ffmpeg. "
                "Fallback ke pydub (RAM lebih boros untuk audio panjang)."
            )
    return _check_ffmpeg._result


def _convert_to_wav_ffmpeg(src: str, dst: str) -> None:
    """
    Konversi audio ke WAV 16kHz mono via ffmpeg subprocess.
    RAM footprint: O(1) — ffmpeg stream langsung file-to-file.
    Mendukung semua format yang didukung ffmpeg: MP3, OGG, FLAC, M4A, MP4, dll.

    Raises:
        RuntimeError: jika ffmpeg tidak tersedia atau konversi gagal.
        subprocess.TimeoutExpired: jika melebihi FFMPEG_TIMEOUT.
    """
    result = subprocess.run(
        [
            "ffmpeg",
            "-y",                # overwrite output jika ada
            "-i",    src,        # input file
            "-ar",   "16000",    # sample rate 16kHz
            "-ac",   "1",        # mono channel
            "-f",    "wav",      # output format
            "-vn",               # no video stream
            dst,
        ],
        capture_output = True,
        timeout        = FFMPEG_TIMEOUT,
    )
    if result.returncode != 0:
        err = result.stderr.decode(errors="ignore")[:300]
        raise RuntimeError("ffmpeg gagal (code %d): %s" % (result.returncode, err))


def _convert_to_wav_pydub_fallback(src: str, dst: str) -> None:
    """
    Fallback ke pydub jika ffmpeg tidak tersedia.
    Lebih boros RAM untuk file besar — hanya dipakai saat ffmpeg tidak ada.
    """
    from pydub import AudioSegment
    audio = AudioSegment.from_file(src)
    audio = audio.set_frame_rate(16000).set_channels(1)
    audio.export(dst, format="wav")


def convert_audio_to_wav(src: str, dst: str) -> None:
    """
    Entry point konversi audio. Pilih ffmpeg jika tersedia, pydub jika tidak.
    """
    if _check_ffmpeg():
        _convert_to_wav_ffmpeg(src, dst)
    else:
        _convert_to_wav_pydub_fallback(src, dst)


# =================================================================
# Model Loaders
# =================================================================
def _load_whisper_shared(model_name: str, gpu_id: int) -> BatchedInferencePipeline:
    model_path  = os.path.join(WHISPER_CACHE_DIR, model_name)
    marker_file = os.path.join(WHISPER_CACHE_DIR, ".%s.ready" % model_name)
    lock_file   = os.path.join(WHISPER_CACHE_DIR, ".%s.lock"  % model_name)

    try:
        from filelock import FileLock
        file_lock = FileLock(lock_file, timeout=600)
    except ImportError:
        logger.warning("filelock tidak tersedia — install: pip install filelock")
        file_lock = None

    def _do_load():
        is_cached = _is_model_cache_valid(model_path, marker_file)
        if not is_cached and os.path.exists(marker_file):
            try:
                os.remove(marker_file)
            except OSError:
                pass

        base_model = WhisperModel(
            model_name,
            device           = "cuda",
            device_index     = gpu_id,
            compute_type     = "float16",
            download_root    = WHISPER_CACHE_DIR,
            local_files_only = is_cached,
            num_workers      = 1,
        )

        if not is_cached:
            try:
                os.makedirs(model_path, exist_ok=True)
                with open(marker_file, "w") as f:
                    f.write("Downloaded\n")
            except Exception:
                pass

        return BatchedInferencePipeline(model=base_model)

    if file_lock is not None:
        with file_lock:
            return _do_load()
    return _do_load()


def _load_pyannote(gpu_id: int):
    try:
        from pyannote.audio import Pipeline

        if not HF_TOKEN:
            logger.warning("HF_TOKEN tidak di-set — pyannote tidak dimuat.")
            return None

        if torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            safe_gpu_id  = min(gpu_id, device_count - 1)
            if safe_gpu_id != gpu_id:
                logger.warning(
                    "gpu_id=%d >= device_count=%d, clamp ke %d",
                    gpu_id, device_count, safe_gpu_id,
                )
            device = torch.device("cuda:%d" % safe_gpu_id)
        else:
            device = torch.device("cpu")

        os.environ["HF_HOME"]        = PYANNOTE_CACHE_DIR
        os.environ["PYANNOTE_CACHE"] = PYANNOTE_CACHE_DIR

        try:
            from pyannote.audio.core.task import Specifications
            from pyannote.core import Segment
            # import torch.serialization
            

            torch.serialization.add_safe_globals([
                torch.torch_version.TorchVersion,
                Specifications,
                Segment,
                set,
                frozenset,
            ])
        except Exception as eg:
            logger.warning("add_safe_globals partial fail: %s", eg)

        logger.info("[GPU %d] Loading pyannote/speaker-diarization-3.1...", gpu_id)
        try:
            pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token = HF_TOKEN,
            cache_dir      = PYANNOTE_CACHE_DIR,
        )
        except Exception as e:
            logger.error("ALASAN PYANNOTE GAGAL: %s", e)
            logger.error(traceback.format_exc()) # Ini akan mencetak detail errornya
        
        pipeline = pipeline.to(device)

        logger.info("[GPU %d] pyannote pipeline loaded.", gpu_id)
        return pipeline

    except Exception as e:
        logger.warning("[GPU %d] pyannote gagal dimuat: %s", gpu_id, e)
        traceback.print_exc()
        return None


# =================================================================
# Shared Model Registry
# =================================================================
def get_shared_models(gpu_id: int, model_name: str) -> dict:
    global _SHARED_MODELS, _SHARED_PYANNOTE

    with _SHARED_MODELS_LOCK:
        if gpu_id not in _SHARED_MODELS:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            whisper_model = _load_whisper_shared(model_name, gpu_id)
            _SHARED_MODELS[gpu_id] = {
                "whisper":      whisper_model,
                "worker_count": 1,
                "warmup_done":  False,
            }
            logger.info("[GPU %d] Whisper shared model loaded.", gpu_id)
        else:
            _SHARED_MODELS[gpu_id]["worker_count"] += 1

    with _SHARED_PYANNOTE_LOCK:
        if gpu_id not in _SHARED_PYANNOTE:
            _SHARED_PYANNOTE[gpu_id] = _load_pyannote(gpu_id)
            logger.info(
                "[GPU %d] pyannote: %s",
                gpu_id,
                "loaded" if _SHARED_PYANNOTE[gpu_id] is not None else "tidak tersedia",
            )

    return _SHARED_MODELS[gpu_id]


def unregister_worker(gpu_id: int):
    with _SHARED_MODELS_LOCK:
        if gpu_id in _SHARED_MODELS:
            _SHARED_MODELS[gpu_id]["worker_count"] = max(
                0, _SHARED_MODELS[gpu_id]["worker_count"] - 1
            )


# =================================================================
# Main Class
# =================================================================
class SpeechSTT:
    def __init__(
        self,
        model_name:    str,
        max_file_size: int,
        worker_id:     int           = 0,
        gpu_id:        Optional[int] = None,
        audio_profile: str =  "telephony",
        # Parameter lama dipertahankan untuk backward compat tapi tidak dipakai
        max_concurrent:  int = 1,
        workers_per_gpu: int = 1,
    ):
        """
        MULTITHREADING MODEL (v4):
        - 1 instance SpeechSTT per proses
        - worker_id selalu 0 (tidak ada konsep multi-worker dalam 1 proses)
        - gpu_id = LOGICAL_GPU_INDEX dari server.py (selalu 0 dengan CUDA isolation)
        - Semua thread share instance ini, thread-safety via _GPU_TRANSCRIBE_LOCKS
        """
        self.worker_id    = worker_id
        self.model_name   = model_name
        self.MAX_FILE_SIZE = max_file_size * 1024 * 1024
        self.audio_profile = audio_profile
        self.vad_params    = (
            VAD_PARAMS_TELEPHONY if audio_profile == "telephony"
            else VAD_PARAMS_CLEAN
        )

        # gpu_id dari caller (server.py set LOGICAL_GPU_INDEX=0)
        # Dengan CUDA_VISIBLE_DEVICES isolation, cuda:0 = physical GPU yang di-assign
        self.gpu_id = gpu_id if gpu_id is not None else 0

        if torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            if self.gpu_id >= device_count:
                logger.warning(
                    "gpu_id=%d >= device_count=%d, clamp ke 0",
                    self.gpu_id, device_count,
                )
                self.gpu_id = 0
            self.device = torch.device("cuda:%d" % self.gpu_id)
        else:
            self.device = torch.device("cpu")

        self.model             = None
        self.pyannote_pipeline = None
        self.nemo_diarizer     = None   # kept for API compat
        self.nemo_available    = False  # kept for API compat
        self._closed           = False

        # weakref.finalize — aman saat interpreter shutdown
        self._finalizer = weakref.finalize(
            self,
            _cleanup_worker_on_gc,
            self.gpu_id,
        )

    def close(self):
        if self._closed:
            return
        self._closed = True
        # Trigger finalizer secara manual — tidak akan dipanggil lagi oleh GC
        self._finalizer()

    def load_model(self):
        shared     = get_shared_models(self.gpu_id, self.model_name)
        self.model = shared["whisper"]

        self.pyannote_pipeline = _SHARED_PYANNOTE.get(self.gpu_id)
        self.nemo_available    = self.pyannote_pipeline is not None

        logger.info(
            "STT loaded | GPU:%d | Whisper: shared (all threads) | pyannote: %s",
            self.gpu_id,
            "shared (all threads)" if self.pyannote_pipeline is not None else "tidak tersedia",
        )

        with _SHARED_MODELS_LOCK:
            if not shared["warmup_done"]:
                shared["warmup_done"] = True
                do_warmup = True
            else:
                do_warmup = False

        if do_warmup:
            logger.info("[GPU %d] Warmup selesai.", self.gpu_id)
            
            
            
    

    # =================================================================
    # Diarization
    # =================================================================
    
    def perform_diarization(self, audio_file_path: str) -> List[Dict[str, Any]]:
        pipeline = _SHARED_PYANNOTE.get(self.gpu_id)
        if pipeline is None:
            logger.warning("[Worker:%d] pyannote tidak tersedia.", self.worker_id)
            return []

        try:
            # Validasi durasi minimum via ffprobe/pydub
            try:
                result = subprocess.run(
                    [
                        "ffprobe", "-v", "error",
                        "-show_entries", "format=duration",
                        "-of", "default=noprint_wrappers=1:nokey=1",
                        audio_file_path,
                    ],
                    capture_output=True, timeout=10,
                )
                duration_sec = float(result.stdout.decode().strip())
            except Exception:
                duration_sec = 999.0  # tidak bisa cek, lanjut saja

            if duration_sec < 60.0:
                logger.warning(
                    "[Worker:%d] Audio terlalu pendek (%.1fs), skip diarization.",
                    self.worker_id, duration_sec,
                )
                return []

            logger.info("[Worker:%d] Memulai pyannote diarization...", self.worker_id)

            sem = _get_pyannote_semaphore(self.gpu_id, max_concurrent=2)
            with sem:
                #diarization = pipeline(audio_file_path, num_speakers=2)
                diarization = pipeline(audio_file_path)

            segments = []
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                segments.append({
                    "start":   turn.start,
                    "end":     turn.end,
                    #"speaker": "SPEAKER_%s" % speaker.replace("SPEAKER_", ""),
                    "speaker": speaker,
                    "index":   len(segments),
                })
                
            segments =_map_speakers_to_binary(segments)
            unique_binary    = set(s["speaker"]          for s in segments)
            unique_original  = set(s["speaker_original"] for s in segments)
            logger.info(
                "[Worker:%d] Diarization selesai: %d segmen, "
                "%d speaker asli → %d binary label.",
                self.worker_id, len(segments),
                len(unique_original), len(unique_binary),
            )
            

            speaker_count = len(set(s["speaker"] for s in segments))
            logger.info(
                "[Worker:%d] Diarization selesai: %d segmen, %d speaker.",
                self.worker_id, len(segments), speaker_count,
            )
            return segments

        except Exception as e:
            logger.error(
                "[Worker:%d] perform_diarization error: %s\n%s",
                self.worker_id, e, traceback.format_exc(),
            )
            return []

    # =================================================================
    # Transcription
    # =================================================================
    
    def _build_transcribe_kwargs(self, language: str, initial_prompt: Optional[str] = None) -> dict:
        """
        Bangun kwargs transcribe sekali, dipakai oleh semua transcribe methods.
        VAD selalu ON untuk telephony — hanya parameter yang di-tune.
        """
        kwargs = dict(
            language                   = language,
            batch_size                 = 16,
            beam_size                  = 5,
            condition_on_previous_text = False,
            vad_filter                 = True,        # selalu ON untuk telephony
            vad_parameters             = self.vad_params,
        )
        
        if initial_prompt:
            kwargs["initial_prompt"] = initial_prompt
        return kwargs
        
    def transcribe_with_diarization(
        self, audio_path: str, language: str = "id", initial_prompt: Optional[str] = None
    ) -> Tuple[str, float, dict]:
        start     = time.time()
        diar_segs = self.perform_diarization(audio_path)

        transcribe_lock = _get_gpu_transcribe_lock(self.gpu_id)
        with transcribe_lock:
            kwargs           = self._build_transcribe_kwargs(language, initial_prompt)
            segs_gen, info   = self.model.transcribe(audio_path, **kwargs)
            whisper_segs     = list(segs_gen)
            

        aligned     = self.align_speakers_with_transcription(whisper_segs, diar_segs)
        text, stats = self.format_output_with_speakers(aligned)

        return text, info.language_probability, {
            "mode":              "diarization+transcription",
            "processing_time":   time.time() - start,
            "detected_language": info.language,
            "worker_id":         self.worker_id,
            "gpu_id":            self.gpu_id,
            **stats,
        }

    def transcribe_simple_complete(
        self, audio_path: str, language: str = "id", initial_prompt: Optional[str] = None
    ) -> Tuple[str, float, dict]:
        start = time.time()

        transcribe_lock = _get_gpu_transcribe_lock(self.gpu_id)
        with transcribe_lock:
            kwargs         = self._build_transcribe_kwargs(language, initial_prompt)
            segs_gen, info = self.model.transcribe(audio_path, **kwargs)
            whisper_segs   = list(segs_gen)
        

        lines = [
            "[%s -> %s] %s" % (
                self._format_time(s.start), self._format_time(s.end), s.text.strip()
            )
            for s in whisper_segs
        ]
        return "\n".join(lines), info.language_probability, {
            "mode":            "simple",
            "processing_time": time.time() - start,
            "audio_profile":   self.audio_profile,
            "worker_id":       self.worker_id,
            "gpu_id":          self.gpu_id,
        }

    # =================================================================
    # Speaker Alignment — O(n log m) dengan bisect
    # =================================================================
    def align_speakers_with_transcription(
        self, whisper_segments, diar_segments
    ) -> List[SpeakerSegment]:
        if not diar_segments:
            return [
                SpeakerSegment(s.start, s.end, s.text, "SPEAKER_0")
                for s in whisper_segments
            ]

        sorted_diar  = sorted(diar_segments, key=lambda d: d["start"])
        diar_starts  = [d["start"] for d in sorted_diar]
        diar_ends    = [d["end"]   for d in sorted_diar]

        aligned          = []
        previous_speaker = "SPEAKER_0"

        for w_seg in whisper_segments:
            best_speaker, max_overlap = None, 0.0

            lo = bisect.bisect_left(diar_ends,   w_seg.start)
            hi = bisect.bisect_right(diar_starts, w_seg.end)

            for i in range(lo, hi):
                d_seg   = sorted_diar[i]
                overlap = (
                    min(w_seg.end, d_seg["end"]) - max(w_seg.start, d_seg["start"])
                )
                if overlap > max_overlap:
                    max_overlap, best_speaker = overlap, d_seg["speaker"]

            if best_speaker is None or max_overlap < 0.1:
                idx        = bisect.bisect_right(diar_starts, w_seg.start)
                candidates = sorted_diar[max(0, idx - 1): idx + 2]
                if candidates:
                    best_speaker = min(
                        candidates,
                        key=lambda d: min(
                            abs(w_seg.start - d["end"]),
                            abs(w_seg.end   - d["start"]),
                        ),
                    )["speaker"]
                else:
                    best_speaker = previous_speaker

            aligned.append(
                SpeakerSegment(w_seg.start, w_seg.end, w_seg.text, best_speaker)
            )
            previous_speaker = best_speaker

        return aligned

    def format_output_with_speakers(
        self, aligned_segments: List[SpeakerSegment]
    ) -> Tuple[str, dict]:
        lines, curr_spk, stats = [], None, {}
        for seg in aligned_segments:
            if seg.speaker != curr_spk:
                lines.append("\n[%s]:" % seg.speaker)
                curr_spk = seg.speaker
            s = self._format_time(seg.start)
            e = self._format_time(seg.end)
            lines.append("  [%s -> %s] %s" % (s, e, seg.text.strip()))
            stats.setdefault(seg.speaker, 0.0)
            stats[seg.speaker] += seg.end - seg.start

        return "\n".join(lines).strip(), {
            "speaker_count":     len(stats),
            "speaker_durations": stats,
        }

    # =================================================================
    # File Handling
    # FIX [v3]: save_to_temp_file menggunakan ffmpeg untuk konversi audio
    # RAM footprint turun dari O(file_size) ke O(1)
    # =================================================================
    def process_audio_file(
        self,
        file:               UploadFile,
        language:           str  = "id",
        enable_diarization: bool = False,
    ) -> Tuple[str, float, dict]:
        temp_path = self.save_to_temp_file(file)
        try:
            if enable_diarization and self.pyannote_pipeline:
                return self.transcribe_with_diarization(temp_path, language)
            return self.transcribe_simple_complete(temp_path, language)
        finally:
            self.cleanup_temp_file(temp_path)

    def save_to_temp_file(self, file: UploadFile) -> str:
        """
        Tahap 1: Tulis upload chunk-by-chunk ke raw temp file (O(1) RAM).
        Tahap 2: Konversi via ffmpeg ke WAV 16kHz mono (O(1) RAM).
                Fallback ke pydub jika ffmpeg tidak tersedia.
        Semua temp file dijamin di-cleanup via try/finally.
        """
        unique_id = uuid.uuid4().hex[:8]

        # Tahap 1: Streaming write ke raw temp file
        fd_raw, raw_path = tempfile.mkstemp(
            suffix=".raw", prefix="stt_raw_%s_" % unique_id
        )
        try:
            total_size = 0
            with os.fdopen(fd_raw, "wb") as f:
                while True:
                    chunk = file.file.read(_UPLOAD_CHUNK_SIZE)
                    if not chunk:
                        break
                    total_size += len(chunk)
                    if total_size > self.MAX_FILE_SIZE:
                        raise HTTPException(
                            status_code=413,
                            detail="File terlalu besar (max %d MB)."
                                   % (self.MAX_FILE_SIZE // (1024 * 1024)),
                        )
                    f.write(chunk)

            if total_size == 0:
                raise HTTPException(status_code=400, detail="File kosong.")

            # Tahap 2: Konversi ke WAV 16kHz mono
            fd_wav, wav_path = tempfile.mkstemp(
                suffix=".wav", prefix="stt_%s_" % unique_id
            )
            os.close(fd_wav)

            try:
                convert_audio_to_wav(raw_path, wav_path)
            except subprocess.TimeoutExpired:
                self.cleanup_temp_file(wav_path)
                raise HTTPException(
                    status_code=408,
                    detail="Konversi audio timeout (file terlalu panjang?).",
                )
            except Exception as e:
                self.cleanup_temp_file(wav_path)
                logger.error(
                    "[Worker:%d] Konversi audio gagal (%s): %s",
                    self.worker_id, type(e).__name__, e,
                )
                raise HTTPException(
                    status_code=422,
                    detail="Audio corrupt atau format tidak didukung: %s"
                        % type(e).__name__,
                )

            return wav_path

        finally:
            # Raw file selalu dihapus setelah konversi selesai (atau gagal)
            self.cleanup_temp_file(raw_path)

    def cleanup_temp_file(self, path: str):
        if not path or not os.path.exists(path):
            return
        try:
            os.remove(path)
        except Exception:
            pass

    def _format_time(self, seconds: float) -> str:
        mins = int(seconds // 60)
        secs = seconds % 60
        return "%02d:%05.2f" % (mins, secs)