from dotenv import load_dotenv
import os

if os.path.exists(".env"):
    load_dotenv(override=True)

PORT = int(os.getenv("PORT")) if os.getenv("PORT") else 8000
# MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE")) if os.getenv("MAX_FILE_SIZE") else 300

# Ambil dari .env, jika tidak ada atau error, gunakan default 500MB
raw_max_size = os.getenv("MAX_FILE_SIZE", "524288000") 

try:
    # Membersihkan karakter non-angka jika ada spasi tidak sengaja di .env
    MAX_FILE_SIZE = int(str(raw_max_size).strip())
except ValueError:
    # Jika di .env tertulis aneh (misal: "300MB"), fallback ke 500MB
    MAX_FILE_SIZE = 500 * 1024 * 1024
MODEL_WHISPER = os.getenv("MODEL_WHISPER") if os.getenv("MODEL_WHISPER") else "large-v3"
URL_SAVE_DB = os.getenv("URL_SAVE_DB") if os.getenv("URL_SAVE_DB") else "http://localhost:8010/upload-pdf/TKT123"
