from dotenv import load_dotenv
import os

if os.path.exists(".env"):
    load_dotenv(override=True)

PORT = int(os.getenv("PORT", "8000"))

# MAX_FILE_SIZE dalam MB (akan dikali 1024*1024 di SpeechSTT)
raw_max_size = os.getenv("MAX_FILE_SIZE", "500")
try:
    MAX_FILE_SIZE = int(str(raw_max_size).strip())
except ValueError:
    MAX_FILE_SIZE = 500  # default 500 MB

MODEL_WHISPER = os.getenv("MODEL_WHISPER", "large-v3")
URL_SAVE_DB   = os.getenv("URL_SAVE_DB",   "http://localhost:8010/upload-pdf/")