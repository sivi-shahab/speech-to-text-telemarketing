import json
from pathlib import Path

BASE = Path("/tmp/stt_status")
BASE.mkdir(parents=True, exist_ok=True)

def _p(job_id: str) -> Path:
    return BASE / f"{job_id}.json"

def set_status(job_id: str, status: str, detail=None):
    data = {"job_id": job_id, "status": status}
    if detail is not None:
        data["detail"] = detail
    _p(job_id).write_text(json.dumps(data))

def get_status(job_id: str):
    p = _p(job_id)
    if not p.exists():
        return {"job_id": job_id, "status": "unknown"}
    return json.loads(p.read_text())
