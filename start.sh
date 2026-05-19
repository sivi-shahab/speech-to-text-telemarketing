#!/usr/bin/env bash
# start.sh — Launch 2 server GPU terpisah (server only)
#
# Cara pakai:
#   chmod +x start.sh
#   ./start.sh          # start kedua server GPU
#   ./start.sh stop     # stop kedua server
#   ./start.sh status   # cek status server
#   ./start.sh restart  # restart kedua server
#
# Consumer worker dijalankan TERPISAH:
#   cd /data/script_antrian
#   ./run_worker.sh start 8

set -euo pipefail

# ── Path Config ───────────────────────────────────
SERVER_DIR="/data/speech_to_text"   # lokasi server.py

# ── Config ────────────────────────────────────────
GPU0_PORT=${GPU0_PORT:-8000}
GPU1_PORT=${GPU1_PORT:-8001}
LOG_DIR=${LOG_DIR:-"$SERVER_DIR/logs"}
PID_FILE="/tmp/stt_servers.pids"

mkdir -p "$LOG_DIR"
> "$PID_FILE"

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
log()  { echo -e "${GREEN}[START]${NC} $*"; }
warn() { echo -e "${YELLOW}[WARN]${NC}  $*"; }

cleanup() {
    echo ""
    warn "Shutting down servers..."
    [ -f "$PID_FILE" ] && while IFS= read -r pid; do
        kill -TERM "$pid" 2>/dev/null || true
    done < "$PID_FILE"
    sleep 3
    [ -f "$PID_FILE" ] && while IFS= read -r pid; do
        kill -KILL "$pid" 2>/dev/null || true
    done < "$PID_FILE"
    rm -f "$PID_FILE"
    log "Servers stopped."
}
trap cleanup EXIT INT TERM

_wait_server() {
    local url="$1" label="$2" max=180 waited=0
    while [ $waited -lt $max ]; do
        if curl -sf "$url" > /dev/null 2>&1; then
            log "  ✅ $label ready"
            return 0
        fi
        echo -ne "\r  ⏳ Waiting $label... ${waited}s"
        sleep 3
        waited=$((waited + 3))
    done
    echo ""
    warn "$label tidak ready setelah ${max}s"
}

start_all() {
    # ── Validasi ──────────────────────────────
    if [ ! -f "$SERVER_DIR/server.py" ]; then
        echo "ERROR: server.py tidak ditemukan di $SERVER_DIR" >&2
        exit 1
    fi

    cd "$SERVER_DIR"

    # ── GPU 0 Server — port 8000 ──────────────
    log "Starting GPU 0 server (port $GPU0_PORT)..."
    CUDA_VISIBLE_DEVICES=0 GPU_ID=0 GPU0_PORT=$GPU0_PORT GPU1_PORT=$GPU1_PORT \
        python server.py >> "$LOG_DIR/server_gpu0.log" 2>&1 &
    echo $! >> "$PID_FILE"
    log "  PID: $! | log: $LOG_DIR/server_gpu0.log"

    # Jeda agar GPU 0 load model dulu sebelum GPU 1 startup
    log "Waiting 10s before GPU 1 startup..."
    sleep 10

    # ── GPU 1 Server — port 8001 ──────────────
    log "Starting GPU 1 server (port $GPU1_PORT)..."
    CUDA_VISIBLE_DEVICES=1 GPU_ID=1 GPU0_PORT=$GPU0_PORT GPU1_PORT=$GPU1_PORT \
        python server.py >> "$LOG_DIR/server_gpu1.log" 2>&1 &
    echo $! >> "$PID_FILE"
    log "  PID: $! | log: $LOG_DIR/server_gpu1.log"

    # ── Tunggu kedua server ready ─────────────
    log "Waiting for servers to be ready (model loading ~2-3 menit)..."
    _wait_server "http://localhost:$GPU0_PORT/health" "GPU 0 (port $GPU0_PORT)"
    _wait_server "http://localhost:$GPU1_PORT/health" "GPU 1 (port $GPU1_PORT)"

    echo ""
    echo "╔══════════════════════════════════════════════════╗"
    echo "║  Speech API — Dual GPU Ready                     ║"
    echo "╠══════════════════════════════════════════════════╣"
    printf "║  GPU 0 : http://localhost:%-24s║\n" "$GPU0_PORT"
    printf "║  GPU 1 : http://localhost:%-24s║\n" "$GPU1_PORT"
    echo "╠══════════════════════════════════════════════════╣"
    echo "║  Logs:                                           ║"
    printf "║    tail -f %s  ║\n" "$LOG_DIR/server_gpu0.log"
    printf "║    tail -f %s  ║\n" "$LOG_DIR/server_gpu1.log"
    echo "╠══════════════════════════════════════════════════╣"
    echo "║  Jalankan consumer sekarang:                     ║"
    echo "║    cd /data/script_antrian                       ║"
    echo "║    ./run_worker.sh start 8                       ║"
    echo "╠══════════════════════════════════════════════════╣"
    echo "║  Stop server: ./start.sh stop                    ║"
    echo "╚══════════════════════════════════════════════════╝"
    echo ""

    wait
}

stop_all() {
    log "Stopping GPU servers..."
    [ -f "$PID_FILE" ] && while IFS= read -r pid; do
        if kill -0 "$pid" 2>/dev/null; then
            kill -TERM "$pid" 2>/dev/null || true
            log "  Stopped PID $pid"
        fi
    done < "$PID_FILE"
    rm -f "$PID_FILE"
    log "Done. Servers stopped."
    warn "Consumer worker TIDAK dihentikan — stop manual:"
    warn "  cd /data/script_antrian && ./run_worker.sh stop"
}

status_all() {
    echo "=== GPU Server Status ==="
    for gpu in 0 1; do
        port=$([[ $gpu -eq 0 ]] && echo "$GPU0_PORT" || echo "$GPU1_PORT")
        resp=$(curl -sf "http://localhost:$port/health" 2>/dev/null || echo "")
        if [ -n "$resp" ]; then
            active=$(echo "$resp" | python3 -c \
                "import sys,json; d=json.load(sys.stdin); print(d.get('gpu_info',{}).get('active_requests','?'))" \
                2>/dev/null || echo "?")
            echo "  ✅ GPU $gpu (port $port): RUNNING | active_requests=$active"
        else
            echo "  ❌ GPU $gpu (port $port): DOWN"
        fi
    done
    echo ""
    echo "  Monitor GPU 0: curl http://localhost:$GPU0_PORT/api/v1/queue/status"
    echo "  Monitor GPU 1: curl http://localhost:$GPU1_PORT/api/v1/queue/status"
}

case "${1:-start}" in
    start)   start_all ;;
    stop)    stop_all ;;
    status)  status_all ;;
    restart) stop_all; sleep 3; start_all ;;
    *)
        echo "Usage: $0 {start|stop|restart|status}"
        exit 1
        ;;
esac