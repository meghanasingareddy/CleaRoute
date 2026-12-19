#!/usr/bin/env bash
# Starts the FastAPI backend, Streamlit dashboard, and nginx in one container.
# If any process exits, the container exits so Vercel can restart it.
set -uo pipefail

cd /app

echo "[start] launching FastAPI backend on 127.0.0.1:8000"
uvicorn main:app --host 127.0.0.1 --port 8000 --root-path /api &
API_PID=$!

echo "[start] launching Streamlit dashboard on 127.0.0.1:8501"
streamlit run dashboard.py \
    --server.port 8501 \
    --server.address 127.0.0.1 \
    --server.headless true \
    --server.fileWatcherType none \
    --server.enableCORS false \
    --server.enableXsrfProtection false \
    --browser.gatherUsageStats false &
UI_PID=$!

echo "[start] launching nginx on 0.0.0.0:80"
nginx -g "daemon off;" &
NGINX_PID=$!

cleanup() {
    echo "[stop] shutting down CleaRoute processes"
    kill -TERM "$API_PID" "$UI_PID" "$NGINX_PID" 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup TERM INT

# Wait until any of the three processes exits
wait -n
STATUS=$?
echo "[stop] a CleaRoute process exited with status $STATUS"
cleanup
exit "$STATUS"
