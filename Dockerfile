# CleaRoute Pro — single container for Vercel Container Runtime
# Serves:
#   /       -> Streamlit dashboard (port 8501, internal)
#   /api/*  -> FastAPI backend     (port 8000, internal)
# via nginx listening on port 80.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive \
    CLEAROUTE_DB_PATH=/tmp/clearoute_local.db \
    CLEAROUTE_API_URL=http://127.0.0.1:8000 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# nginx + shared libs needed by OpenCV / Pillow
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        nginx \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch first (much smaller than the default CUDA build),
# then the rest of the runtime requirements.
COPY requirements.txt ./
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

# Configure nginx: single site on port 80
RUN rm -f /etc/nginx/sites-enabled/default \
    && cp deploy/nginx.conf /etc/nginx/conf.d/default.conf \
    && chmod +x deploy/start.sh

EXPOSE 80

CMD ["bash", "deploy/start.sh"]
