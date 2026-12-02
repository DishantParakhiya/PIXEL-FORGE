# PixelForge Studio. Works on Render, Hugging Face Spaces (Docker), Fly.io or any container host.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=7860
WORKDIR /app

COPY PixelForge/requirements-studio.txt .
RUN pip install --no-cache-dir -r requirements-studio.txt

COPY PixelForge/core ./core
COPY PixelForge/web ./web
COPY PixelForge/server.py .

EXPOSE 7860
# Hosts inject $PORT; 7860 is the Hugging Face Spaces default.
CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
