
FROM node:22-bookworm-slim AS frontend-build

WORKDIR /build

COPY frontend/package*.json ./

RUN npm ci

COPY frontend/ ./

RUN npm run build


FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

COPY requirements-runtime.txt ./

RUN pip install --no-cache-dir \
    -r requirements-runtime.txt

COPY src/ ./src/

COPY artifacts/retrieval/ ./artifacts/retrieval/

COPY --from=frontend-build \
    /build/dist ./frontend/dist

RUN mkdir -p /app/data

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"

CMD ["python", "-m", "uvicorn", \
     "src.api.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000"]
