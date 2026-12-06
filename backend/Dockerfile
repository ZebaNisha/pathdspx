FROM python:3.11-slim

RUN groupadd --gid 10001 pathdsp && useradd --uid 10001 --gid pathdsp --create-home pathdsp

WORKDIR /app

COPY backend/requirements.txt backend/requirements-linux-cpu.lock /app/backend/
ENV PIP_CONSTRAINT=/app/backend/requirements-linux-cpu.lock
RUN pip install --no-cache-dir --no-deps --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install --no-cache-dir -r /app/backend/requirements.txt && pip check

COPY backend/app /app/backend/app
COPY backend/data/*_store.parquet backend/data/metadata.json /app/backend/data/
RUN mkdir -p /app/models && chown -R pathdsp:pathdsp /app

USER pathdsp

ENV PYTHONPATH=/app/backend
ENV PATHDSP_ENV=production
ENV PATHDSP_MODEL_MODE=real OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ENV PATHDSP_MODEL_PATH=/app/models/C3_s2_11_f0.pt
ENV PATHDSP_DRUG_STORE_PATH=/app/backend/data/drug_store.parquet
ENV PATHDSP_CELL_STORE_PATH=/app/backend/data/cell_store.parquet
ENV PATHDSP_METADATA_PATH=/app/backend/data/metadata.json
ENV PATHDSP_DATABASE_PATH=/app/backend/data/predictions.db

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/health/ready', timeout=3)" || exit 1

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --proxy-headers"]
