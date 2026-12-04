FROM python:3.11-slim

WORKDIR /app

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt

COPY backend /app/backend

ENV PYTHONPATH=/app/backend
ENV PATHDSP_MODEL_MODE=auto
ENV PATHDSP_MODEL_PATH=/app/models/C3_s2_11_f0.pt
ENV PATHDSP_DRUG_STORE_PATH=/app/backend/data/drug_store.parquet
ENV PATHDSP_CELL_STORE_PATH=/app/backend/data/cell_store.parquet
ENV PATHDSP_METADATA_PATH=/app/backend/data/metadata.json
ENV PATHDSP_DATABASE_PATH=/app/backend/data/predictions.db
ENV PATHDSP_CORS_ORIGINS=http://localhost:5173,http://localhost:3000

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
