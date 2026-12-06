"""System routes: liveness, readiness, metadata, and drug/cell-line catalog endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request, status

from app.schemas.prediction import HealthResponse, MetadataResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health(request: Request) -> HealthResponse:
    """Return backend health and model load status."""
    return request.app.state.service.get_health()


@router.get("/health/live", tags=["System"])
def liveness() -> dict[str, str]:
    """Liveness probe confirming the ASGI process is responsive."""
    return {"status": "alive"}


@router.get("/health/ready", tags=["System"])
def readiness(request: Request) -> dict[str, object]:
    """Readiness probe verifying database connectivity, feature store, and model."""
    svc = request.app.state.service
    db_ok = svc.repo.ping()
    fs_ok = svc.feature_processor.loaded
    model_ok = svc.is_real_ready or svc.settings.model_mode in ("auto", "demo")
    if not (db_ok and fs_ok and model_ok):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service not ready.",
        )
    return {
        "status": "ready",
        "database": db_ok,
        "feature_store": fs_ok,
        "model_loaded": svc.is_real_ready,
    }


@router.get("/api/v1/metadata", response_model=MetadataResponse, tags=["Metadata"])
def metadata(request: Request) -> MetadataResponse:
    """Return supported drugs, cell lines, pathway counts, and feature block metadata."""
    return request.app.state.service.get_metadata()


@router.get("/api/v1/drugs", tags=["Catalog"])
def list_drugs(
    request: Request,
    q: str = Query(default="", max_length=100),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict[str, object]:
    """Search and paginate supported drugs from the verified feature store."""
    drugs = request.app.state.service.feature_processor.metadata.get("drugs", [])
    if q.strip():
        ql = q.strip().lower()
        drugs = [d for d in drugs if ql in d.lower()]
    return {"total": len(drugs), "items": drugs[offset : offset + limit]}


@router.get("/api/v1/drugs/{drug_id}", tags=["Catalog"])
def get_drug(drug_id: str, request: Request) -> dict[str, object]:
    """Return availability details for a single drug."""
    fp = request.app.state.service.feature_processor
    if not fp.loaded or fp.drug_df is None or drug_id not in fp.drug_df.index:
        raise HTTPException(status_code=404, detail=f"Drug '{drug_id}' not found.")
    return {"drug_id": drug_id, "feature_count": int(fp.drug_df.shape[1]), "available": True}


@router.get("/api/v1/cell-lines", tags=["Catalog"])
def list_cell_lines(
    request: Request,
    q: str = Query(default="", max_length=100),
    limit: int = Query(default=50, ge=1, le=400),
    offset: int = Query(default=0, ge=0),
) -> dict[str, object]:
    """Search and paginate supported cancer cell lines from the verified feature store."""
    cells = request.app.state.service.feature_processor.metadata.get("cells", [])
    if q.strip():
        ql = q.strip().lower()
        cells = [c for c in cells if ql in c.lower()]
    return {"total": len(cells), "items": cells[offset : offset + limit]}


@router.get("/api/v1/cell-lines/{cell_id}", tags=["Catalog"])
def get_cell_line(cell_id: str, request: Request) -> dict[str, object]:
    """Return availability details for a single cancer cell line."""
    fp = request.app.state.service.feature_processor
    if not fp.loaded or fp.cell_df is None or cell_id not in fp.cell_df.index:
        raise HTTPException(status_code=404, detail=f"Cell line '{cell_id}' not found.")
    return {"cell_id": cell_id, "feature_count": int(fp.cell_df.shape[1]), "available": True}
