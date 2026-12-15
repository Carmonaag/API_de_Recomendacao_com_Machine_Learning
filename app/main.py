import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from fastapi import FastAPI, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.api.v1.api import api_router
from app.api.v1.endpoints import recommendations as rec_endpoints
from app.core.cache import ping_cache
from app.core.config import settings
from app.db.session import SessionLocal, engine
from app.db.models import Base
import logging
from contextlib import asynccontextmanager

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def init_db() -> None:
    """Inicializa tabelas do banco no startup sem falhar no import."""
    try:
        Base.metadata.create_all(bind=engine)
    except Exception as e:
        logger.warning(f"Não foi possível inicializar tabelas no startup: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Context manager for application lifespan events."""
    logger.info("🚀 Iniciando Recommendation ML API...")
    init_db()
    logger.info("✅ Aplicação iniciada com sucesso")
    yield
    logger.info("🛑 Encerrando aplicação...")

# Inicializar aplicação
app = FastAPI(
    title="Recommendation ML API",
    description="API de recomendações usando Machine Learning",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Dependência do Banco de Dados
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Incluir rotas
app.include_router(api_router, prefix="/api/v1")

@app.get("/")
async def root():
    return {
        "name": "Recommendation ML API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health")
async def health_check(db: Session = Depends(get_db)):
    """Health check endpoint"""
    try:
        db.execute(text("SELECT 1"))
        db_status = "healthy"
    except Exception as e:
        logger.error(f"Erro no health check do banco de dados: {e}")
        db_status = "unhealthy"

    model_loaded = rec_endpoints.model is not None
    cache_connected = await ping_cache()
    overall = "healthy" if db_status == "healthy" else "degraded"

    return {
        "status": overall,
        "db_status": db_status,
        "model_loaded": model_loaded,
        "cache_connected": cache_connected,
    }