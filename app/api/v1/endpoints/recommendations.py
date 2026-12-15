import hashlib
import json
import logging

from fastapi import APIRouter, HTTPException

from app.core.cache import get_from_cache, set_to_cache
from app.ml.models.hybrid import HybridModel
from app.schemas.recommendation import (
    BatchRecommendationRequest,
    BatchRecommendationResponse,
    RecommendationRequest,
    RecommendationResponse,
    RecommendedItem,
)

router = APIRouter()
logger = logging.getLogger(__name__)

model = HybridModel()


def build_cache_key(user_id: str, request: RecommendationRequest) -> str:
    """Gera chave de cache determinística incluindo filtros ativos."""
    filters_payload = request.filters.model_dump(exclude_none=True) if request.filters else {}
    filters_hash = hashlib.sha256(
        json.dumps(filters_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]
    return f"user_recs:{user_id}:{request.strategy}:{request.n_items}:{filters_hash}"


async def _recommend_for_user(user_id: str, request: RecommendationRequest) -> RecommendationResponse:
    cache_key = build_cache_key(user_id, request)
    cached_result = await get_from_cache(cache_key)
    if cached_result:
        logger.info(f"Cache hit para user_id: {user_id}")
        response = RecommendationResponse(**cached_result)
        response.cache_hit = True
        return response

    logger.info(f"Cache miss para user_id: {user_id}. Gerando novas recomendações.")
    try:
        recommended_items_data = model.predict(
            user_id=user_id,
            n_items=request.n_items,
            strategy=request.strategy,
            filters=request.filters.model_dump() if request.filters else {},
        )
        recommendations = [RecommendedItem(**item) for item in recommended_items_data]
    except Exception as e:
        logger.error(f"Erro ao gerar recomendações para user_id {user_id}: {e}")
        raise HTTPException(status_code=500, detail="Erro interno ao gerar recomendações.")

    response = RecommendationResponse(
        user_id=user_id,
        recommendations=recommendations,
        strategy_used=request.strategy,
        model_version=model.version,
    )
    await set_to_cache(cache_key, response.model_dump())
    return response


@router.post("/recommendations/user/{user_id}", response_model=RecommendationResponse)
async def get_recommendations(user_id: str, request: RecommendationRequest):
    """Gera e retorna uma lista de itens recomendados para um usuário específico."""
    logger.info(
        f"Requisição de recomendação para user_id: {user_id} com estratégia: {request.strategy}"
    )
    return await _recommend_for_user(user_id, request)


@router.post("/recommendations/batch", response_model=BatchRecommendationResponse)
async def get_batch_recommendations(request: BatchRecommendationRequest):
    """Gera recomendações em lote para até 50 usuários em uma única chamada."""
    single_req = RecommendationRequest(
        n_items=request.n_items,
        strategy=request.strategy,
        filters=request.filters,
    )
    results: dict[str, RecommendationResponse] = {}
    for uid in request.user_ids:
        results[uid] = await _recommend_for_user(uid, single_req)
    return BatchRecommendationResponse(results=results, total_users=len(results))
