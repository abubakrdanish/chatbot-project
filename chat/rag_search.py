from __future__ import annotations

import json
import logging
import os
import pickle
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import numpy as np
from dotenv import load_dotenv
from google import genai

from config import EMBED_DIM, get_chat_paths_for_read

load_dotenv()
logger = logging.getLogger(__name__)

_STATE_LOCK = threading.Lock()
_STATE: Dict[str, Any] = {
    "loaded": False,
    "index": None,
    "product_meta": {},
    "by_vector_id": {},
}

_GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
_GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "models/gemini-embedding-001")
_client = genai.Client(api_key=_GOOGLE_API_KEY) if _GOOGLE_API_KEY else None


def _first_variant_shopify_id(product: Dict[str, Any]) -> Optional[str]:
    variants = list(product.get("variants") or [])
    if not variants:
        return None

    def _eff(v: Dict[str, Any]) -> float:
        val = v.get("variant_discounted_price")
        if val in (None, "", 0, 0.0):
            val = v.get("variant_price")
        try:
            return float(val)
        except Exception:
            return 10**12

    variants.sort(key=_eff)
    first = variants[0]
    value = first.get("variant_shopify_id")
    return str(value) if value else None


def _load_json_or_pickle(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        try:
            with path.open("rb") as f:
                return pickle.load(f)
        except Exception:
            return None


def _vector_map_from_meta(meta_obj: Any) -> tuple[Dict[int, Dict[str, Any]], Dict[int, Dict[str, Any]]]:
    product_meta: Dict[int, Dict[str, Any]] = {}
    by_vector_id: Dict[int, Dict[str, Any]] = {}

    # Chat metadata format: list[{product_id, product_shop_id, variants...}]
    if isinstance(meta_obj, list):
        for item in meta_obj:
            if not isinstance(item, dict):
                continue
            if item.get("product_id") is None:
                continue
            pid = int(item["product_id"])
            product_meta[pid] = item
            by_vector_id[pid] = {
                "product_id": pid,
                "shop_id": int(item.get("product_shop_id") or item.get("shop_id") or 0),
                "representative_variant_shopify_id": item.get("representative_variant_shopify_id") or _first_variant_shopify_id(item),
            }
        return product_meta, by_vector_id

    # Agentic legacy metadata format: {vectors:[{vector_id, product_id, shop_id, representative_variant_shopify_id}]}
    if isinstance(meta_obj, dict):
        vectors = meta_obj.get("vectors") or []
        for item in vectors:
            if not isinstance(item, dict):
                continue
            vid = item.get("vector_id")
            pid = item.get("product_id")
            if vid is None or pid is None:
                continue
            by_vector_id[int(vid)] = {
                "product_id": int(pid),
                "shop_id": int(item.get("shop_id") or 0),
                "representative_variant_shopify_id": item.get("representative_variant_shopify_id"),
            }
        return product_meta, by_vector_id

    return product_meta, by_vector_id


def _paths() -> tuple[Path, Path]:
    idx_path, meta_path = get_chat_paths_for_read()
    return Path(idx_path), Path(meta_path)


def _load_once() -> None:
    with _STATE_LOCK:
        if _STATE["loaded"]:
            return

        idx_path, meta_path = _paths()
        if not idx_path.exists() or not meta_path.exists():
            logger.warning("Unified RAG index unavailable at %s / %s", idx_path, meta_path)
            _STATE["loaded"] = True
            return

        try:
            index = faiss.read_index(str(idx_path))
            meta_obj = _load_json_or_pickle(meta_path)
            product_meta, by_vector_id = _vector_map_from_meta(meta_obj)
            _STATE.update(
                {
                    "index": index,
                    "product_meta": product_meta,
                    "by_vector_id": by_vector_id,
                    "loaded": True,
                }
            )
            logger.info(
                "Unified RAG loaded: vectors=%s mapped=%s products=%s",
                getattr(index, "ntotal", 0),
                len(by_vector_id),
                len(product_meta),
            )
        except Exception as exc:
            logger.error("Failed to load unified RAG state: %s", exc)
            _STATE.update({"index": None, "product_meta": {}, "by_vector_id": {}, "loaded": True})


def reload() -> None:
    with _STATE_LOCK:
        _STATE.update({"loaded": False, "index": None, "product_meta": {}, "by_vector_id": {}})
    _load_once()


def is_available() -> bool:
    _load_once()
    return _STATE.get("index") is not None and bool(_STATE.get("by_vector_id"))


def product_metadata_map() -> Dict[int, Dict[str, Any]]:
    _load_once()
    return dict(_STATE.get("product_meta") or {})


def _embed_query(query: str) -> np.ndarray:
    if not _client:
        raise RuntimeError("GOOGLE_API_KEY not configured")
    resp = _client.models.embed_content(model=_GEMINI_EMBED_MODEL, contents=query)
    emb = getattr(resp, "embeddings", None)
    if not emb or not getattr(emb[0], "values", None):
        raise RuntimeError("No embedding returned for query")
    arr = np.asarray(emb[0].values, dtype="float32").reshape(1, -1)
    dim = int(os.getenv("EMBED_DIM", str(EMBED_DIM)))
    if arr.shape[1] != dim:
        fixed = np.zeros((1, dim), dtype="float32")
        take = min(dim, arr.shape[1])
        if take > 0:
            fixed[:, :take] = arr[:, :take]
        arr = fixed
    faiss.normalize_L2(arr)
    return arr


def search(query: str, top_k: int = 100) -> List[Dict[str, Any]]:
    if not query or not query.strip():
        return []

    _load_once()
    index = _STATE.get("index")
    by_vector_id: Dict[int, Dict[str, Any]] = _STATE.get("by_vector_id") or {}
    if index is None:
        return []

    try:
        q = _embed_query(query.strip())
        k = max(1, int(top_k))
        scores, ids = index.search(q, k)
    except Exception as exc:
        logger.warning("Unified RAG search failed for query=%r: %s", query, exc)
        return []

    out: List[Dict[str, Any]] = []
    seen_products: set[int] = set()
    for score, vector_id in zip(scores[0].tolist(), ids[0].tolist()):
        if vector_id < 0:
            continue
        mapped = by_vector_id.get(int(vector_id))
        if not mapped:
            # Handle bare indices where id itself is the product_id.
            mapped = {"product_id": int(vector_id), "shop_id": 0, "representative_variant_shopify_id": None}
        product_id = int(mapped.get("product_id") or 0)
        if product_id <= 0 or product_id in seen_products:
            continue
        seen_products.add(product_id)
        out.append(
            {
                "product_id": product_id,
                "shop_id": int(mapped.get("shop_id") or 0),
                "representative_variant_shopify_id": mapped.get("representative_variant_shopify_id"),
                "score": float(score),
            }
        )
    return out
