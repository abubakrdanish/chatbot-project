from __future__ import annotations

import copy
import logging
from typing import Any, Dict, List, Optional, Tuple

from chat.rag_search import product_metadata_map, reload as reload_rag_state

logger = logging.getLogger(__name__)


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
    best = variants[0].get("variant_shopify_id")
    return str(best) if best else None


def build_catalogue(meta: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    categories: set[str] = set()
    brands: set[str] = set()
    shops: set[str] = set()
    store_cats: set[str] = set()
    collections: set[str] = set()
    option_keys: set[str] = set()
    all_prices: list[float] = []
    all_tags: set[str] = set()

    for p in meta.values():
        cat = (
            p.get("product_custom_category_hierarchy")
            or p.get("product_custom_category")
            or p.get("product_shopify_category")
        )
        if cat:
            for part in str(cat).split(">"):
                part = part.strip()
                if part:
                    categories.add(part)

        for field in ("product_brand", "shop_name", "store_category_name"):
            val = p.get(field)
            if not val:
                continue
            if field == "product_brand":
                brands.add(str(val))
            elif field == "shop_name":
                shops.add(str(val))
            else:
                store_cats.add(str(val))

        if p.get("collection_names"):
            for c in str(p["collection_names"]).split(","):
                c = c.strip()
                if c:
                    collections.add(c)

        if p.get("product_tags"):
            for tag in str(p["product_tags"]).split(","):
                tag = tag.strip().lower()
                if tag:
                    all_tags.add(tag)

        for v in p.get("variants", []):
            for key_field in (
                "variant_option_key_one",
                "variant_option_key_two",
                "variant_option_key_third",
            ):
                key = v.get(key_field)
                if key:
                    option_keys.add(str(key))
            eff = v.get("variant_discounted_price") or v.get("variant_price")
            if eff is None:
                continue
            try:
                all_prices.append(float(eff))
            except Exception:
                continue

    return {
        "categories": sorted(categories),
        "brands": sorted(brands),
        "shops": sorted(shops),
        "store_types": sorted(store_cats),
        "collections": sorted(collections),
        "option_keys": sorted(option_keys),
        "top_tags": sorted(all_tags)[:80],
        "price_range": {
            "min_pkr": int(min(all_prices)) if all_prices else 0,
            "max_pkr": int(max(all_prices)) if all_prices else 0,
        },
        "product_count": len(meta),
    }


def load_metadata_map() -> Dict[int, Dict[str, Any]]:
    return product_metadata_map()


def catalogue_snapshot() -> Dict[str, Any]:
    return build_catalogue(load_metadata_map())


def merge_row_with_metadata(row: Dict[str, Any], metadata_map: Optional[Dict[int, Dict[str, Any]]] = None) -> Dict[str, Any]:
    pid = int(row.get("product_id") or 0)
    meta = (metadata_map or load_metadata_map()).get(pid) or {}

    merged = copy.deepcopy(meta)
    merged.update({k: v for k, v in row.items() if v is not None})

    merged["product_id"] = pid or meta.get("product_id")
    merged["product_shop_id"] = int(
        row.get("product_shop_id")
        or row.get("shop_id")
        or meta.get("product_shop_id")
        or meta.get("shop_id")
        or 0
    )
    merged["representative_variant_shopify_id"] = (
        row.get("representative_variant_shopify_id")
        or meta.get("representative_variant_shopify_id")
        or _first_variant_shopify_id(meta)
    )

    merged.setdefault("variants", copy.deepcopy(meta.get("variants") or []))
    merged.setdefault("product_images", copy.deepcopy(meta.get("product_images") or []))
    return merged


def _sort_with_popularity(rows: List[Dict[str, Any]], metadata_map: Dict[int, Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not rows:
        return rows

    scored: List[tuple[float, int, Dict[str, Any]]] = []
    for idx, row in enumerate(rows):
        pid = int(row.get("product_id") or 0)
        pp_score = float((metadata_map.get(pid) or {}).get("pp_score") or 0.0)
        # Keep deterministic retrieval order dominant, with a light popularity boost.
        base = float(len(rows) - idx)
        final = base + min(pp_score, 100.0) / 1000.0
        scored.append((final, idx, row))

    scored.sort(key=lambda x: (-x[0], x[1]))
    return [item[2] for item in scored]


async def unified_search(
    *,
    query: str,
    min_price: Optional[float] = None,
    max_price: Optional[float] = None,
    brand: Optional[str] = None,
    shop_id: Optional[int] = None,
    limit: int = 8,
    strict_max_limit: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Unified query pipeline:
      1) semantic retrieval from FAISS (inside agentic.services.search_published_products via chat.rag_search)
      2) SQL fetch by candidate IDs with full DB gating
      3) lexical + synonym-aware rerank/filter
      4) SQL fallback when needed

    Returns:
      (rows_for_operations, enriched_rows_for_conversation)
    """
    from agentic.services import search_published_products

    rows = await search_published_products(
        query=query,
        min_price=min_price,
        max_price=max_price,
        brand=brand,
        shop_id=shop_id,
        limit=limit,
        strict_max_limit=strict_max_limit,
    )

    metadata_map = load_metadata_map()
    ranked = _sort_with_popularity(rows, metadata_map)
    enriched = [merge_row_with_metadata(r, metadata_map) for r in ranked]
    return ranked, enriched


async def catalogue_options_for_product(product_type: str, *, limit: int = 24) -> Dict[str, Any]:
    rows, enriched = await unified_search(query=product_type, limit=limit, strict_max_limit=False)
    if not rows:
        return {}

    options: Dict[str, set[str]] = {}
    brands: set[str] = set()
    prices: list[float] = []

    for p in enriched:
        brand = p.get("product_brand") or p.get("brand_name")
        if brand:
            brands.add(str(brand))

        for v in p.get("variants", []):
            for key_field, val_field in (
                ("variant_option_key_one", "variant_option_value_one"),
                ("variant_option_key_two", "variant_option_value_two"),
                ("variant_option_key_third", "variant_option_value_third"),
            ):
                key = v.get(key_field)
                val = v.get(val_field)
                if key and val:
                    options.setdefault(str(key), set()).add(str(val))

            color = v.get("variant_color")
            if color:
                options.setdefault("Color", set()).add(str(color))

            eff = v.get("variant_discounted_price") or v.get("variant_price")
            if eff is None:
                continue
            try:
                prices.append(float(eff))
            except Exception:
                continue

    result: Dict[str, Any] = {}
    if brands:
        result["available_brands"] = sorted(brands)
    for key, vals in options.items():
        if vals:
            result[key] = sorted(vals)
    if prices:
        result["price_range"] = {"min_pkr": int(min(prices)), "max_pkr": int(max(prices))}
    return result


def reload_index_state() -> Dict[str, Any]:
    reload_rag_state()
    metadata = load_metadata_map()
    return {
        "vectors": len(metadata),
        "products": len(metadata),
        "catalogue": build_catalogue(metadata),
    }
