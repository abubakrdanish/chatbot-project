from __future__ import annotations

import asyncio
import copy
import functools
import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
from google import genai

from auth.deps import get_current_user
from auth.types import CurrentUser
from chat.models import (
    Product,
    ProductGroup,
    ProductImage,
    ProductVariant,
    UnifiedChatRequest,
    UnifiedRefreshRequest,
    UnifiedRefreshResponse,
    UnifiedResponse,
)
from chat.prompts import (
    build_compare_prompt,
    build_decision_prompt,
    build_group_prompt,
    build_inline_answer_prompt,
    build_language_mirror_prompt,
    build_product_detail_prompt,
    build_suggested_questions_prompt,
    build_summary_prompt,
    detect_language,
)
from chat.search import (
    catalogue_options_for_product,
    catalogue_snapshot,
    load_metadata_map,
    merge_row_with_metadata,
    reload_index_state,
    unified_search,
)
from chat.session import get_or_create_session, store as session_store
from chat import services as det

from agentic.checkout_mcp_client import (
    CheckoutMCPError,
    CheckoutSessionNotFoundError,
    CheckoutTimeoutError,
)
from agentic.services import (
    AgentServiceError,
    ProductNotFoundError,
    ShopGatingError,
    VariantGatingError,
    build_storefront_checkout_fallback_url,
    cancel_checkout,
    create_checkout_session,
    get_first_variant_for_product,
    get_user_display_name,
    group_cart_by_shop,
    poll_checkout_status,
    refresh_realtime_for_shortlist,
    validate_variant_realtime,
)
from agentic.storefront_mcp_client import (
    StorefrontMCPError,
    StorefrontTimeoutError,
    VariantUnavailableError,
)
from agentic.ucp_token_manager import UCPTokenError

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])

_MAX_PRODUCTS = int(os.getenv("AGENTIC_MAX_PRODUCTS", "8"))
_MAX_CLARIFY = int(os.getenv("AGENTIC_MAX_CLARIFY", "3"))
_CHAT_HISTORY_LIMIT = int(os.getenv("CHAT_HISTORY_LIMIT", "30"))
_REALTIME_TOP_N = max(1, min(int(os.getenv("AGENTIC_REALTIME_TOP_N", "5")), _MAX_PRODUCTS))

GOOGLE_API_KEY = (os.getenv("GOOGLE_API_KEY") or "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "models/gemini-2.0-flash")
GEMINI_MODEL_FALLBACK = os.getenv("GEMINI_MODEL_FALLBACK", "models/gemini-2.5-flash")

_gemini_client = genai.Client(api_key=GOOGLE_API_KEY) if GOOGLE_API_KEY else None
_LLM_EXECUTOR = ThreadPoolExecutor(max_workers=max(2, int(os.getenv("CHAT_LLM_MAX_WORKERS", "8"))))

# Compatibility globals for runtime hot-reload hooks in main.py.
index = None
product_metadata: Dict[int, Dict[str, Any]] = load_metadata_map()
product_metadata_list: List[Dict[str, Any]] = list(product_metadata.values())
CATALOGUE: Dict[str, Any] = catalogue_snapshot()
AVAILABLE_PRODUCTS_INFO: Dict[str, Any] = {
    "categories": CATALOGUE.get("categories", []),
    "brands": CATALOGUE.get("brands", []),
}


def _sync_catalogue_globals() -> None:
    global product_metadata, product_metadata_list, CATALOGUE, AVAILABLE_PRODUCTS_INFO
    product_metadata = load_metadata_map()
    product_metadata_list = list(product_metadata.values())
    CATALOGUE = catalogue_snapshot()
    AVAILABLE_PRODUCTS_INFO = {
        "categories": CATALOGUE.get("categories", []),
        "brands": CATALOGUE.get("brands", []),
    }


def _run_in_executor(func, *args, **kwargs):
    loop = asyncio.get_running_loop()
    return loop.run_in_executor(_LLM_EXECUTOR, functools.partial(func, *args, **kwargs))


def _extract_json_payload(text: str) -> Any:
    if not text:
        return {}
    text = text.strip()

    fenced = re.search(r"```json\s*(\{.*?\}|\[.*?\])\s*```", text, re.DOTALL)
    raw = fenced.group(1) if fenced else text
    raw = re.sub(r",\s*([}\]])", r"\1", raw)

    try:
        return json.loads(raw)
    except Exception:
        # Fallback: try first object/array span
        obj = re.search(r"(\{.*\}|\[.*\])", raw, re.DOTALL)
        if obj:
            try:
                return json.loads(obj.group(1))
            except Exception:
                return {}
    return {}


def _llm_sync(prompt: str, *, is_json: bool = False, temperature: float = 0.35) -> Any:
    if not _gemini_client:
        return {} if is_json else ""

    for model in filter(None, [GEMINI_MODEL, GEMINI_MODEL_FALLBACK]):
        try:
            resp = _gemini_client.models.generate_content(
                model=model,
                contents=prompt,
                config={"temperature": temperature},
            )
            text = (getattr(resp, "text", None) or "").strip()
            if is_json:
                parsed = _extract_json_payload(text)
                if isinstance(parsed, (dict, list)):
                    return parsed
                continue
            return text
        except Exception as exc:
            logger.warning("LLM error model=%s: %s", model, exc)
    return {} if is_json else ""


async def llm(prompt: str, *, is_json: bool = False, temperature: float = 0.35) -> Any:
    return await _run_in_executor(_llm_sync, prompt, is_json=is_json, temperature=temperature)


async def _mirror_if_needed(text: str, lang: str) -> str:
    if not text:
        return text
    if lang == "English":
        return text
    mirrored = await llm(build_language_mirror_prompt(text, lang), is_json=False, temperature=0.2)
    return (mirrored or "").strip() or text


def _effective_price(variant: Dict[str, Any]) -> Optional[float]:
    value = variant.get("variant_discounted_price")
    if value in (None, "", 0, 0.0):
        value = variant.get("variant_price")
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None


async def _to_products(raw: List[Dict[str, Any]], search_context: str = "") -> List[Product]:
    if not raw:
        return []

    summaries: Dict[str, str] = {}
    summary_prompt = build_summary_prompt(raw, search_context)
    summary_resp = await llm(summary_prompt, is_json=True)
    if isinstance(summary_resp, dict):
        summaries = {str(k): str(v) for k, v in summary_resp.items() if isinstance(v, str)}

    out: List[Product] = []
    for i, item in enumerate(raw, 1):
        p = copy.deepcopy(item)

        variants_out: List[ProductVariant] = []
        for v in p.get("variants", []):
            v_copy = copy.deepcopy(v)
            eff = _effective_price(v_copy)
            if eff is not None:
                v_copy["variant_price"] = eff
            disc = v_copy.get("variant_discounted_price")
            base = v_copy.get("variant_price")
            if disc and base and float(disc) >= float(base):
                v_copy["variant_discounted_price"] = None
                v_copy["variant_compare_at_price"] = None
            elif disc and base:
                v_copy["variant_compare_at_price"] = base
            variants_out.append(
                ProductVariant(**{k: v_copy.get(k) for k in ProductVariant.model_fields})
            )

        gallery = [
            ProductImage(**{k: img.get(k) for k in ProductImage.model_fields})
            for img in p.get("product_images", [])
            if isinstance(img, dict)
        ]

        fallback_summary = (p.get("product_description") or p.get("product_name") or "").strip()
        summary = summaries.get(str(i)) or (fallback_summary[:80] + ("..." if len(fallback_summary) > 80 else ""))

        merged = {
            "product_id": p.get("product_id"),
            "product_name": p.get("product_name"),
            "product_brand": p.get("product_brand") or p.get("brand_name"),
            "product_description": p.get("product_description"),
            "product_shopify_category": p.get("product_shopify_category"),
            "product_custom_category": p.get("product_custom_category"),
            "product_custom_category_hierarchy": p.get("product_custom_category_hierarchy"),
            "product_tags": p.get("product_tags"),
            "product_shopify_id": p.get("product_shopify_id"),
            "product_shop_id": p.get("product_shop_id") or p.get("shop_id"),
            "product_image_url": p.get("product_image_url"),
            "product_rating": p.get("product_rating"),
            "product_brief_summary": summary,
            "pp_score": p.get("pp_score"),
            "pp_purchases": p.get("pp_purchases"),
            "pp_review_count": p.get("pp_review_count"),
            "shop_name": p.get("shop_name"),
            "store_category_name": p.get("store_category_name"),
            "collection_names": p.get("collection_names"),
            "representative_variant_shopify_id": p.get("representative_variant_shopify_id"),
            "variant_min_price": p.get("variant_min_price"),
            "variant_max_price": p.get("variant_max_price"),
            "similarity_score": p.get("score") or p.get("similarity_score"),
            "product_variant": variants_out,
            "product_gallery": gallery,
        }
        out.append(Product(**merged))

    return out


async def _group_products(products: List[Product], search_context: str) -> List[ProductGroup]:
    if not products:
        return []
    if len(products) <= 3:
        label = products[0].product_custom_category or products[0].store_category_name or (search_context.title() or "Results")
        return [ProductGroup(group_label=label, products=products)]

    raw_for_prompt = [
        {
            "product_name": p.product_name,
            "product_custom_category_hierarchy": p.product_custom_category_hierarchy,
            "product_custom_category": p.product_custom_category,
            "variant_min_price": p.variant_min_price,
            "variant_max_price": p.variant_max_price,
            "product_tags": p.product_tags,
        }
        for p in products
    ]

    result = await llm(build_group_prompt(raw_for_prompt, search_context), is_json=True)
    if not isinstance(result, dict) or not isinstance(result.get("groups"), list):
        label = products[0].product_custom_category or products[0].store_category_name or (search_context.title() or "Results")
        return [ProductGroup(group_label=label, products=products)]

    used: set[int] = set()
    groups: List[ProductGroup] = []
    for g in result.get("groups", []):
        if not isinstance(g, dict):
            continue
        label = str(g.get("label") or "Results")
        indices = g.get("product_indices") or []
        grouped: List[Product] = []
        for idx in indices:
            try:
                pi = int(idx) - 1
            except Exception:
                continue
            if 0 <= pi < len(products) and pi not in used:
                used.add(pi)
                grouped.append(products[pi])
        if grouped:
            groups.append(ProductGroup(group_label=label, products=grouped))

    leftovers = [p for i, p in enumerate(products) if i not in used]
    if leftovers:
        label = leftovers[0].product_custom_category or leftovers[0].store_category_name or (search_context.title() or "Results")
        groups.append(ProductGroup(group_label=label, products=leftovers))

    return groups or [ProductGroup(group_label="Results", products=products)]


async def _generate_suggested_questions(
    *,
    session: Dict[str, Any],
    user_message: str,
    reply: str,
    action: str,
) -> List[str]:
    prompt = build_suggested_questions_prompt(
        user_message=user_message,
        reply=reply,
        action=action,
        last_products=session.get("last_products", []),
        cat_options=session.get("catalogue_options", {}),
    )
    result = await llm(prompt, is_json=True)
    if isinstance(result, list):
        return [str(q) for q in result if isinstance(q, str)][:4]
    return []


def _user_profile(current_user: CurrentUser) -> Dict[str, Any]:
    claims = dict(current_user.claims or {})
    profile: Dict[str, Any] = {"gender": None, "age": None, "name": None}

    gender = claims.get("user_gender") or claims.get("gender")
    if isinstance(gender, str) and gender.strip():
        profile["gender"] = gender.strip().lower()

    dob_value = claims.get("user_dob") or claims.get("dob") or claims.get("date_of_birth")
    if dob_value:
        try:
            if isinstance(dob_value, str):
                dob = date.fromisoformat(dob_value[:10])
            elif isinstance(dob_value, date):
                dob = dob_value
            else:
                dob = None
            if dob:
                today = date.today()
                profile["age"] = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
        except Exception:
            pass

    raw_name = (
        claims.get("user_first_name")
        or claims.get("user_name")
        or claims.get("name")
        or claims.get("first_name")
    )
    if isinstance(raw_name, str) and raw_name.strip():
        profile["name"] = raw_name.strip().split()[0]

    return profile


def _fallback_query(session: Dict[str, Any]) -> str:
    parts: List[str] = []
    if session.get("product_context"):
        parts.append(str(session["product_context"]))

    slots = session.get("slots") or {}
    for key in ("brand", "purpose", "color"):
        val = slots.get(key)
        if val:
            parts.append(str(val))

    if slots.get("max_price") is not None:
        parts.append(f"under {slots['max_price']}")

    return " ".join(parts).strip() or "product"


def _as_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except Exception:
        return None


def _yes_confirmation(message: str) -> bool:
    msg = (message or "").lower()
    return bool(re.search(r"\b(yes|yep|yup|confirm|proceed|continue|haan|han|جی|ہاں)\b", msg))


def _cancel_intent(message: str) -> bool:
    msg = (message or "").lower()
    return bool(re.search(r"\b(cancel|stop|abort|no|nahin|nahi)\b", msg))


async def _background_refresh_updates(session_id: str, top_n: int = _REALTIME_TOP_N) -> None:
    session = session_store.get(session_id)
    if not session:
        return

    shortlist = session.get("shortlist") or []
    if not shortlist:
        return

    updates = await refresh_realtime_for_shortlist(shortlist, top_n=top_n)
    latest = session_store.get(session_id) or session
    latest["realtime_updates"] = updates
    session_store.set(session_id, latest)


async def _answer_detail(
    *,
    session: Dict[str, Any],
    lang: str,
    product_id: Optional[int] = None,
    product_name: Optional[str] = None,
) -> str:
    shortlist = det.shortlist_from_session(session)
    chosen: Optional[Dict[str, Any]] = None

    if product_id:
        chosen = next((p for p in shortlist if _as_int(p.get("product_id")) == int(product_id)), None)

    if not chosen and product_name:
        name_norm = det.norm_text(product_name)
        for p in shortlist:
            if name_norm and name_norm in det.norm_text(str(p.get("product_name") or "")):
                chosen = p
                break

    if not chosen and shortlist:
        chosen = shortlist[0]

    if not chosen:
        return "I couldn't determine which product you meant. Please reference #1 or #2."

    merged = merge_row_with_metadata(chosen)
    return await llm(build_product_detail_prompt(merged, lang), is_json=False)


async def _answer_compare(
    *,
    session: Dict[str, Any],
    lang: str,
    product_ids: Optional[List[int]] = None,
    product_names: Optional[List[str]] = None,
) -> str:
    shortlist = det.shortlist_from_session(session)
    selected: List[Dict[str, Any]] = []

    ids = [int(pid) for pid in (product_ids or []) if _as_int(pid) is not None]
    if ids:
        id_set = set(ids)
        selected = [p for p in shortlist if _as_int(p.get("product_id")) in id_set][:2]

    if len(selected) < 2 and product_names:
        for name in product_names:
            name_norm = det.norm_text(name)
            match = next((p for p in shortlist if name_norm and name_norm in det.norm_text(str(p.get("product_name") or ""))), None)
            if match and match not in selected:
                selected.append(match)
            if len(selected) >= 2:
                break

    if len(selected) < 2:
        selected = shortlist[:2]

    if len(selected) < 2:
        return "Please tell me two shortlist items to compare, for example: compare #1 and #2."

    a = merge_row_with_metadata(selected[0])
    b = merge_row_with_metadata(selected[1])
    return await llm(build_compare_prompt(a, b, lang), is_json=False)


async def _handle_add_to_cart(
    *,
    session: Dict[str, Any],
    decision: Dict[str, Any],
) -> Tuple[str, str]:
    shortlist = det.shortlist_from_session(session)

    shop_id = _as_int(decision.get("shop_id"))
    variant_id = decision.get("variant_shopify_id")
    product_shopify_id = decision.get("product_shopify_id")
    product_id = _as_int(decision.get("product_id"))
    quantity = max(1, _as_int(decision.get("quantity")) or 1)

    if not shop_id and product_shopify_id:
        row = next((p for p in shortlist if str(p.get("product_shopify_id")) == str(product_shopify_id)), None)
        if row:
            shop_id = _as_int(row.get("product_shop_id") or row.get("shop_id"))
            variant_id = variant_id or row.get("representative_variant_shopify_id")
            product_id = product_id or _as_int(row.get("product_id"))

    if not shop_id and product_id:
        row = next((p for p in shortlist if _as_int(p.get("product_id")) == product_id), None)
        if row:
            shop_id = _as_int(row.get("product_shop_id") or row.get("shop_id"))
            variant_id = variant_id or row.get("representative_variant_shopify_id")
            product_shopify_id = product_shopify_id or row.get("product_shopify_id")

    if (not shop_id) and shortlist and not product_id and not product_shopify_id:
        row = shortlist[0]
        shop_id = _as_int(row.get("product_shop_id") or row.get("shop_id"))
        variant_id = variant_id or row.get("representative_variant_shopify_id")
        product_shopify_id = row.get("product_shopify_id")
        product_id = _as_int(row.get("product_id"))

    if not shop_id or (not variant_id and not product_shopify_id):
        return "I couldn't identify the item to add. Please use something like 'add #1'.", "ASK"

    try:
        if not variant_id or "ProductVariant/0" in str(variant_id):
            variant_id = await get_first_variant_for_product(str(product_shopify_id))
            if not variant_id:
                raise VariantUnavailableError("No active variants found for this product.")

        await validate_variant_realtime(int(shop_id), str(variant_id))

        cart_items = list(session.get("cart_items") or [])
        existing = next(
            (
                item
                for item in cart_items
                if _as_int(item.get("shop_id")) == int(shop_id)
                and str(item.get("variant_shopify_id")) == str(variant_id)
            ),
            None,
        )
        if existing:
            existing["quantity"] = int(existing.get("quantity", 1)) + quantity
        else:
            cart_items.append(
                {
                    "shop_id": int(shop_id),
                    "product_id": int(product_id) if product_id is not None else None,
                    "variant_shopify_id": str(variant_id),
                    "quantity": quantity,
                }
            )

        session["cart_items"] = cart_items

        grouped = group_cart_by_shop(
            [
                {
                    "shop_id": int(item["shop_id"]),
                    "variant_shopify_id": str(item["variant_shopify_id"]),
                    "quantity": int(item.get("quantity", 1)),
                }
                for item in cart_items
            ]
        )
        if len(grouped) == 1:
            only_shop_id = next(iter(grouped.keys()))
            session["cart"] = {"shop_id": int(only_shop_id), "lines": grouped[only_shop_id]}
        else:
            session["cart"] = {"shop_id": None, "lines": []}

        total_items = sum(int(item.get("quantity", 1)) for item in cart_items)
        return f"Added to cart. You now have {total_items} item(s). Say 'checkout' whenever you're ready.", "ASK"

    except VariantUnavailableError:
        return "Sorry, that item is currently out of stock.", "ASK"
    except (StorefrontTimeoutError, StorefrontMCPError) as exc:
        logger.warning("Storefront realtime validation issue: %s", exc)
        return "I couldn't confirm live availability right now, but your add request is noted.", "ASK"
    except ShopGatingError as exc:
        return str(exc), "ASK"


async def _handle_checkout_confirmation(session: Dict[str, Any]) -> Tuple[str, str, Optional[str], bool]:
    pending = session.get("pending_checkout") or {}
    if not pending:
        return "I don't have a pending checkout to confirm.", "ASK", None, False

    shop_id = int(pending.get("shop_id"))
    lines = list(pending.get("lines") or [])

    try:
        latest_quotes: List[Dict[str, Any]] = []
        for line in lines:
            rt = await validate_variant_realtime(shop_id, str(line["variant_shopify_id"]))
            latest_quotes.append(
                {
                    "variant_shopify_id": str(line["variant_shopify_id"]),
                    "price": rt.get("price"),
                    "currency_code": rt.get("currency_code"),
                    "available_for_sale": rt.get("available_for_sale"),
                }
            )

        unavailable = [q for q in latest_quotes if q.get("available_for_sale") is False]
        if unavailable:
            return "One of your selected items is now out of stock. Please update your cart and try again.", "ASK", None, False

        changed = []
        for line in lines:
            expected = line.get("expected_price")
            current = next(
                (q.get("price") for q in latest_quotes if q["variant_shopify_id"] == line["variant_shopify_id"]),
                None,
            )
            if expected is not None and current is not None and str(expected) != str(current):
                changed.append((line["variant_shopify_id"], expected, current))

        if changed:
            change_str = "; ".join(f"{vid}: {old} -> {new}" for vid, old, new in changed[:3])
            pending["latest_validation"] = latest_quotes
            session["pending_checkout"] = pending
            return (
                f"Price changed since shortlist refresh ({change_str}). Please confirm checkout again.",
                "CONFIRM_CHECKOUT",
                None,
                True,
            )

        result = await create_checkout_session(
            shop_id=shop_id,
            lines=lines,
            idempotency_key=pending.get("idempotency_key"),
        )

        pending.update(result)
        session["pending_checkout"] = pending
        queue = list(session.get("pending_checkout_queue") or [])

        reply = (
            "Your checkout is ready. Continue securely in the merchant checkout. "
            "Cercle never handles your payment credentials."
        )
        if queue:
            reply += " After this checkout, come back and say 'checkout' to process the next shop."
        return reply, "REDIRECT_TO_CHECKOUT", result.get("continue_url"), False

    except (ShopGatingError, VariantGatingError) as exc:
        return f"I couldn't process this checkout: {exc}", "ASK", None, False
    except UCPTokenError as exc:
        logger.error("Checkout service credentials issue: %s", exc)
        return "Checkout service isn't configured right now. Please contact support.", "ASK", None, False
    except CheckoutTimeoutError as exc:
        logger.error("Checkout timeout: %s", exc)
        return "The checkout service is taking too long. Please try again.", "ASK", None, True
    except CheckoutMCPError as exc:
        logger.error("Checkout MCP error: %s", exc)
        msg = str(exc).lower()
        if "authenticationfailed" in msg or "access disabled" in msg:
            try:
                fallback_url = await build_storefront_checkout_fallback_url(shop_id, lines)
                return (
                    "Checkout MCP is unavailable for this shop, so I opened secure merchant checkout directly.",
                    "REDIRECT_TO_CHECKOUT",
                    fallback_url,
                    False,
                )
            except Exception as fb_exc:
                logger.error("Fallback checkout URL generation failed: %s", fb_exc)
        if "password page" in msg or "redirect" in msg:
            return (
                "I can't open checkout for this shop right now because the storefront is restricted.",
                "ASK",
                None,
                True,
            )
        return "I couldn't create the checkout right now. Please try again in a moment.", "ASK", None, True


@router.post("/api/internal/reload-index")
async def reload_index() -> Dict[str, Any]:
    try:
        state = reload_index_state()
        _sync_catalogue_globals()
        return {"status": "success", "items": int(state.get("vectors") or 0)}
    except Exception as exc:
        logger.error("Index reload failed: %s", exc)
        raise HTTPException(status_code=500, detail="Reload failed")


@router.post("/api/chat/refresh", response_model=UnifiedRefreshResponse)
@router.post("/api/agent/refresh", response_model=UnifiedRefreshResponse)
async def refresh_shortlist(
    payload: UnifiedRefreshRequest,
    current_user: CurrentUser = Depends(get_current_user),
) -> UnifiedRefreshResponse:
    session = session_store.get(payload.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    if int(session.get("user_id") or 0) != int(current_user.user_id):
        raise HTTPException(status_code=403, detail="Forbidden")

    top_n = max(1, min(int(payload.top_n or _REALTIME_TOP_N), _MAX_PRODUCTS))
    shortlist = session.get("shortlist") or []
    updates = await refresh_realtime_for_shortlist(shortlist, top_n=top_n)
    session["realtime_updates"] = updates
    session_store.set(payload.session_id, session)
    return UnifiedRefreshResponse(session_id=payload.session_id, updates=updates)


@router.post("/api/chat", response_model=UnifiedResponse)
@router.post("/chat", response_model=UnifiedResponse)
@router.post("/api/agent/chat", response_model=UnifiedResponse)
async def chat(
    request: Request,
    payload: UnifiedChatRequest,
    current_user: CurrentUser = Depends(get_current_user),
) -> UnifiedResponse:
    from security.rate_limit import rate_limit_key_for_request, rate_limit_or_429

    rate_limit_or_429(
        request,
        key=rate_limit_key_for_request(request, prefix="chat", user_id=current_user.user_id),
        limit=int(os.getenv("CHAT_RPM", "60") or "60"),
        window_seconds=60,
    )

    user_profile = _user_profile(current_user)
    user_name = user_profile.get("name")
    if not user_name:
        try:
            user_name = await get_user_display_name(int(current_user.user_id))
        except Exception:
            user_name = None

    session_id, session = get_or_create_session(
        session_id=payload.session_id,
        user_profile=user_profile,
        user_name=user_name,
        user_id=current_user.user_id,
    )
    if user_name and not session.get("user_name"):
        session["user_name"] = user_name

    message = (payload.message or "").strip()
    ctx = payload.context

    if not message:
        greeting = det.time_greeting()
        display_name = f" {session.get('user_name')}" if session.get("user_name") else ""
        reply = f"{greeting}{display_name}! I'm Cercle, your shopping assistant. What are you looking for today?"
        session["greeted"] = True
        session_store.set(session_id, session)
        return UnifiedResponse(session_id=session_id, reply=reply, action="GREET")

    session["history"].append({"role": "user", "parts": [message]})
    session["history"] = session["history"][-_CHAT_HISTORY_LIMIT:]

    # 1) deterministic slot extraction
    det.extract_slots(message, session)

    # 2) language detection
    detected_lang = detect_language(message)
    session["detected_lang"] = detected_lang

    # Precompute catalogue options for known context (DB-backed).
    if session.get("product_context") and not session.get("catalogue_options"):
        session["catalogue_options"] = await catalogue_options_for_product(str(session["product_context"]))

    # Confirmation / cancellation gates for pending checkout.
    if session.get("pending_checkout"):
        if ctx.pending_action == "cancel_checkout" or _cancel_intent(message):
            pending = session.get("pending_checkout") or {}
            if pending.get("checkout_session_id"):
                try:
                    await cancel_checkout(
                        int(pending.get("shop_id")),
                        str(pending.get("checkout_session_id")),
                    )
                except Exception as exc:
                    logger.warning("cancel_checkout non-fatal error: %s", exc)
            session["pending_checkout"] = None
            session["pending_checkout_queue"] = []
            reply = await _mirror_if_needed("Checkout cancelled. Let me know if you want to keep shopping.", detected_lang)
            session["history"].append({"role": "model", "parts": [reply]})
            session_store.set(session_id, session)
            return UnifiedResponse(session_id=session_id, reply=reply, action="DONE")

        if ctx.pending_action == "checkout" and not (ctx.confirmed or _yes_confirmation(message)):
            pending = session.get("pending_checkout") or {}
            reply = (
                f"To confirm: I'll create a checkout for {len(pending.get('lines', []))} item(s) "
                f"from shop #{pending.get('shop_id')}. Reply yes to proceed or cancel to stop."
            )
            reply = await _mirror_if_needed(reply, detected_lang)
            session_store.set(session_id, session)
            return UnifiedResponse(
                session_id=session_id,
                reply=reply,
                action="CONFIRM_CHECKOUT",
                requires_confirmation=True,
            )

        if ctx.pending_action == "checkout" and (ctx.confirmed or _yes_confirmation(message)):
            reply, action, continue_url, requires_confirmation = await _handle_checkout_confirmation(session)
            reply = await _mirror_if_needed(reply, detected_lang)
            session["history"].append({"role": "model", "parts": [reply]})
            session["history"] = session["history"][-_CHAT_HISTORY_LIMIT:]
            session_store.set(session_id, session)
            return UnifiedResponse(
                session_id=session_id,
                reply=reply,
                action=action,
                continue_url=continue_url,
                requires_confirmation=requires_confirmation,
            )

    # 3) context detection
    detected_category = det.detect_category_from_text(message)
    derived_context = det.derive_product_context(message)
    if detected_category:
        derived_context = detected_category

    # 4) shortlist action parsing
    shortlist = det.shortlist_from_session(session)
    decision: Dict[str, Any] = {}
    parsed_compare = det.parse_shortlist_compare_request(message, shortlist)
    parsed_detail = det.parse_shortlist_detail_request(message, shortlist)
    parsed_add = det.parse_shortlist_add_request(message, shortlist)
    parsed_buy = det.parse_buy_from_shortlist(message, shortlist)

    if parsed_compare:
        decision = parsed_compare
    elif parsed_detail:
        decision = parsed_detail
    elif parsed_add:
        decision = parsed_add
    elif parsed_buy:
        decision = {"action": "ADD_TO_CART", "reply": "", **parsed_buy}

    # 5) checkout intent detection
    if not decision and det.looks_like_checkout_request(message):
        decision = {"action": "REQUEST_CHECKOUT", "reply": ""}
    if not decision and det.looks_like_checkout_status_request(message):
        decision = {"action": "CONFIRM_CHECKOUT_STATUS", "reply": ""}

    # 6) show-more detection
    show_more = det.is_show_more_request(message)
    if not decision and show_more and session.get("last_search_query"):
        decision = {"action": "SHOW_MORE_RESULTS", "reply": ""}

    # 7) topic switch handling
    if (
        not show_more
        and session.get("product_context")
        and derived_context
        and det.is_topic_switch(session.get("product_context"), derived_context, message)
    ):
        session["product_context"] = derived_context
        session["asked_questions"] = []
        session["asked_question_keys"] = []
        session["asked_dimensions"] = []
        session["slots"] = {}
        session["shortlist"] = []
        session["last_products"] = []
        session["comparison_products"] = []
        session["last_search_query"] = None
        session["last_search_filters"] = {}
        session["search_page"] = 0
        session["catalogue_options"] = {}
        det.extract_slots(message, session)

    if not session.get("product_context") and derived_context:
        session["product_context"] = derived_context
    if detected_category:
        session["product_context"] = detected_category

    # 8) sufficient-info gate
    if not decision and session.get("product_context"):
        should_search = (
            det.has_sufficient_info(message, session.get("slots", {}), session.get("product_context"))
            or bool(re.search(r"\b(show|find|search|options?|products?|results?)\b", message.lower()))
            or message.isdigit()
            or len(session.get("asked_questions", [])) >= _MAX_CLARIFY
        )
        if should_search:
            decision = {
                "action": "SEARCH_AND_DISPLAY",
                "search_query": session.get("product_context") or derived_context or message,
                "reply": "",
            }

    # 9) deterministic clarifying question selection
    if not decision and session.get("product_context"):
        question = det.next_clarifying_question(session, message)
        if question and len(session.get("asked_questions", [])) < _MAX_CLARIFY:
            decision = {
                "action": "ASK_QUESTION",
                "question_to_ask": question,
                "reply": question,
            }
        else:
            decision = {
                "action": "SEARCH_AND_DISPLAY",
                "search_query": session.get("product_context") or derived_context or message,
                "reply": "",
            }

    # 10) LLM fallback for complex reasoning only
    if not decision:
        if session.get("product_context") and not session.get("catalogue_options"):
            session["catalogue_options"] = await catalogue_options_for_product(str(session["product_context"]))

        llm_decision = await llm(
            build_decision_prompt(
                user_message=message,
                session=session,
                catalogue=CATALOGUE,
                cat_options=session.get("catalogue_options") or {},
                rich_product_context=det.build_rich_product_context(session),
            ),
            is_json=True,
        )
        if isinstance(llm_decision, dict):
            decision = llm_decision
        else:
            decision = {"action": "GENERAL_REPLY", "reply": "How can I help you shop today?"}

    action = str(decision.get("action") or "GENERAL_REPLY").upper()
    reply = str(decision.get("reply") or "").strip()
    products_out: List[Product] = []
    groups_out: List[ProductGroup] = []
    continue_url: Optional[str] = None
    requires_confirmation = False
    response_action = "IDLE"

    # Apply LLM session delta fields where provided.
    updated_slots = decision.get("updated_slots") if isinstance(decision.get("updated_slots"), dict) else {}
    if updated_slots:
        session.setdefault("slots", {}).update(updated_slots)
    new_ctx = decision.get("product_context")
    if isinstance(new_ctx, str) and new_ctx.strip():
        session["product_context"] = new_ctx.strip()
    dims_to_add = decision.get("dims_to_add_to_asked") if isinstance(decision.get("dims_to_add_to_asked"), list) else []
    if dims_to_add:
        existing_dims = set(session.get("asked_dimensions", []))
        for dim in dims_to_add:
            d = str(dim).strip()
            if d and d not in existing_dims:
                session.setdefault("asked_dimensions", []).append(d)
                existing_dims.add(d)

    if action in ("SEARCH", "SEARCH_AND_DISPLAY"):
        query = str(decision.get("search_query") or _fallback_query(session)).strip()
        filters = session.get("slots") or {}

        if session.get("product_context") and not session.get("catalogue_options"):
            session["catalogue_options"] = await catalogue_options_for_product(str(session["product_context"]))

        rows, enriched = await unified_search(
            query=query,
            min_price=float(filters.get("min_price")) if filters.get("min_price") is not None else None,
            max_price=float(filters.get("max_price")) if filters.get("max_price") is not None else None,
            brand=str(filters.get("brand")) if filters.get("brand") else None,
            shop_id=_as_int(filters.get("shop_id")),
            limit=_MAX_PRODUCTS,
            strict_max_limit=True,
        )

        if rows:
            products_out = await _to_products(enriched, search_context=query)
            groups_out = await _group_products(products_out, search_context=query)
            session["shortlist"] = rows
            session["last_products"] = det.session_products(products_out, rows)
            session["last_search_query"] = query
            session["last_search_filters"] = {
                "min_price": filters.get("min_price"),
                "max_price": filters.get("max_price"),
                "brand": filters.get("brand"),
                "shop_id": filters.get("shop_id"),
            }
            session["search_page"] = 1
            session["realtime_updates"] = []
            response_action = "SHOW_PRODUCTS"

            if not reply:
                reply = f"Here are the top matches for {query}."

            # Preserve context but clear transient slot asks after results.
            session["asked_questions"] = []
            session["asked_question_keys"] = []

            try:
                asyncio.create_task(_background_refresh_updates(session_id, top_n=min(len(rows), _REALTIME_TOP_N)))
            except Exception as exc:
                logger.debug("Background realtime refresh scheduling failed: %s", exc)
        else:
            response_action = "ASK"
            reply = reply or f"I couldn't find anything for '{query}'. Try a broader query or adjust filters."
            session["shortlist"] = []
            session["last_products"] = []

    elif action == "SHOW_MORE_RESULTS":
        query = str(session.get("last_search_query") or "").strip()
        filters = session.get("last_search_filters") or {}

        if not query:
            response_action = "ASK"
            reply = "Tell me what you'd like to see more of."
        else:
            next_page = int(session.get("search_page") or 1) + 1
            fetch_limit = next_page * _MAX_PRODUCTS
            rows, enriched = await unified_search(
                query=query,
                min_price=float(filters.get("min_price")) if filters.get("min_price") is not None else None,
                max_price=float(filters.get("max_price")) if filters.get("max_price") is not None else None,
                brand=str(filters.get("brand")) if filters.get("brand") else None,
                shop_id=_as_int(filters.get("shop_id")),
                limit=fetch_limit,
                strict_max_limit=False,
            )
            start = (next_page - 1) * _MAX_PRODUCTS
            page_rows = rows[start : start + _MAX_PRODUCTS]
            page_enriched = enriched[start : start + _MAX_PRODUCTS]

            if page_rows:
                products_out = await _to_products(page_enriched, search_context=query)
                groups_out = await _group_products(products_out, search_context=query)
                session["shortlist"] = page_rows
                session["last_products"] = det.session_products(products_out, page_rows)
                session["search_page"] = next_page
                response_action = "SHOW_PRODUCTS"
                reply = reply or "Here are more relevant options."
            else:
                response_action = "ASK"
                reply = reply or "I've already shown the best currently available options."

    elif action in ("VIEW_PRODUCT", "PRODUCT_DETAIL"):
        product_id = _as_int(decision.get("product_id"))
        product_name = decision.get("product_name_for_detail")
        detail_reply = await _answer_detail(
            session=session,
            lang=detected_lang,
            product_id=product_id,
            product_name=str(product_name) if product_name else None,
        )
        reply = reply or detail_reply
        response_action = "PRODUCT_DETAIL"

    elif action == "COMPARE_PRODUCTS":
        ids = [_as_int(x) for x in (decision.get("product_ids") or [])]
        ids = [x for x in ids if x is not None]
        names = decision.get("products_to_compare") if isinstance(decision.get("products_to_compare"), list) else []
        compare_reply = await _answer_compare(
            session=session,
            lang=detected_lang,
            product_ids=[int(x) for x in ids],
            product_names=[str(n) for n in names if isinstance(n, str)],
        )
        reply = reply or compare_reply
        response_action = "COMPARE_PRODUCTS"

    elif action == "ANSWER_INLINE":
        rich_ctx = det.build_rich_product_context(session)
        if not reply:
            reply = await llm(build_inline_answer_prompt(message, rich_ctx, detected_lang), is_json=False)
        response_action = "ANSWER_INLINE"

    elif action == "ADD_TO_CART":
        reply, response_action = await _handle_add_to_cart(session=session, decision=decision)

    elif action == "REQUEST_CHECKOUT":
        cart_items = list(session.get("cart_items") or [])
        if not cart_items:
            legacy_cart = session.get("cart") or {"shop_id": None, "lines": []}
            if legacy_cart.get("shop_id") and legacy_cart.get("lines"):
                cart_items = [
                    {
                        "shop_id": int(legacy_cart["shop_id"]),
                        "variant_shopify_id": str(line["variant_shopify_id"]),
                        "quantity": int(line.get("quantity", 1)),
                    }
                    for line in legacy_cart.get("lines", [])
                ]

        if not cart_items:
            response_action = "ASK"
            reply = "Your cart is empty. Add an item first, then ask for checkout."
        else:
            grouped = group_cart_by_shop(cart_items)
            ordered_shop_ids = list(grouped.keys())
            first_shop = int(ordered_shop_ids[0])
            realtime_map = {
                str(u.get("variant_shopify_id")): u.get("realtime_price")
                for u in (session.get("realtime_updates") or [])
                if isinstance(u, dict)
            }

            first_lines = []
            for line in grouped[first_shop]:
                entry = {
                    "variant_shopify_id": str(line["variant_shopify_id"]),
                    "quantity": int(line.get("quantity", 1)),
                }
                expected_price = realtime_map.get(entry["variant_shopify_id"])
                if expected_price is not None:
                    entry["expected_price"] = expected_price
                first_lines.append(entry)

            queue: List[Dict[str, Any]] = []
            for sid in ordered_shop_ids[1:]:
                lines = [
                    {
                        "variant_shopify_id": str(l["variant_shopify_id"]),
                        "quantity": int(l.get("quantity", 1)),
                        **(
                            {"expected_price": realtime_map.get(str(l["variant_shopify_id"]))}
                            if realtime_map.get(str(l["variant_shopify_id"])) is not None
                            else {}
                        ),
                    }
                    for l in grouped[sid]
                ]
                queue.append({"shop_id": int(sid), "lines": lines})

            session["pending_checkout"] = {
                "shop_id": first_shop,
                "lines": first_lines,
                "idempotency_key": str(uuid4()),
                "checkout_session_id": None,
                "continue_url": None,
            }
            session["pending_checkout_queue"] = queue

            total_items = sum(int(item.get("quantity", 1)) for item in cart_items)
            if queue:
                reply = (
                    f"I'll checkout store-by-store. Starting with shop #{first_shop} for {total_items} item(s). "
                    "Confirm to proceed."
                )
            else:
                reply = f"Checkout summary: {total_items} item(s) from shop #{first_shop}. Confirm to proceed."
            response_action = "CONFIRM_CHECKOUT"
            requires_confirmation = True

    elif action == "CONFIRM_CHECKOUT_STATUS":
        pending = session.get("pending_checkout") or {}
        if pending.get("checkout_session_id"):
            try:
                status = await poll_checkout_status(
                    shop_id=int(pending["shop_id"]),
                    checkout_session_id=str(pending["checkout_session_id"]),
                )
                state = str(status.get("status") or "pending")
                if state == "completed":
                    reply = "Your checkout is completed."
                    response_action = "DONE"
                elif state == "cancelled":
                    reply = "This checkout has been cancelled."
                    response_action = "DONE"
                else:
                    reply = "Checkout is still pending."
                    response_action = "CONFIRM_CHECKOUT_STATUS"
            except CheckoutSessionNotFoundError:
                reply = "I couldn't find that checkout session anymore."
                response_action = "ASK"
            except Exception:
                reply = "I couldn't fetch checkout status right now."
                response_action = "ASK"
        else:
            reply = "There is no active checkout session yet."
            response_action = "ASK"

    elif action == "HANDLE_UNAVAILABLE":
        reply = reply or "I couldn't find that exact product right now. I can suggest alternatives if you share your budget."
        response_action = "ASK"

    elif action == "ASK_QUESTION":
        if not reply:
            reply = str(decision.get("question_to_ask") or "")
        if not reply:
            reply = det.next_clarifying_question(session, message) or "What budget should I target?"
        session.setdefault("asked_questions", []).append(reply)
        response_action = "ASK"

    else:  # GENERAL_REPLY / GREET / fallback
        if not reply:
            display_name = f" {session.get('user_name')}" if session.get("user_name") else ""
            reply = f"{det.time_greeting()}{display_name}! What can I help you find today?"
        response_action = "GENERAL_REPLY"

    # Keep language mirrored for deterministic branches.
    reply = await _mirror_if_needed(reply, detected_lang)

    suggested_questions = await _generate_suggested_questions(
        session=session,
        user_message=message,
        reply=reply,
        action=response_action,
    )

    session["history"].append({"role": "model", "parts": [reply]})
    session["history"] = session["history"][-_CHAT_HISTORY_LIMIT:]
    session["greeted"] = True
    session_store.set(session_id, session)

    return UnifiedResponse(
        session_id=session_id,
        reply=reply,
        action=response_action,
        products=products_out,
        product_groups=groups_out,
        suggested_questions=suggested_questions,
        continue_url=continue_url,
        requires_confirmation=requires_confirmation,
    )
