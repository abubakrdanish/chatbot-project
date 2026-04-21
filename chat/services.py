from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from chat.models import Product

_CONTEXT_STOPWORDS = {
    "i", "me", "my", "want", "need", "show", "find", "search", "for", "a", "an", "the",
    "please", "to", "buy", "purchase", "get", "looking", "look", "under", "over", "below",
    "above", "max", "min", "rs", "price", "budget", "of", "and",
    "am", "is", "are", "was", "were", "be", "been", "being", "like", "d", "m", "im",
    "related", "purpose", "actually", "just", "kindly", "can", "could", "would", "should",
    "it", "this", "that", "as", "at", "on", "in",
    "brand", "preferred", "favorite", "favourite", "range", "specs", "spec",
    "color", "colour",
    "add", "cart", "tell", "more", "about", "compare", "comparison", "details", "detail",
    "showing", "options", "products", "results",
}

_COLOR_TOKENS = {
    "black", "white", "blue", "red", "green", "grey", "gray", "beige", "cream",
    "brown", "pink", "maroon", "navy", "mustard", "purple", "silver", "gold",
}

_PURPOSE_TOKENS = {
    "gaming", "office", "work", "study", "casual", "formal", "wedding", "party",
    "travel", "running", "sports", "daily", "college", "school",
}

_SHOW_MORE_PATTERNS = [
    r"\bshow\s+more\b",
    r"\bmore\s+options\b",
    r"\bmore\s+products\b",
    r"\bnext\s+options\b",
    r"\banother\s+options?\b",
    r"\bwhat\s+else\b",
]

_CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "laptop": ["laptop", "macbook", "ultrabook", "thinkpad", "elitebook", "notebook pc"],
    "phone": ["phone", "smartphone", "mobile", "iphone", "android"],
    "earbuds": ["earbuds", "airpods", "tws", "earphones", "buds", "handsfree"],
    "shoes": ["shoes", "sneakers", "joggers", "sandals", "chappal", "footwear"],
}

_CATEGORY_QUESTIONS: Dict[str, List[Tuple[str, str]]] = {
    "laptop": [
        ("max_price", "Laptop budget kya rakhna hai?"),
        ("purpose", "Office use chahiye ya gaming ke liye?"),
        ("brand", "Koi preferred laptop brand?"),
    ],
    "phone": [
        ("max_price", "Phone ka budget range kya hai?"),
        ("condition", "New phone chahiye ya used/refurbished bhi chalega?"),
        ("brand", "Koi preferred phone brand?"),
    ],
    "default": [
        ("max_price", "Aapka budget range kya hai?"),
        ("brand", "Koi preferred brand?"),
        ("purpose", "Kis use-case ke liye chahiye?"),
    ],
}

_SHORTLIST_INDEX_RE = re.compile(r"#\s*(\d+)")


def norm_text(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", (value or "").lower())).strip()


def extract_slots(message: str, session: Dict[str, Any]) -> None:
    msg = (message or "").lower().strip()
    slots = session.setdefault("slots", {})

    if msg.isdigit():
        slots["max_price"] = int(msg)
        return

    budget_patterns = [
        r"(?:under|below|<=?|less than|max)\s*(?:rs\.?\s*)?(\d+k|\d+)",
        r"(?:budget|range)\s*(?:of|is)?\s*(?:rs\.?\s*)?(\d+k|\d+)",
    ]
    for pat in budget_patterns:
        m = re.search(pat, msg)
        if not m:
            continue
        try:
            slots["max_price"] = int(m.group(1).replace("k", "000"))
        except Exception:
            pass

    min_budget_patterns = [r"(?:above|over|>=?|more than|min)\s*(?:rs\.?\s*)?(\d+k|\d+)"]
    for pat in min_budget_patterns:
        m = re.search(pat, msg)
        if not m:
            continue
        try:
            slots["min_price"] = int(m.group(1).replace("k", "000"))
        except Exception:
            pass

    brand_match = re.search(
        r"\b(?:preferred|favorite|favourite)?\s*brand\s*(?:is|=|:)?\s*([a-z0-9][a-z0-9\s&\-\._]{1,40})",
        msg,
    )
    if brand_match:
        brand_value = re.sub(r"\s+", " ", brand_match.group(1)).strip(" .,:;")
        if brand_value:
            slots["brand"] = brand_value

    color_match = re.search(r"\b(?:color|colour)\s*(?:is|=|:)?\s*([a-z]+)\b", msg)
    if color_match:
        slots["color"] = color_match.group(1).strip().lower()
    else:
        for color in _COLOR_TOKENS:
            if re.search(rf"\b{re.escape(color)}\b(?:\s+in\s+(?:color|colour))?", msg):
                slots["color"] = color
                break

    for purpose in _PURPOSE_TOKENS:
        if re.search(rf"\b{re.escape(purpose)}\b", msg):
            slots["purpose"] = purpose
            break


def detect_category_from_text(text: str) -> Optional[str]:
    msg = norm_text(text)
    if not msg:
        return None
    for category, keywords in _CATEGORY_KEYWORDS.items():
        for kw in keywords:
            if re.search(rf"\b{re.escape(kw)}\b", msg):
                return category
    return None


def derive_product_context(message: str) -> str:
    msg = (message or "").lower().strip()
    if not msg or msg.isdigit():
        return ""

    detected = detect_category_from_text(msg)
    if detected:
        return detected

    msg = re.sub(r"\b(?:i\s*(?:would|'d)?\s*like\s*to|i\s*need|i\s*want|i\s*am|i'm)\b", " ", msg)
    msg = re.sub(r"(?:under|below|<=?|less than|max|above|over|>=?|more than|min)\s*(?:rs\.?\s*)?\d+k?", " ", msg)
    msg = re.sub(r"[^a-z0-9\s]", " ", msg)
    tokens = [t for t in msg.split() if t and t not in _CONTEXT_STOPWORDS and not t.isdigit()]
    return " ".join(tokens[:4]).strip()


def shortlist_from_session(session: Dict[str, Any]) -> List[Dict[str, Any]]:
    items = session.get("shortlist") or []
    return [p for p in items if isinstance(p, dict)]


def shortlist_item_by_index(shortlist: List[Dict[str, Any]], index_1_based: int) -> Optional[Dict[str, Any]]:
    idx = int(index_1_based) - 1
    if idx < 0 or idx >= len(shortlist):
        return None
    return shortlist[idx]


def parse_shortlist_indices(message: str) -> List[int]:
    return [int(m) for m in _SHORTLIST_INDEX_RE.findall(message or "")]


def parse_shortlist_detail_request(message: str, shortlist: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not re.search(r"\b(detail|details|show|view|spec|specs|variant|variants|first|second|third)\b", message or "", flags=re.IGNORECASE):
        return None

    indices = parse_shortlist_indices(message)
    if not indices:
        words = norm_text(message).split()
        if "first" in words:
            indices = [1]
        elif "second" in words:
            indices = [2]
        elif "third" in words:
            indices = [3]

    if len(indices) != 1:
        return None

    selected = shortlist_item_by_index(shortlist, indices[0])
    if not selected:
        return None
    return {
        "action": "VIEW_PRODUCT",
        "product_id": int(selected.get("product_id")),
        "reply": "",
    }


def parse_shortlist_compare_request(message: str, shortlist: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not re.search(r"\b(compare|comparison|vs|versus)\b", message or "", flags=re.IGNORECASE):
        return None

    indices = parse_shortlist_indices(message)
    if len(indices) < 2:
        return None

    first = shortlist_item_by_index(shortlist, indices[0])
    second = shortlist_item_by_index(shortlist, indices[1])
    if not first or not second:
        return None

    return {
        "action": "COMPARE_PRODUCTS",
        "product_ids": [int(first.get("product_id")), int(second.get("product_id"))],
        "reply": "",
    }


def parse_shortlist_add_request(message: str, shortlist: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not re.search(r"\b(buy|purchase|add(?:\s+to\s+cart)?|cart)\b", message or "", flags=re.IGNORECASE):
        return None

    indices = parse_shortlist_indices(message)
    if len(indices) != 1:
        return None

    selected = shortlist_item_by_index(shortlist, indices[0])
    if not selected:
        return None

    quantity = 1
    qty_match = re.search(r"\b(?:buy|add|purchase)\s+(\d+)\b", message or "", flags=re.IGNORECASE)
    if qty_match:
        quantity = max(1, int(qty_match.group(1)))

    return {
        "action": "ADD_TO_CART",
        "shop_id": int(selected.get("product_shop_id") or selected.get("shop_id") or 0),
        "product_shopify_id": selected.get("product_shopify_id"),
        "variant_shopify_id": selected.get("representative_variant_shopify_id"),
        "quantity": quantity,
        "product_id": int(selected.get("product_id")),
        "reply": "",
    }


def parse_buy_from_shortlist(message: str, shortlist: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not shortlist:
        return None
    msg = message.strip()
    if not re.search(r"\b(buy|purchase|get|add(?:\s+to\s+cart)?)\b", msg, flags=re.IGNORECASE):
        return None

    quantity = 1
    qty_match = re.search(r"\b(?:buy|add|get|purchase)\s+(\d+)\b", msg, flags=re.IGNORECASE)
    if qty_match:
        quantity = max(1, int(qty_match.group(1)))

    cleaned = re.sub(r"^(?:i\s*(?:would|'d)?\s*like\s*to|i\s*want\s*to|please|kindly)\s+", " ", msg, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:buy|purchase|get|add(?:\s+to\s+cart)?)\b", " ", cleaned, flags=re.IGNORECASE)
    query = norm_text(cleaned)

    if not query:
        return None

    q_tokens = [t for t in query.split() if t]
    best: Optional[Tuple[int, Dict[str, Any]]] = None
    for product in shortlist:
        name_norm = norm_text(str(product.get("product_name", "")))
        score = 0
        if query in name_norm:
            score += 100
        score += sum(1 for t in q_tokens if t in name_norm)
        if score > 0 and (best is None or score > best[0]):
            best = (score, product)

    if not best:
        return None

    product = best[1]
    shop_id = int(product.get("product_shop_id") or product.get("shop_id") or 0)
    variant_id = product.get("representative_variant_shopify_id")
    if not shop_id or not variant_id:
        return None

    return {
        "shop_id": shop_id,
        "product_shopify_id": product.get("product_shopify_id"),
        "variant_shopify_id": str(variant_id),
        "quantity": quantity,
        "product_id": product.get("product_id"),
    }


def looks_like_checkout_request(message: str) -> bool:
    msg = (message or "").lower()
    return bool(re.search(r"\b(checkout|check\s*out|proceed|place order|buy now)\b", msg))


def looks_like_checkout_status_request(message: str) -> bool:
    msg = (message or "").lower()
    return bool(re.search(r"\b(status|order status|checkout status|paid\?|completed\?)\b", msg))


def is_show_more_request(message: str) -> bool:
    msg = (message or "").strip().lower()
    if not msg:
        return False
    return any(re.search(pat, msg) for pat in _SHOW_MORE_PATTERNS)


def is_topic_switch(old_context: Optional[str], new_context: Optional[str], message: str) -> bool:
    if not old_context or not new_context:
        return False

    msg = norm_text(message)
    if re.search(r"#\s*\d+", message or ""):
        return False
    if re.search(r"\b(brand|preferred|favorite|favourite|budget|price|under|over|below|above|max|min|color|colour|size)\b", msg):
        if not re.search(r"\b(need|want|looking|look|find|search|show|instead|switch|change)\b", msg):
            return False

    old_norm = norm_text(old_context)
    new_norm = norm_text(new_context)
    if not old_norm or not new_norm or old_norm == new_norm:
        return False

    old_tokens = set(old_norm.split())
    new_tokens = set(new_norm.split())
    overlap = old_tokens & new_tokens
    return len(overlap) == 0 and len(msg.split()) >= 2


def has_sufficient_info(message: str, slots: Dict[str, Any], product_context: Optional[str]) -> bool:
    msg = (message or "").lower()
    category = detect_category_from_text(product_context or msg or "") or "default"

    # Budget-first gate for high-variance categories.
    if category in {"laptop", "phone"}:
        if slots.get("min_price") is None and slots.get("max_price") is None:
            return False

    score = 0
    if product_context and product_context.strip():
        score += 1
    if slots.get("min_price") is not None or slots.get("max_price") is not None:
        score += 1
    if slots.get("brand"):
        score += 1
    if slots.get("color"):
        score += 1
    if any(c in msg for c in _COLOR_TOKENS):
        score += 1
    if any(p in msg for p in _PURPOSE_TOKENS):
        score += 1
    if re.search(r"\b(i[3579]|ryzen|ram|gb|tb|inch|size|xl|xxl|m|l|s)\b", msg):
        score += 1
    return score >= 2


def next_clarifying_question(session: Dict[str, Any], message: str) -> Optional[str]:
    slots = session.get("slots", {})
    category = detect_category_from_text(session.get("product_context") or message or "") or "default"
    plan = _CATEGORY_QUESTIONS.get(category, _CATEGORY_QUESTIONS["default"])
    asked_keys = set(session.get("asked_question_keys") or [])
    msg = (message or "").lower()

    for key, question in plan:
        if key in asked_keys:
            continue
        if key in ("max_price", "min_price") and (
            slots.get("max_price") is not None or slots.get("min_price") is not None or msg.isdigit()
        ):
            continue
        if key == "brand" and slots.get("brand"):
            continue
        if key == "purpose" and (slots.get("purpose") or any(p in msg for p in _PURPOSE_TOKENS)):
            continue

        session.setdefault("asked_question_keys", []).append(key)
        return question

    return None


def time_greeting(hour: Optional[int] = None) -> str:
    if hour is None:
        from datetime import datetime

        hour = datetime.now().hour
    if 5 <= hour < 12:
        return "Good morning"
    if 12 <= hour < 17:
        return "Good afternoon"
    return "Good evening"


def build_rich_product_context(session: Dict[str, Any]) -> str:
    last = session.get("last_products", [])
    if not last:
        return "(no products currently shown)"

    lines = []
    for i, p in enumerate(last, 1):
        desc = (p.get("description") or "")[:300]
        price = p.get("price")
        price_str = f"PKR {int(price):,}" if isinstance(price, (int, float)) else "N/A"
        lines.append(
            f"{i}. {p.get('name')} | brand={p.get('brand')} | shop={p.get('shop')} | price={price_str}\n"
            f"   summary={p.get('summary')}\n"
            f"   tags={p.get('tags')}\n"
            f"   desc={desc}"
        )
    return "\n".join(lines)


def session_products(products: List[Product], shortlist: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_id = {int(p.get("product_id") or 0): p for p in shortlist if p.get("product_id")}

    out: List[Dict[str, Any]] = []
    for p in products:
        first_price = None
        for v in p.product_variant:
            if v.variant_price is not None:
                first_price = float(v.variant_price)
                break
        pid = int(p.product_id or 0)
        shortlist_row = by_id.get(pid, {})
        out.append(
            {
                "id": p.product_id,
                "name": p.product_name or "",
                "brand": p.product_brand or "",
                "shop": p.shop_name or "",
                "summary": p.product_brief_summary or "",
                "description": p.product_description or "",
                "tags": p.product_tags or "",
                "price": first_price,
                "category": p.product_custom_category_hierarchy or p.product_custom_category or "",
                "product_shopify_id": p.product_shopify_id,
                "shop_id": p.product_shop_id,
                "representative_variant_shopify_id": shortlist_row.get("representative_variant_shopify_id")
                or p.representative_variant_shopify_id,
            }
        )
    return out
