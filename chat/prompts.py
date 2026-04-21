from __future__ import annotations

import json
import re
from typing import Any, Dict, List

_ROMAN_URDU_MARKERS = {
    "mujhe", "chahiye", "dikhao", "hai", "hain", "kya", "kuch", "yeh", "woh",
    "acha", "theek", "nahi", "han", "ji", "bhai", "yaar", "meray", "meri",
    "apni", "apna", "karo", "kardo", "batao", "lena", "dena", "pasand",
    "sasta", "mehenga", "aur", "bhi", "wala", "wali", "kaisa", "kaisi",
    "kitna", "kitni", "dekho", "bhejo", "mil", "sakta", "hoga", "liye",
    "abhi", "zaroor", "bohot", "bohut", "bohat", "bilkul", "shukriya",
    "kapre", "joote", "dupatta", "kurta", "shalwar", "lawn", "chal",
}


def detect_language(text: str) -> str:
    text_stripped = (text or "").strip()
    if not text_stripped:
        return "English"

    urdu_chars = sum(
        1
        for c in text_stripped
        if "\u0600" <= c <= "\u06FF" or "\uFB50" <= c <= "\uFDFF" or "\uFE70" <= c <= "\uFEFF"
    )
    total_alpha = sum(1 for c in text_stripped if c.isalpha()) or 1
    if urdu_chars / total_alpha > 0.5:
        return "Urdu"

    words = set(re.findall(r"[a-zA-Z]+", text_stripped.lower()))
    if not words:
        return "English"

    roman_urdu_count = len(words & _ROMAN_URDU_MARKERS)
    roman_urdu_ratio = roman_urdu_count / len(words)
    if roman_urdu_ratio > 0.4:
        return "Roman Urdu"
    if roman_urdu_ratio > 0.15:
        return "Mixed"
    return "English"


def _options_summary(cat_options: Dict[str, Any]) -> str:
    if not cat_options:
        return "(no specific options loaded yet)"

    lines: List[str] = []
    for k, v in cat_options.items():
        if isinstance(v, list):
            lines.append(f"- {k}: {', '.join(str(x) for x in v[:10])}")
        elif isinstance(v, dict) and "min_pkr" in v:
            lines.append(f"- Price range: PKR {v['min_pkr']:,} - {v['max_pkr']:,}")
    return "\n".join(lines) if lines else "(no specific options loaded yet)"


def build_decision_prompt(
    *,
    user_message: str,
    session: Dict[str, Any],
    catalogue: Dict[str, Any],
    cat_options: Dict[str, Any],
    rich_product_context: str,
) -> str:
    history = session.get("history", [])[-8:]
    detected_lang = session.get("detected_lang", "English")
    slots = session.get("slots", {})

    return f"""
You are Cercle, a conversational shopping assistant for Pakistan.

LANGUAGE RULE (STRICT):
- Reply in the same language style as the user's latest message.
- Current detected style: {detected_lang}

You get deterministic state from the backend. Use it, don't invent fields.

Catalogue snapshot:
- store_types: {json.dumps(catalogue.get('store_types', [])[:20], ensure_ascii=False)}
- categories: {json.dumps(catalogue.get('categories', [])[:40], ensure_ascii=False)}
- brands: {json.dumps(catalogue.get('brands', [])[:40], ensure_ascii=False)}

Current context:
- product_context: {session.get('product_context')}
- slots: {json.dumps(slots, ensure_ascii=False)}
- asked_dimensions: {json.dumps(session.get('asked_dimensions', []), ensure_ascii=False)}
- shortlist_count: {len(session.get('shortlist', []))}

DB-backed options for this context:
{_options_summary(cat_options)}

Rich product context:
{rich_product_context}

Recent history:
{json.dumps(history, ensure_ascii=False)}

User message: {json.dumps(user_message, ensure_ascii=False)}

Pick one action:
- ANSWER_INLINE: answer cross-question about shown products.
- PRODUCT_DETAIL: detailed narrative for one shortlist product.
- COMPARE_PRODUCTS: compare two shown products.
- SEARCH_AND_DISPLAY: run retrieval and show products.
- ASK_QUESTION: ask one deterministic-style clarifying question.
- HANDLE_UNAVAILABLE: user asks outside available catalogue.
- GENERAL_REPLY: greeting/off-topic.

Return JSON only:
{{
  "action": "...",
  "reply": "...",
  "search_query": null,
  "product_name_for_detail": null,
  "products_to_compare": [],
  "question_to_ask": null,
  "context_switched": false,
  "product_context": null,
  "updated_slots": {{}},
  "dims_to_add_to_asked": []
}}
"""


def build_summary_prompt(products: List[Dict[str, Any]], search_context: str) -> str:
    prompt = (
        "Write one short factual commerce summary per product (<=18 words), grounded in provided fields. "
        f"Search context: {search_context}. Return JSON object keyed by 1-based index.\n"
    )
    for i, p in enumerate(products, 1):
        prompt += (
            f"{i}) name={p.get('product_name')} brand={p.get('product_brand')} tags={p.get('product_tags')} "
            f"desc={(p.get('product_description') or '')[:280]}\n"
        )
    prompt += "JSON only."
    return prompt


def build_group_prompt(products: List[Dict[str, Any]], search_context: str) -> str:
    lines = []
    for i, p in enumerate(products, 1):
        lines.append(
            f"{i}. {p.get('product_name')} | cat={p.get('product_custom_category_hierarchy') or p.get('product_custom_category')} | "
            f"price={p.get('variant_min_price')}..{p.get('variant_max_price')} | tags={p.get('product_tags')}"
        )
    return (
        f"Group these products for query '{search_context}' into 2-4 meaningful sections.\n"
        + "\n".join(lines)
        + "\nReturn JSON: {\"groups\":[{\"label\":\"...\",\"product_indices\":[1,2]}]}"
    )


def build_suggested_questions_prompt(
    *,
    user_message: str,
    reply: str,
    action: str,
    last_products: List[Dict[str, Any]],
    cat_options: Dict[str, Any],
) -> str:
    names = [p.get("name") for p in last_products[:6] if p.get("name")]
    dims = []
    for k, v in cat_options.items():
        if isinstance(v, list) and v:
            dims.append(f"{k}: {', '.join(str(x) for x in v[:5])}")
    return (
        f"User said: {user_message}\n"
        f"Assistant replied: {reply[:220]}\n"
        f"Action: {action}\n"
        f"Shown products: {', '.join(names)}\n"
        f"DB options: {'; '.join(dims[:6])}\n"
        "Generate 3-4 short follow-up shopping questions. Include one compare and one refinement question.\n"
        "Return JSON array only."
    )


def build_compare_prompt(product_a: Dict[str, Any], product_b: Dict[str, Any], lang: str) -> str:
    return (
        f"Compare these two products conversationally in {lang}. "
        "Use factual differences, price, use-case, and recommendation in 4-6 sentences.\n"
        f"A={json.dumps(product_a, ensure_ascii=False)}\n"
        f"B={json.dumps(product_b, ensure_ascii=False)}"
    )


def build_product_detail_prompt(product: Dict[str, Any], lang: str) -> str:
    return (
        f"Explain this product in {lang} with factual details (features, variants, pricing, use-case) in 4-5 sentences.\n"
        f"Product={json.dumps(product, ensure_ascii=False)}"
    )


def build_inline_answer_prompt(user_message: str, rich_context: str, lang: str) -> str:
    return (
        f"Answer the user's product follow-up in {lang} using only provided product context. "
        "Be specific per product and avoid hallucination.\n"
        f"User message: {user_message}\n"
        f"Product context:\n{rich_context}"
    )


def build_language_mirror_prompt(text: str, lang: str) -> str:
    return (
        f"Rewrite the assistant message in {lang} while preserving intent and product facts. "
        f"Return only rewritten text.\nOriginal: {text}"
    )
