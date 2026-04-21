from __future__ import annotations

import copy
import json
import logging
import os
import threading
import time
from typing import Any, Dict, Optional, Tuple
from uuid import uuid4

try:
    import redis
except Exception:  # pragma: no cover - optional dependency
    redis = None

logger = logging.getLogger(__name__)

SESSION_TTL_SECONDS = int(os.getenv("CHAT_SESSION_TTL_SECONDS", "1800"))
SESSION_REDIS_DB = int(os.getenv("CHAT_SESSION_REDIS_DB", "2"))
SESSION_USE_REDIS = os.getenv("CHAT_SESSION_USE_REDIS", "true").lower() in ("1", "true", "yes")
SESSION_KEY_PREFIX = os.getenv("CHAT_SESSION_KEY_PREFIX", "chat:session:")


class UnifiedSessionStore:
    """Single Redis-backed store (with in-memory fallback) for unified chat+commerce sessions."""

    def __init__(self, ttl: int, key_prefix: str):
        self._ttl = ttl
        self._prefix = key_prefix
        self._lock = threading.RLock()
        self._mem: Dict[str, tuple[float, Dict[str, Any]]] = {}
        self._redis = None
        if redis and SESSION_USE_REDIS:
            try:
                self._redis = redis.Redis(
                    host=os.getenv("REDIS_HOST", "localhost"),
                    port=int(os.getenv("REDIS_PORT", "6379")),
                    db=SESSION_REDIS_DB,
                    decode_responses=True,
                )
                self._redis.ping()
                logger.info("Unified session store: using Redis db=%s prefix=%s", SESSION_REDIS_DB, self._prefix)
            except Exception as exc:  # pragma: no cover - depends on runtime redis
                logger.warning("Unified session store: Redis unavailable, using memory fallback: %s", exc)
                self._redis = None

    def _key(self, session_id: str) -> str:
        return f"{self._prefix}{session_id}"

    def get(self, session_id: Optional[str]) -> Optional[Dict[str, Any]]:
        if not session_id:
            return None
        key = self._key(session_id)
        if self._redis:
            raw = self._redis.get(key)
            if not raw:
                return None
            self._redis.expire(key, self._ttl)
            return json.loads(raw)

        now = time.monotonic()
        with self._lock:
            entry = self._mem.get(key)
            if not entry:
                return None
            expires_at, payload = entry
            if expires_at <= now:
                self._mem.pop(key, None)
                return None
            self._mem[key] = (now + self._ttl, copy.deepcopy(payload))
            return copy.deepcopy(payload)

    def set(self, session_id: str, data: Dict[str, Any]) -> None:
        key = self._key(session_id)
        if self._redis:
            self._redis.set(key, json.dumps(data, default=str), ex=self._ttl)
            return
        with self._lock:
            self._mem[key] = (time.monotonic() + self._ttl, copy.deepcopy(data))

    def delete(self, session_id: str) -> None:
        key = self._key(session_id)
        if self._redis:
            self._redis.delete(key)
            return
        with self._lock:
            self._mem.pop(key, None)


def fresh_session(*, user_profile: Dict[str, Any], user_name: Optional[str], user_id: int) -> Dict[str, Any]:
    return {
        "history": [],
        "slots": {},
        "product_context": None,
        "last_search_query": None,
        "last_search_filters": {},
        "search_page": 0,
        "last_products": [],
        "shortlist": [],
        "conversation_mode": "explore",
        "asked_questions": [],
        "asked_question_keys": [],
        "asked_dimensions": [],
        "catalogue_options": {},
        "comparison_products": [],
        "user_profile": user_profile,
        "user_name": user_name,
        "greeted": False,
        "cart_items": [],
        "cart": {"shop_id": None, "lines": []},
        "pending_checkout": None,
        "pending_checkout_queue": [],
        "realtime_updates": [],
        "detected_lang": "English",
        "user_id": int(user_id),
    }


_REQUIRED_KEYS = list(fresh_session(user_profile={}, user_name=None, user_id=0).keys())


def _merge_session_defaults(session: Dict[str, Any], *, user_profile: Dict[str, Any], user_name: Optional[str], user_id: int) -> Dict[str, Any]:
    merged = copy.deepcopy(session)
    defaults = fresh_session(user_profile=user_profile, user_name=user_name, user_id=user_id)
    for key in _REQUIRED_KEYS:
        if key not in merged:
            merged[key] = copy.deepcopy(defaults[key])

    merged["user_profile"] = user_profile
    if user_name and not merged.get("user_name"):
        merged["user_name"] = user_name
    merged["user_id"] = int(user_id)
    return merged


store = UnifiedSessionStore(ttl=SESSION_TTL_SECONDS, key_prefix=SESSION_KEY_PREFIX)


def get_or_create_session(
    *,
    session_id: Optional[str],
    user_profile: Dict[str, Any],
    user_name: Optional[str],
    user_id: int,
) -> Tuple[str, Dict[str, Any]]:
    existing = store.get(session_id) if session_id else None
    if existing:
        if int(existing.get("user_id") or user_id) != int(user_id):
            new_sid = str(uuid4())
            payload = fresh_session(user_profile=user_profile, user_name=user_name, user_id=user_id)
            store.set(new_sid, payload)
            return new_sid, payload

        merged = _merge_session_defaults(existing, user_profile=user_profile, user_name=user_name, user_id=user_id)
        store.set(session_id or "", merged)
        return session_id or str(uuid4()), merged

    sid = session_id or str(uuid4())
    payload = fresh_session(user_profile=user_profile, user_name=user_name, user_id=user_id)
    store.set(sid, payload)
    return sid, payload
