# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Lightweight SQLite cache for LLM chat completions.

Environment variables:
  LLM_CACHE_PATH            Path to sqlite DB (default: ./llm_cache.db)
  LLM_CACHE_DISABLE         If set to a truthy value, disables caching.
  LLM_CACHE_TTL_SECONDS     If set, entries older than now-ttl are invalid.
  LLM_CACHE_VERBOSE         If truthy, prints cache hit/miss info to stdout.

Public helpers:
  get_cache() -> singleton LLMCache
  cached_chat_completion(call_fn, *, model, temperature, messages, meta=None) -> response

The cache key is SHA256 over a canonical JSON containing:
  {
    "model": model,
    "temperature": temperature,
    "messages": messages,
    "meta": meta (optional, provider/prefix etc.)
  }

Table schema (created on first use):
  CREATE TABLE IF NOT EXISTS llm_cache (
      key TEXT PRIMARY KEY,
      created_at INTEGER NOT NULL,
      expires_at INTEGER,
      request_json TEXT NOT NULL,
      response_json TEXT NOT NULL
  );

Safe for concurrent reads; writes protected via a simple threading.Lock.
Not optimized for high throughput but sufficient for local dev & scripts.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import hashlib
from pathlib import Path
from typing import Any, Callable, Dict, Optional, List, Union
from types import SimpleNamespace
import inspect

_CACHE_SINGLETON = None
_LOCK = threading.Lock()


def _truthy(val: Optional[str]) -> bool:
    if not val:
        return False
    return val.lower() in {"1", "true", "yes", "on"}


class LLMCache:
    def __init__(self, path: str, ttl: Optional[int] = None, verbose: bool = False, disabled: bool = False):
        self.path = path
        self.ttl = ttl
        self.verbose = verbose
        self.disabled = disabled
        self._conn = None  # lazy
        self._write_lock = threading.Lock()

    # --------------- internal helpers -----------------
    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)  # autocommit
            self._conn.execute(
                """CREATE TABLE IF NOT EXISTS llm_cache (
                key TEXT PRIMARY KEY,
                created_at INTEGER NOT NULL,
                expires_at INTEGER,
                request_json TEXT NOT NULL,
                response_json TEXT NOT NULL
            )"""
            )
            # Basic index on expires_at for pruning (optional)
            try:
                self._conn.execute("CREATE INDEX IF NOT EXISTS idx_llm_cache_expires ON llm_cache(expires_at)")
            except sqlite3.OperationalError:
                pass
        return self._conn

    def _log(self, msg: str):
        if self.verbose:
            print(f"[LLMCache] {msg}")

    # --------------- keying -----------------
    @staticmethod
    def build_key(
        model: str,
        temperature: float,
        messages: Any,
        meta: Optional[Dict[str, Any]] = None,
        tools: Optional[Any] = None,
        tool_choice: Optional[Any] = None,
        schema_version: int = 1,
    ) -> str:
        """Build deterministic cache key.

        Extended to optionally include tools + tool_choice so that different tool
        configurations don't collide. A schema_version can be bumped if the shape
        of normalization changes in the future (invalidating old entries safely).
        """
        payload: Dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "messages": messages,
            "schema_version": schema_version,
        }
        if meta:
            payload["meta"] = meta
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    # --------------- public API -----------------
    def get(self, key: str) -> Optional[Dict[str, Any]]:
        if self.disabled:
            return None
        conn = self._connect()
        now = int(time.time())
        row = conn.execute("SELECT response_json, expires_at FROM llm_cache WHERE key=?", (key,)).fetchone()
        if not row:
            self._log(f"MISS {key[:8]}")
            return None
        response_json, expires_at = row
        if expires_at is not None and expires_at < now:
            # expired -> delete async (lazy prune)
            try:
                conn.execute("DELETE FROM llm_cache WHERE key=?", (key,))
            except Exception:
                pass
            self._log(f"EXPIRED {key[:8]}")
            return None
        try:
            data = json.loads(response_json)
        except json.JSONDecodeError:
            self._log(f"CORRUPT {key[:8]}")
            return None
        self._log(f"HIT {key[:8]}")
        return data

    def set(self, key: str, request_payload: Dict[str, Any], response_payload: Dict[str, Any]):
        if self.disabled:
            return
        conn = self._connect()
        created = int(time.time())
        expires_at = None
        if self.ttl:
            expires_at = created + int(self.ttl)
        with self._write_lock:
            conn.execute(
                "REPLACE INTO llm_cache(key, created_at, expires_at, request_json, response_json) VALUES (?,?,?,?,?)",
                (
                    key,
                    created,
                    expires_at,
                    json.dumps(request_payload, sort_keys=True, separators=(",", ":")),
                    json.dumps(response_payload, sort_keys=True, separators=(",", ":")),
                ),
            )
        self._log(f"STORE {key[:8]}")

    def clear(self):
        if self.disabled:
            return 0
        conn = self._connect()
        with self._write_lock:
            cur = conn.execute("DELETE FROM llm_cache")
        n = cur.rowcount if cur.rowcount is not None else 0
        self._log(f"CLEARED {n} rows")
        return n

    def prune_expired(self):
        if self.disabled:
            return 0
        conn = self._connect()
        now = int(time.time())
        with self._write_lock:
            cur = conn.execute("DELETE FROM llm_cache WHERE expires_at IS NOT NULL AND expires_at < ?", (now,))
        n = cur.rowcount if cur.rowcount is not None else 0
        if n:
            self._log(f"PRUNED {n} expired")
        return n


def get_cache() -> LLMCache:
    global _CACHE_SINGLETON
    if _CACHE_SINGLETON is None:
        with _LOCK:
            if _CACHE_SINGLETON is None:
                path = os.getenv("LLM_CACHE_PATH", "llm_cache.db")
                disabled = _truthy(os.getenv("LLM_CACHE_DISABLE"))
                ttl_env = os.getenv("LLM_CACHE_TTL_SECONDS")
                ttl = int(ttl_env) if ttl_env and ttl_env.isdigit() else None
                verbose = _truthy(os.getenv("LLM_CACHE_VERBOSE"))
                _CACHE_SINGLETON = LLMCache(path=path, ttl=ttl, verbose=verbose, disabled=disabled)
    return _CACHE_SINGLETON  # type: ignore[return-value]


def cached_chat_completion(
    call_fn: Callable[[], Dict[str, Any]],
    *,
    model: str,
    temperature: float,
    messages: Any,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run call_fn (which performs the actual API call) with caching.

    The call_fn should return a dict-like response (already simplified / serialized).
    We store & return that object.
    """
    cache = get_cache()
    key = cache.build_key(model, temperature, messages, meta)
    cached = cache.get(key)
    if cached is not None:
        return {"cached": True, **cached}
    # Cache miss: perform call
    result = call_fn()
    # Store only on success-like shape (heuristic: success True if provided)
    try:
        cache.set(key, {"model": model, "temperature": temperature, "messages": messages, "meta": meta}, result)
    except Exception as e:  # pragma: no cover - best effort
        if cache.verbose:
            print(f"[LLMCache] WARNING failed to store: {e}")
    return {"cached": False, **result}

# ---------------------------------------------------------------------------
# Enhanced chat completion wrappers for project-wide adoption
# ---------------------------------------------------------------------------

def _normalize_tools(tools: Optional[Any]) -> Optional[Any]:
    """Return a deterministic, JSON-serializable representation of tools.

    Removes obviously volatile / non-essential keys and sorts lists / dict keys
    to ensure stable hashing. Accepts either list[dict] or already normalized data.
    """
    if not tools:
        return None
    try:
        norm: List[Dict[str, Any]] = []
        for t in tools:  # type: ignore[iteration-over-annotation]
            if isinstance(t, dict):
                filtered = {k: t[k] for k in sorted(t.keys()) if k not in {"id", "dynamic_timestamp"}}
            else:
                # Fallback: attempt to pull __dict__
                filtered = {k: v for k, v in sorted(getattr(t, "__dict__", {}).items()) if k not in {"id", "dynamic_timestamp"}}
            norm.append(filtered)
        norm_sorted = sorted(norm, key=lambda d: json.dumps(d, sort_keys=True, separators=(",", ":")))
        return norm_sorted
    except Exception:
        # Best-effort; if normalization fails, just return original (risk: cache misses)
        return tools

def _to_jsonable(obj: Any, depth: int = 0) -> Any:
    """Convert arbitrary SDK / pydantic / OpenAI objects to JSON-safe primitives.

    Depth-limited; falls back to string representation when necessary.
    """
    if depth > 6:
        return str(obj)
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, list):
        return [_to_jsonable(i, depth + 1) for i in obj]
    if isinstance(obj, tuple):
        return [_to_jsonable(i, depth + 1) for i in obj]
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v, depth + 1) for k, v in obj.items()}
    # pydantic / SDK objects frequently expose model_dump()
    md = getattr(obj, "model_dump", None)
    if callable(md):  # pragma: no cover
        try:
            return _to_jsonable(md(), depth + 1)
        except Exception:
            pass
    d = getattr(obj, "__dict__", None)
    if isinstance(d, dict):
        try:
            return {k: _to_jsonable(v, depth + 1) for k, v in d.items() if not k.startswith("_")}
        except Exception:
            pass
    return str(obj)


def _default_response_simplifier(resp: Any) -> Dict[str, Any]:
    """Attempt to convert an SDK chat completion object into a plain dict.

    Captures only commonly accessed fields (.choices[].message.content, tool_calls, etc.).
    If resp is already a dict, it is returned as-is.
    """
    if isinstance(resp, dict):
        return resp
    # Attempt common patterns (OpenAI-like)
    out: Dict[str, Any] = {}
    for attr in ("id", "model", "created", "system_fingerprint"):
        if hasattr(resp, attr):  # pragma: no cover - environment dependent
            out[attr] = getattr(resp, attr)
    if hasattr(resp, "usage"):
        try:
            out["usage"] = _to_jsonable(getattr(resp, "usage"))
        except Exception:
            pass
    choices = []
    if hasattr(resp, "choices"):
        try:
            for ch in getattr(resp, "choices"):
                ch_dict: Dict[str, Any] = {}
                for attr in ("finish_reason", "index"):
                    if hasattr(ch, attr):
                        ch_dict[attr] = getattr(ch, attr)
                # message
                msg_obj = getattr(ch, "message", None)
                if msg_obj is not None:
                    msg_dict: Dict[str, Any] = {}
                    # Basic scalar fields
                    for m_attr in ("role", "content", "refusal"):
                        if hasattr(msg_obj, m_attr):
                            msg_dict[m_attr] = _to_jsonable(getattr(msg_obj, m_attr))
                    # Tool calls normalization
                    if hasattr(msg_obj, "tool_calls") and getattr(msg_obj, "tool_calls"):
                        norm_tool_calls = []
                        try:
                            for tc in getattr(msg_obj, "tool_calls"):
                                func = getattr(tc, "function", None)
                                name = getattr(func, "name", None) if func else None
                                arguments = getattr(func, "arguments", None) if func else None
                                tc_id = getattr(tc, "id", None)
                                norm_tool_calls.append({
                                    "id": tc_id,
                                    "function": {"name": name, "arguments": arguments},
                                })
                        except Exception:
                            norm_tool_calls = _to_jsonable(getattr(msg_obj, "tool_calls"))
                        if norm_tool_calls:
                            msg_dict["tool_calls"] = norm_tool_calls
                    ch_dict["message"] = msg_dict
                choices.append(ch_dict)
        except Exception:
            pass
    if choices:
        out["choices"] = choices
    return out or getattr(resp, "__dict__", {})


class _MessageShim(SimpleNamespace):
    def __getattr__(self, item):  # pragma: no cover - defensive
        return None


class _ChoiceShim(SimpleNamespace):
    def __getattr__(self, item):  # pragma: no cover - defensive
        return None


class ChatResponseShim:
    """Lightweight attribute-access shim for cached responses.

    Provides .choices[0].message.content compatibility when the underlying
    cached object is a dict. Original dict available via ._data / to_dict().
    """

    def __init__(self, data: Dict[str, Any]):
        self._data = data
        # Copy selected top-level keys directly for convenience
        for k, v in data.items():
            if k != "choices":
                setattr(self, k, v)
        raw_choices = data.get("choices", []) or []
        self.choices: List[_ChoiceShim] = []
        for ch in raw_choices:
            if not isinstance(ch, dict):
                continue
            msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
            msg_shim = _MessageShim(**msg)
            choice_shim = _ChoiceShim(message=msg_shim, **{k: v for k, v in ch.items() if k != "message"})
            self.choices.append(choice_shim)

    @property
    def cached(self) -> bool:
        return bool(self._data.get("_cached") or self._data.get("cached"))

    def to_dict(self) -> Dict[str, Any]:
        return self._data

    def __repr__(self) -> str:  # pragma: no cover - formatting convenience
        return f"<ChatResponseShim cached={self.cached} keys={list(self._data.keys())}>"


def is_cached(resp: Any) -> bool:
    """Return True if a response (real or shim) is marked as cached."""
    if resp is None:
        return False
    if isinstance(resp, ChatResponseShim):
        return resp.cached
    if isinstance(resp, dict):
        return bool(resp.get("_cached") or resp.get("cached"))
    # Attempt attribute access
    return bool(getattr(resp, "cached", False))


def cached_chat_create(
    client: Any,
    *,
    model: str,
    messages: List[Dict[str, Any]],
    temperature: float = 0.7,
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
    cache: bool = True,
    force_refresh: bool = False,
    cache_meta: Optional[Dict[str, Any]] = None,
    response_simplifier: Optional[Callable[[Any], Dict[str, Any]]] = None,
    response_rebuilder: Optional[Callable[[Dict[str, Any]], Any]] = None,
    cache_predicate: Optional[Callable[[Dict[str, Any]], bool]] = None,
    passthrough_on_error: bool = True,
    stream: bool = False,
    **extra_args: Any,
) -> Any:
    """High-level cached wrapper for client.chat.completions.create.

    Parameters mirror common OpenAI-style SDK usage. Set stream=True to bypass
    caching (streamed responses are not cached). If cache=False or the global
    cache is disabled, the underlying call executes normally.
    """
    if stream:
        # Do not cache streaming responses
        return client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            tools=tools,
            tool_choice=tool_choice,
            stream=True,
            **extra_args,
        )

    cache_obj = get_cache()
    if not cache or cache_obj.disabled:
        return client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            tools=tools,
            tool_choice=tool_choice,
            **extra_args,
        )

    response_simplifier = response_simplifier or _default_response_simplifier
    cache_predicate = cache_predicate or (lambda d: True)

    norm_tools = _normalize_tools(tools)
    key = cache_obj.build_key(
        model=model,
        temperature=temperature,
        messages=messages,
        meta=cache_meta,
        tools=norm_tools,
        tool_choice=tool_choice,
    )

    if not force_refresh:
        cached_entry = cache_obj.get(key)
        if cached_entry is not None:
            cached_entry["_cached"] = True
            if response_rebuilder:
                try:
                    return response_rebuilder(cached_entry)
                except Exception:
                    pass  # fall through to shim
            return ChatResponseShim(cached_entry)

    # Perform real call
    try:
        real_resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            tools=tools,
            tool_choice=tool_choice,
            **extra_args,
        )
    except Exception:
        raise

    # Simplify & store
    try:
        simplified = response_simplifier(real_resp)
        simplified["_cached"] = False
        if cache_predicate(simplified):
            try:
                cache_obj.set(
                    key,
                    {
                        "model": model,
                        "temperature": temperature,
                        "messages": messages,
                        "meta": cache_meta,
                        "tools": norm_tools,
                        "tool_choice": tool_choice,
                    },
                    simplified,
                )
            except Exception as e:  # pragma: no cover - best effort
                if cache_obj.verbose:
                    print(f"[LLMCache] WARNING store failed: {e}")
    except Exception as e:
        if not passthrough_on_error:
            raise
        if cache_obj.verbose:
            print(f"[LLMCache] WARNING simplification failed: {e}")
        return real_resp

    return real_resp


async def acached_chat_create(
    client: Any,
    *,
    model: str,
    messages: List[Dict[str, Any]],
    temperature: float = 0.7,
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
    cache: bool = True,
    force_refresh: bool = False,
    cache_meta: Optional[Dict[str, Any]] = None,
    response_simplifier: Optional[Callable[[Any], Dict[str, Any]]] = None,
    response_rebuilder: Optional[Callable[[Dict[str, Any]], Any]] = None,
    cache_predicate: Optional[Callable[[Dict[str, Any]], bool]] = None,
    passthrough_on_error: bool = True,
    stream: bool = False,
    **extra_args: Any,
) -> Any:
    """Async variant mirroring cached_chat_create.

    Works with async SDK clients that expose awaitable chat.completions.create.
    If the client's method is sync, it will be executed in a thread.
    """
    if stream:
        return await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            tools=tools,
            tool_choice=tool_choice,
            stream=True,
            **extra_args,
        )

    # Detect if underlying method is async
    create_fn = getattr(getattr(client, "chat"), "completions").create  # type: ignore[attr-defined]
    is_async = inspect.iscoroutinefunction(create_fn)

    def sync_call():  # local helper for reuse
        return create_fn(
            model=model,
            messages=messages,
            temperature=temperature,
            tools=tools,
            tool_choice=tool_choice,
            **extra_args,
        )

    if not is_async:
        import asyncio
        real_call = lambda: asyncio.to_thread(sync_call)
    else:
        real_call = lambda: create_fn(
            model=model,
            messages=messages,
            temperature=temperature,
            tools=tools,
            tool_choice=tool_choice,
            **extra_args,
        )

    # Reuse sync path logic by delegating key & cache management, without code duplication
    if stream:
        return await real_call()

    cache_obj = get_cache()
    if not cache or cache_obj.disabled:
        return await real_call()

    response_simplifier = response_simplifier or _default_response_simplifier
    cache_predicate = cache_predicate or (lambda d: True)
    norm_tools = _normalize_tools(tools)
    key = cache_obj.build_key(
        model=model,
        temperature=temperature,
        messages=messages,
        meta=cache_meta,
        tools=norm_tools,
        tool_choice=tool_choice,
    )
    if not force_refresh:
        cached_entry = cache_obj.get(key)
        if cached_entry is not None:
            cached_entry["_cached"] = True
            if response_rebuilder:
                try:
                    return response_rebuilder(cached_entry)
                except Exception:
                    pass
            return ChatResponseShim(cached_entry)
    real_resp = await real_call()
    try:
        simplified = response_simplifier(real_resp)
        simplified["_cached"] = False
        if cache_predicate(simplified):
            try:
                cache_obj.set(
                    key,
                    {
                        "model": model,
                        "temperature": temperature,
                        "messages": messages,
                        "meta": cache_meta,
                        "tools": norm_tools,
                        "tool_choice": tool_choice,
                    },
                    simplified,
                )
            except Exception as e:  # pragma: no cover
                if cache_obj.verbose:
                    print(f"[LLMCache] WARNING store failed: {e}")
    except Exception as e:  # pragma: no cover
        if not passthrough_on_error:
            raise
        if cache_obj.verbose:
            print(f"[LLMCache] WARNING simplification failed: {e}")
        return real_resp
    return real_resp


def _demo():  # pragma: no cover - manual testing helper
    import random
    msgs = [{"role": "user", "content": "Hello"}]
    def fake():
        return {"success": True, "response": f"Hi {random.randint(0,9999)}"}
    r1 = cached_chat_completion(fake, model="demo-model", temperature=0.1, messages=msgs)
    r2 = cached_chat_completion(fake, model="demo-model", temperature=0.1, messages=msgs)
    print("First call cached?", r1.get("cached"))
    print("Second call cached?", r2.get("cached"))
    print(r1, r2)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Manage / demo LLM cache")
    parser.add_argument("--clear", action="store_true", help="Clear all cache entries")
    parser.add_argument("--prune", action="store_true", help="Prune expired entries")
    parser.add_argument("--demo", action="store_true", help="Run a simple demo showing a cache hit")
    args = parser.parse_args()
    cache = get_cache()
    if args.clear:
        cache.clear()
    if args.prune:
        cache.prune_expired()
    if args.demo:
        _demo()
    if not (args.clear or args.prune or args.demo):
        parser.print_help()