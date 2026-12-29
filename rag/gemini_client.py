"""LLM & embedding client wrappers (Gemini SDK + OpenAI-compatible / Spark HTTP API)."""
from __future__ import annotations

import ipaddress
import json
import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional

import numpy as np
from google import genai
from google.genai import errors, types

from .config import Settings

log = logging.getLogger(__name__)

_RETRY_HINT = re.compile(r"retry(?:\s+in|Delay\W+)\s*([\d.]+)\s*s", re.IGNORECASE)
_RETRYABLE_HTTP_CODES = (429, 500, 502, 503, 504)
_BEARER_RE = re.compile(r"(Bearer\s+)[^\s\"']+", re.IGNORECASE)
_KEY_PATTERN_RE = re.compile(r"\b(?:AIza[0-9A-Za-z_-]{20,}|AQ\.[0-9A-Za-z_-]{20,}|sk-[0-9A-Za-z_-]{16,})\b")
_BLOCKED_HOSTNAMES = {"localhost", "localhost.localdomain", "metadata.google.internal"}


def redact_secrets(text: str, *extra_secrets: str) -> str:
    """Scrub API keys and Bearer tokens from error/log strings."""
    out = str(text)
    for secret in extra_secrets:
        if secret:
            out = out.replace(secret, "[REDACTED]")
    out = _BEARER_RE.sub(r"\1[REDACTED]", out)
    out = _KEY_PATTERN_RE.sub("[REDACTED]", out)
    return out


def validate_base_url(url: str, *, allow_private: bool = False) -> str:
    """Validate an HTTP(S) base URL and guard against SSRF / embedded credentials."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        raise ValueError(f"Invalid spark_base_url '{url}': must use http:// or https://.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Invalid spark_base_url: embedded credentials in URL are not allowed.")

    host = parsed.hostname.lower().rstrip(".")
    if not allow_private:
        if host in _BLOCKED_HOSTNAMES or host.endswith(".internal"):
            raise ValueError(
                f"Blocked private/metadata host '{host}' in spark_base_url. "
                "Set SPARK_ALLOW_PRIVATE_URLS=true to explicitly allow local endpoints."
            )
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            ip = None
        if ip is not None and (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            raise ValueError(
                f"Blocked non-public IP '{host}' in spark_base_url. "
                "Set SPARK_ALLOW_PRIVATE_URLS=true to explicitly allow local endpoints."
            )
    return url.rstrip("/")


def _normalize_embeddings(chunks: list[np.ndarray], dim: int) -> np.ndarray:
    if not chunks:
        return np.zeros((0, dim), dtype=np.float32)
    arr = chunks[0] if len(chunks) == 1 else np.vstack(chunks)
    arr = np.asarray(arr, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms  # truncated MRL embeddings must be re-normalised


def _read_bounded(resp, max_bytes: int) -> bytes:
    """Read an HTTP response up to max_bytes to guard against unbounded payloads."""
    try:
        raw = resp.read(max_bytes + 1)
    except TypeError:
        raw = resp.read()
    if isinstance(raw, str):
        raw_bytes = raw.encode("utf-8")
    else:
        raw_bytes = bytes(raw)
    if max_bytes > 0 and len(raw_bytes) > max_bytes:
        raise ValueError(f"HTTP response exceeded max_response_bytes ({max_bytes} bytes).")
    return raw_bytes


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolTurnResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw_content: Any = None


class GeminiClient:
    def __init__(self, settings: Settings):
        if not settings.api_key:
            raise ValueError("GEMINI_API_KEY is missing. Put it in .env or enter it in the UI.")
        self.s = settings
        self.dim = settings.embed_dim
        self.client = genai.Client(api_key=settings.api_key)
        self._last_embed_call = 0.0

    # ------------------------------------------------------------------ retry helpers
    @staticmethod
    def _retryable(exc: Exception) -> bool:
        return getattr(exc, "code", None) in (429, 500, 503, 504)

    @staticmethod
    def _server_delay(exc: Exception) -> Optional[float]:
        m = _RETRY_HINT.search(str(exc))
        return float(m.group(1)) + 1.0 if m else None

    def _call(self, fn: Callable):
        delay = 2.0
        for attempt in range(self.s.max_retries):
            try:
                return fn()
            except errors.APIError as e:
                if not self._retryable(e) or attempt == self.s.max_retries - 1:
                    raise
                wait = self._server_delay(e) or delay
                log.warning("Gemini API %s - retrying in %.1fs (attempt %d)", e.code, wait, attempt + 1)
                time.sleep(wait)
                delay = min(delay * 2, 60)

    # ------------------------------------------------------------------ embeddings
    def embed(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        progress: Optional[Callable[[int, int], None]] = None,
    ) -> np.ndarray:
        """Return L2-normalised float32 embeddings, shape (len(texts), dim).

        task_type: RETRIEVAL_DOCUMENT | RETRIEVAL_QUERY | SEMANTIC_SIMILARITY
        """
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        batch_arrays: list[np.ndarray] = []
        bs = self.s.embed_batch_size
        for i in range(0, len(texts), bs):
            batch = texts[i : i + bs]
            wait = self.s.embed_min_interval - (time.monotonic() - self._last_embed_call)
            if wait > 0:
                time.sleep(wait)
            resp = self._call(
                lambda b=batch: self.client.models.embed_content(
                    model=self.s.embed_model,
                    contents=b,
                    config=types.EmbedContentConfig(
                        task_type=task_type, output_dimensionality=self.dim
                    ),
                )
            )
            self._last_embed_call = time.monotonic()
            batch_arrays.append(np.asarray([e.values for e in resp.embeddings], dtype=np.float32))
            if progress:
                progress(min(i + bs, len(texts)), len(texts))

        return _normalize_embeddings(batch_arrays, self.dim)

    # ------------------------------------------------------------------ generation
    def _gen_config(self, system: Optional[str], temperature: float):
        return types.GenerateContentConfig(system_instruction=system, temperature=temperature)

    def generate(self, prompt: str, system: Optional[str] = None, temperature: float = 0.0) -> str:
        resp = self._call(
            lambda: self.client.models.generate_content(
                model=self.s.gen_model, contents=prompt, config=self._gen_config(system, temperature)
            )
        )
        return (resp.text or "").strip()

    def generate_stream(
        self, prompt: str, system: Optional[str] = None, temperature: float = 0.2
    ) -> Iterator[str]:
        delay = 2.0
        for attempt in range(self.s.max_retries):
            started = False
            try:
                stream = self.client.models.generate_content_stream(
                    model=self.s.gen_model, contents=prompt, config=self._gen_config(system, temperature)
                )
                for chunk in stream:
                    if chunk.text:
                        started = True
                        yield chunk.text
                return
            except errors.APIError as e:
                if started or not self._retryable(e) or attempt == self.s.max_retries - 1:
                    raise
                wait = self._server_delay(e) or delay
                log.warning("Gemini API %s - retrying in %.1fs", e.code, wait)
                time.sleep(wait)
                delay = min(delay * 2, 60)

    def generate_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        system: Optional[str] = None,
        temperature: float = 0.2,
    ) -> ToolTurnResponse:
        """Run one conversational turn with native Gemini function declarations."""
        declarations = [
            types.FunctionDeclaration(
                name=t["function"]["name"],
                description=t["function"].get("description", ""),
                parameters_json_schema=t["function"].get("parameters", {"type": "object", "properties": {}}),
            )
            for t in tools
        ]
        gemini_tools = [types.Tool(function_declarations=declarations)] if declarations else None

        contents: list[types.Content] = []
        pending_tool_parts: list[types.Part] = []

        def _flush_tool_parts() -> None:
            if pending_tool_parts:
                contents.append(types.Content(role="user", parts=list(pending_tool_parts)))
                pending_tool_parts.clear()

        for msg in messages:
            role = msg.get("role", "user")
            if role == "tool":
                pending_tool_parts.append(
                    types.Part.from_function_response(
                        name=msg["name"],
                        response={"result": msg.get("content", "")},
                    )
                )
                continue
            _flush_tool_parts()
            if role == "assistant":
                raw_c = msg.get("raw_content")
                if raw_c is not None:
                    contents.append(raw_c)
                    continue
                parts: list[types.Part] = []
                if msg.get("content"):
                    parts.append(types.Part(text=str(msg["content"])))
                for tc in msg.get("tool_calls") or []:
                    parts.append(
                        types.Part.from_function_call(
                            name=tc["name"],
                            args=dict(tc.get("arguments") or {}),
                        )
                    )
                if parts:
                    contents.append(types.Content(role="model", parts=parts))
            else:
                contents.append(types.Content(role="user", parts=[types.Part(text=str(msg.get("content", "")))]))
        _flush_tool_parts()

        cfg = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            tools=gemini_tools,
        )
        resp = self._call(
            lambda: self.client.models.generate_content(
                model=self.s.gen_model,
                contents=contents,
                config=cfg,
            )
        )

        text_parts: list[str] = []
        calls: list[ToolCall] = []
        raw_content = None
        candidates = getattr(resp, "candidates", None) or []
        if candidates and getattr(candidates[0], "content", None) is not None:
            raw_content = candidates[0].content
            for idx, part in enumerate(getattr(raw_content, "parts", None) or []):
                fc = getattr(part, "function_call", None)
                if fc is not None:
                    args = dict(getattr(fc, "args", None) or {})
                    calls.append(
                        ToolCall(
                            id=getattr(fc, "id", None) or f"call_{len(calls) + 1}_{idx}",
                            name=fc.name,
                            arguments=args,
                        )
                    )
                elif getattr(part, "text", None):
                    text_parts.append(part.text)
        elif getattr(resp, "text", None):
            text_parts.append(resp.text)

        return ToolTurnResponse(
            text="\n".join(text_parts).strip(),
            tool_calls=calls,
            raw_content=raw_content,
        )


class OpenAICompatibleClient:
    """OpenAI-compatible / Spark HTTP client using Python stdlib (no extra deps)."""

    def __init__(self, settings: Settings):
        if not settings.spark_api_key:
            raise ValueError(
                "SPARK_API_KEY (or OPENAI_API_KEY) is missing. Put it in .env or enter it in the UI."
            )
        self.s = settings
        self.dim = settings.embed_dim
        self.base_url = validate_base_url(
            settings.spark_base_url,
            allow_private=getattr(settings, "allow_private_urls", False),
        )
        self._last_embed_call = 0.0
        self._gemini_embedder: Optional[GeminiClient] = None

    # ------------------------------------------------------------------ HTTP helpers
    def _build_request(self, endpoint: str, payload: dict) -> urllib.request.Request:
        url = f"{self.base_url}{endpoint}"
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.s.spark_api_key}",
        }
        return urllib.request.Request(url=url, data=body, headers=headers, method="POST")

    @staticmethod
    def _retry_wait(exc: Exception, default_delay: float) -> float:
        if isinstance(exc, urllib.error.HTTPError) and exc.headers:
            retry_after = exc.headers.get("Retry-After")
            if retry_after is not None:
                try:
                    return max(0.0, float(retry_after))
                except ValueError:
                    pass
        return default_delay

    def _post_json(self, endpoint: str, payload: dict) -> dict:
        delay = 2.0
        attempts = max(1, self.s.max_retries)
        for attempt in range(attempts):
            req = self._build_request(endpoint, payload)
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    final_url = resp.geturl() if hasattr(resp, "geturl") else None
                    if isinstance(final_url, str) and final_url.startswith(("http://", "https://")):
                        validate_base_url(
                            final_url,
                            allow_private=getattr(self.s, "allow_private_urls", False),
                        )
                    max_bytes = getattr(self.s, "max_response_bytes", 16 * 1024 * 1024)
                    raw = _read_bounded(resp, max_bytes)
                    return json.loads(raw.decode("utf-8"))
            except urllib.error.HTTPError as e:
                if e.code not in _RETRYABLE_HTTP_CODES or attempt == attempts - 1:
                    raise
                wait = self._retry_wait(e, delay)
                log.warning(
                    "HTTP %s from %s - retrying in %.1fs (attempt %d)",
                    e.code,
                    endpoint,
                    wait,
                    attempt + 1,
                )
                time.sleep(wait)
                delay = min(delay * 2, 60)
            except urllib.error.URLError as e:
                if attempt == attempts - 1:
                    raise
                log.warning(
                    "URL error on %s (%s) - retrying in %.1fs (attempt %d)",
                    endpoint,
                    e.reason,
                    delay,
                    attempt + 1,
                )
                time.sleep(delay)
                delay = min(delay * 2, 60)
        raise RuntimeError(f"Unreachable retry exhaustion on {endpoint}")

    # ------------------------------------------------------------------ embeddings
    def embed(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        progress: Optional[Callable[[int, int], None]] = None,
    ) -> np.ndarray:
        """Return L2-normalised float32 embeddings, shape (len(texts), dim)."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        if self.s.spark_embed_model:
            batch_arrays: list[np.ndarray] = []
            bs = self.s.embed_batch_size
            for i in range(0, len(texts), bs):
                batch = texts[i : i + bs]
                wait = self.s.embed_min_interval - (time.monotonic() - self._last_embed_call)
                if wait > 0:
                    time.sleep(wait)
                data = self._post_json(
                    "/embeddings",
                    {"model": self.s.spark_embed_model, "input": batch},
                )
                self._last_embed_call = time.monotonic()

                items = data.get("data") or []
                items_sorted = sorted(
                    enumerate(items),
                    key=lambda pair: pair[1].get("index", pair[0]),
                )
                batch_vecs = [item["embedding"] for _, item in items_sorted]
                if len(batch_vecs) != len(batch):
                    raise ValueError(
                        f"Expected {len(batch)} embeddings from {self.base_url}/embeddings, got {len(batch_vecs)}."
                    )
                for vec in batch_vecs:
                    if len(vec) < self.dim:
                        raise ValueError(
                            f"Embedding dimension {len(vec)} is smaller than configured embed_dim={self.dim}."
                        )
                batch_arrays.append(np.asarray([vec[: self.dim] for vec in batch_vecs], dtype=np.float32))

                if progress:
                    progress(min(i + bs, len(texts)), len(texts))

            return _normalize_embeddings(batch_arrays, self.dim)

        if self.s.api_key:
            if self._gemini_embedder is None:
                self._gemini_embedder = GeminiClient(self.s)
            return self._gemini_embedder.embed(texts, task_type=task_type, progress=progress)

        raise ValueError(
            "Embeddings require either GEMINI_API_KEY or SPARK_EMBED_MODEL with SPARK_API_KEY."
        )

    # ------------------------------------------------------------------ generation
    @staticmethod
    def _build_messages(prompt: str, system: Optional[str]) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return messages

    def generate(self, prompt: str, system: Optional[str] = None, temperature: float = 0.0) -> str:
        payload = {
            "model": self.s.spark_model,
            "messages": self._build_messages(prompt, system),
            "temperature": temperature,
            "stream": False,
        }
        data = self._post_json("/chat/completions", payload)
        choices = data.get("choices") or []
        if not choices:
            return ""
        content = (choices[0].get("message") or {}).get("content") or ""
        return content.strip()

    def generate_stream(
        self, prompt: str, system: Optional[str] = None, temperature: float = 0.2
    ) -> Iterator[str]:
        payload = {
            "model": self.s.spark_model,
            "messages": self._build_messages(prompt, system),
            "temperature": temperature,
            "stream": True,
        }
        delay = 2.0
        attempts = max(1, self.s.max_retries)
        for attempt in range(attempts):
            started = False
            req = self._build_request("/chat/completions", payload)
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    final_url = resp.geturl() if hasattr(resp, "geturl") else None
                    if isinstance(final_url, str) and final_url.startswith(("http://", "https://")):
                        validate_base_url(
                            final_url,
                            allow_private=getattr(self.s, "allow_private_urls", False),
                        )
                    headers = getattr(resp, "headers", None)
                    ctype = ((headers.get("Content-Type") if headers is not None else "") or "").lower()
                    if "application/json" in ctype:
                        max_bytes = getattr(self.s, "max_response_bytes", 16 * 1024 * 1024)
                        raw = _read_bounded(resp, max_bytes)
                        data = json.loads(raw.decode("utf-8"))
                        choices = data.get("choices") or []
                        if choices:
                            content = (choices[0].get("message") or {}).get("content")
                            if content:
                                yield content
                        return

                    for raw_line in resp:
                        line = (
                            raw_line.decode("utf-8", errors="replace")
                            if isinstance(raw_line, (bytes, bytearray))
                            else str(raw_line)
                        ).strip()
                        if not line or line.startswith(":"):
                            continue
                        if line.startswith("data:"):
                            data_str = line[5:].lstrip()
                            if data_str == "[DONE]":
                                return
                            chunk = json.loads(data_str)
                            choices = chunk.get("choices") or []
                            if not choices:
                                continue
                            delta = choices[0].get("delta") or {}
                            content = delta.get("content")
                            if content is not None and content != "":
                                started = True
                                yield content
                        elif not started and line.startswith("{"):
                            rest = resp.read()
                            rest_str = (
                                rest.decode("utf-8", errors="replace")
                                if isinstance(rest, (bytes, bytearray))
                                else str(rest or "")
                            )
                            data = json.loads(line + rest_str)
                            choices = data.get("choices") or []
                            if choices:
                                content = (choices[0].get("message") or {}).get("content")
                                if content:
                                    yield content
                            return
                return
            except urllib.error.HTTPError as e:
                if started or e.code not in _RETRYABLE_HTTP_CODES or attempt == attempts - 1:
                    raise
                wait = self._retry_wait(e, delay)
                log.warning("HTTP %s from /chat/completions - retrying in %.1fs", e.code, wait)
                time.sleep(wait)
                delay = min(delay * 2, 60)
            except urllib.error.URLError as e:
                if started or attempt == attempts - 1:
                    raise
                log.warning("URL error on /chat/completions (%s) - retrying in %.1fs", e.reason, delay)
                time.sleep(delay)
                delay = min(delay * 2, 60)

    def generate_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        system: Optional[str] = None,
        temperature: float = 0.2,
    ) -> ToolTurnResponse:
        """Run one conversational turn with OpenAI/Spark function calling."""
        api_messages: list[dict[str, Any]] = []
        if system:
            api_messages.append({"role": "system", "content": system})
        for msg in messages:
            role = msg.get("role", "user")
            if role == "tool":
                api_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.get("tool_call_id", ""),
                        "name": msg.get("name", ""),
                        "content": str(msg.get("content", "")),
                    }
                )
            elif role == "assistant":
                entry: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
                if msg.get("tool_calls"):
                    entry["tool_calls"] = [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": json.dumps(tc.get("arguments") or {}),
                            },
                        }
                        for tc in msg["tool_calls"]
                    ]
                api_messages.append(entry)
            else:
                api_messages.append({"role": "user", "content": str(msg.get("content", ""))})

        payload: dict[str, Any] = {
            "model": self.s.spark_model,
            "messages": api_messages,
            "temperature": temperature,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        data = self._post_json("/chat/completions", payload)
        choices = data.get("choices") or []
        if not choices:
            return ToolTurnResponse()
        message = choices[0].get("message") or {}
        text = (message.get("content") or "").strip()
        calls: list[ToolCall] = []
        for idx, raw_tc in enumerate(message.get("tool_calls") or []):
            fn = raw_tc.get("function") or {}
            raw_args = fn.get("arguments")
            if isinstance(raw_args, dict):
                parsed_args = raw_args
            elif isinstance(raw_args, str) and raw_args.strip():
                try:
                    decoded = json.loads(raw_args)
                    parsed_args = decoded if isinstance(decoded, dict) else {"_raw": raw_args}
                except json.JSONDecodeError:
                    parsed_args = {"_raw": raw_args}
            else:
                parsed_args = {}
            calls.append(
                ToolCall(
                    id=raw_tc.get("id") or f"call_{idx + 1}",
                    name=fn.get("name") or "",
                    arguments=parsed_args,
                )
            )
        return ToolTurnResponse(text=text, tool_calls=calls)


SparkClient = OpenAICompatibleClient


def create_client(settings: Settings):
    provider = settings.llm_provider.strip().lower()
    if provider == "gemini":
        return GeminiClient(settings)
    if provider in ("spark", "openai_compatible"):
        return OpenAICompatibleClient(settings)
    raise ValueError(
        f"Unknown llm_provider '{settings.llm_provider}'. Choose from: ['gemini', 'spark', 'openai_compatible']"
    )
