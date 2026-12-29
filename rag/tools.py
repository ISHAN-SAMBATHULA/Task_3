"""Tool definitions, strict JSON-schema validation, and sandboxed basic + RAG tools for SingleAgent."""
from __future__ import annotations

import ast
import json
import math
import operator
import re
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional, Sequence

from .config import Settings
from .gemini_client import redact_secrets

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_SENT_RE = re.compile(r"[.!?]+(?:\s+|$)")
_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "is", "are", "was", "were",
    "be", "been", "it", "this", "that", "these", "those", "as", "at", "by", "from", "what", "which",
    "who", "how", "do", "does", "did", "i", "you", "we", "they", "he", "she", "not", "but", "if",
}

_MAX_CALC_EXPR_LEN = 300
_MAX_CALC_POWER = 1000
_MAX_CALC_ABS = 1e100
_MAX_ANALYZE_CHARS = 50_000
_MAX_JSON_CHARS = 100_000

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

def _safe_round(number: float, ndigits: Optional[float] = None) -> float:
    if ndigits is None:
        return float(round(number))
    if not float(ndigits).is_integer() or abs(ndigits) > 15:
        raise ValueError("round() ndigits must be an integer in [-15, 15].")
    return float(round(number, int(ndigits)))


_SAFE_MATH_FUNCS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": _safe_round,
    "min": min,
    "max": max,
    "pow": pow,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
}

_SAFE_MATH_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")
        val = node.value if isinstance(node.value, int) else float(node.value)
        if not math.isfinite(float(val)) or abs(float(val)) > _MAX_CALC_ABS:
            raise ValueError("Numeric constant out of allowed range.")
        return val
    if isinstance(node, ast.Name):
        if node.id in _SAFE_MATH_CONSTS:
            return _SAFE_MATH_CONSTS[node.id]
        raise ValueError(f"Unknown symbol '{node.id}'.")
    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return float(op_fn(_eval_ast_node(node.operand)))
    if isinstance(node, ast.BinOp):
        op_fn = _BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > _MAX_CALC_POWER:
                raise ValueError(f"Exponent magnitude exceeds limit ({_MAX_CALC_POWER}).")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ValueError("Division by zero.")
        result = float(op_fn(left, right))
        if not math.isfinite(result) or abs(result) > _MAX_CALC_ABS:
            raise ValueError("Calculation result out of finite range.")
        return result
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise ValueError("Only direct positional calls to safe math functions are allowed.")
        fn = _SAFE_MATH_FUNCS.get(node.func.id)
        if fn is None:
            raise ValueError(f"Disallowed function '{node.func.id}'.")
        args = [_eval_ast_node(arg) for arg in node.args]
        if not args:
            raise ValueError(f"Function '{node.func.id}' requires at least one argument.")
        if node.func.id == "pow" and len(args) >= 2 and abs(args[1]) > _MAX_CALC_POWER:
            raise ValueError(f"Exponent magnitude exceeds limit ({_MAX_CALC_POWER}).")
        try:
            result = float(fn(*args))
        except (TypeError, OverflowError) as exc:
            raise ValueError(f"Invalid math arguments for '{node.func.id}': {exc}") from exc
        if not math.isfinite(result) or abs(result) > _MAX_CALC_ABS:
            raise ValueError("Calculation result out of finite range.")
        return result
    raise ValueError(f"Disallowed expression construct: {type(node).__name__}")


def safe_calculate(expression: str) -> dict[str, Any]:
    """Evaluate a mathematical expression safely using a restricted AST (never eval/exec)."""
    expr = expression.strip()
    if not expr:
        raise ValueError("expression must be non-empty.")
    if len(expr) > _MAX_CALC_EXPR_LEN:
        raise ValueError(f"expression exceeds {_MAX_CALC_EXPR_LEN} characters.")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid math syntax: {exc.msg}") from exc
    value = _eval_ast_node(tree)
    formatted: int | float = int(value) if value.is_integer() and abs(value) <= 10**15 else round(value, 10)
    return {"expression": expr, "result": formatted}


def current_datetime_tool(tz_offset_hours: float = 0.0) -> dict[str, Any]:
    """Return current date, time, weekday, and ISO-8601 timestamp for a fixed UTC offset."""
    if not (-12.0 <= tz_offset_hours <= 14.0):
        raise ValueError("tz_offset_hours must be between -12 and 14.")
    tz = timezone(timedelta(hours=float(tz_offset_hours)))
    now = datetime.now(tz)
    return {
        "iso": now.isoformat(timespec="seconds"),
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "weekday": now.strftime("%A"),
        "utc_offset_hours": tz_offset_hours,
    }


_LINEAR_UNITS: dict[str, tuple[str, float]] = {
    # length (base: meter)
    "m": ("length", 1.0),
    "meter": ("length", 1.0),
    "meters": ("length", 1.0),
    "km": ("length", 1000.0),
    "cm": ("length", 0.01),
    "mm": ("length", 0.001),
    "mi": ("length", 1609.344),
    "mile": ("length", 1609.344),
    "miles": ("length", 1609.344),
    "yd": ("length", 0.9144),
    "ft": ("length", 0.3048),
    "in": ("length", 0.0254),
    # mass (base: kilogram)
    "kg": ("mass", 1.0),
    "g": ("mass", 0.001),
    "mg": ("mass", 1e-6),
    "lb": ("mass", 0.45359237),
    "oz": ("mass", 0.028349523125),
    # data (base: byte)
    "b": ("data", 1.0),
    "kb": ("data", 1000.0),
    "mb": ("data", 1_000_000.0),
    "gb": ("data", 1_000_000_000.0),
    "tb": ("data", 1_000_000_000_000.0),
    "kib": ("data", 1024.0),
    "mib": ("data", 1024.0**2),
    "gib": ("data", 1024.0**3),
    # time (base: second)
    "s": ("time", 1.0),
    "sec": ("time", 1.0),
    "ms": ("time", 0.001),
    "min": ("time", 60.0),
    "h": ("time", 3600.0),
    "hr": ("time", 3600.0),
    "d": ("time", 86400.0),
}
_TEMP_UNITS = {"c", "celsius", "f", "fahrenheit", "k", "kelvin"}


def _norm_temp_unit(unit: str) -> str:
    u = unit.strip().lower()
    if u in ("c", "celsius"):
        return "c"
    if u in ("f", "fahrenheit"):
        return "f"
    if u in ("k", "kelvin"):
        return "k"
    raise ValueError(f"Unknown temperature unit '{unit}'.")


def convert_units(value: float, from_unit: str, to_unit: str) -> dict[str, Any]:
    """Convert numeric values across length, mass, temperature, data size, and time."""
    if not math.isfinite(float(value)):
        raise ValueError("value must be finite.")
    src = from_unit.strip().lower()
    dst = to_unit.strip().lower()

    if src in _TEMP_UNITS or dst in _TEMP_UNITS:
        if src not in _TEMP_UNITS or dst not in _TEMP_UNITS:
            raise ValueError(f"Incompatible units: '{from_unit}' -> '{to_unit}'.")
        s_t, d_t = _norm_temp_unit(src), _norm_temp_unit(dst)
        c_val = (
            float(value)
            if s_t == "c"
            else (float(value) - 32.0) * 5.0 / 9.0
            if s_t == "f"
            else float(value) - 273.15
        )
        out_val = c_val if d_t == "c" else c_val * 9.0 / 5.0 + 32.0 if d_t == "f" else c_val + 273.15
        return {"value": value, "from_unit": from_unit, "to_unit": to_unit, "result": round(out_val, 6)}

    if src not in _LINEAR_UNITS or dst not in _LINEAR_UNITS:
        raise ValueError(f"Unsupported unit(s): '{from_unit}' -> '{to_unit}'.")
    src_cat, src_factor = _LINEAR_UNITS[src]
    dst_cat, dst_factor = _LINEAR_UNITS[dst]
    if src_cat != dst_cat:
        raise ValueError(f"Incompatible unit categories: {src_cat} ('{from_unit}') vs {dst_cat} ('{to_unit}').")
    converted = (float(value) * src_factor) / dst_factor
    return {"value": value, "from_unit": from_unit, "to_unit": to_unit, "result": round(converted, 8)}


def analyze_text(text: str, top_n: int = 5) -> dict[str, Any]:
    """Compute word, character, sentence, reading-time, and top-keyword statistics."""
    if len(text) > _MAX_ANALYZE_CHARS:
        raise ValueError(f"text exceeds {_MAX_ANALYZE_CHARS} characters.")
    if top_n < 1 or top_n > 20:
        raise ValueError("top_n must be between 1 and 20.")
    words = _WORD_RE.findall(text)
    sentences = [s for s in _SENT_RE.split(text.strip()) if s.strip()] if text.strip() else []
    lines = text.splitlines() if text else []
    filtered = [w.lower() for w in words if w.lower() not in _STOPWORDS and len(w) > 1]
    top_words = [{"word": w, "count": c} for w, c in Counter(filtered).most_common(top_n)]
    return {
        "characters": len(text),
        "words": len(words),
        "sentences": len(sentences),
        "lines": len(lines),
        "reading_time_min": round(len(words) / 200.0, 2),
        "top_keywords": top_words,
    }


def inspect_json(json_text: str, path: Optional[str] = None) -> dict[str, Any]:
    """Validate a JSON string and optionally extract a dot-separated field/index path."""
    if len(json_text) > _MAX_JSON_CHARS:
        raise ValueError(f"json_text exceeds {_MAX_JSON_CHARS} characters.")
    data = json.loads(json_text)
    cur: Any = data
    if path:
        for segment in path.split("."):
            if isinstance(cur, dict):
                if segment not in cur:
                    raise KeyError(f"Key '{segment}' not found in JSON path '{path}'.")
                cur = cur[segment]
            elif isinstance(cur, list):
                try:
                    idx = int(segment)
                    cur = cur[idx]
                except (ValueError, IndexError) as exc:
                    raise KeyError(f"Invalid list index '{segment}' in JSON path '{path}'.") from exc
            else:
                raise KeyError(f"Cannot traverse '{segment}' into {type(cur).__name__}.")
    summary: dict[str, Any] = {"valid": True, "type": type(cur).__name__, "value": cur}
    if isinstance(cur, dict):
        summary["keys"] = list(cur.keys())[:30]
    elif isinstance(cur, list):
        summary["length"] = len(cur)
    return summary


@dataclass(frozen=True)
class ToolResult:
    name: str
    ok: bool
    output: str
    error: Optional[str] = None
    duration_ms: float = 0.0


def _coerce_arg(val: Any, expected_type: str, name: str) -> Any:
    if expected_type == "string":
        if not isinstance(val, str):
            return str(val)
        return val
    if expected_type == "integer":
        if isinstance(val, bool):
            raise TypeError(f"Argument '{name}' must be an integer, not bool.")
        if isinstance(val, int):
            return val
        if isinstance(val, float) and val.is_integer():
            return int(val)
        if isinstance(val, str):
            return int(val.strip())
        raise TypeError(f"Argument '{name}' must be an integer.")
    if expected_type == "number":
        if isinstance(val, bool):
            raise TypeError(f"Argument '{name}' must be a number, not bool.")
        if isinstance(val, (int, float)):
            return float(val)
        if isinstance(val, str):
            return float(val.strip())
        raise TypeError(f"Argument '{name}' must be a number.")
    if expected_type == "boolean":
        if isinstance(val, bool):
            return val
        if isinstance(val, str) and val.strip().lower() in ("true", "false"):
            return val.strip().lower() == "true"
        raise TypeError(f"Argument '{name}' must be a boolean.")
    return val


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]
    max_output_chars: int = 4000

    def validate_and_coerce(self, arguments: Optional[dict[str, Any]]) -> dict[str, Any]:
        if arguments is None:
            raw: dict[str, Any] = {}
        elif isinstance(arguments, str):
            raw = json.loads(arguments) if arguments.strip() else {}
        elif isinstance(arguments, dict):
            raw = arguments
        else:
            raise TypeError(f"Tool '{self.name}' arguments must be a dict.")
        if not isinstance(raw, dict):
            raise TypeError(f"Tool '{self.name}' arguments must decode to a JSON object.")

        props = self.parameters.get("properties") or {}
        required = self.parameters.get("required") or []
        for req_key in required:
            if req_key not in raw or raw[req_key] is None:
                raise ValueError(f"Missing required argument '{req_key}' for tool '{self.name}'.")

        cleaned: dict[str, Any] = {}
        for key, val in raw.items():
            if key not in props or val is None:
                continue
            spec = props[key]
            expected_type = spec.get("type", "string")
            coerced = _coerce_arg(val, expected_type, key)
            if "enum" in spec and coerced not in spec["enum"]:
                raise ValueError(f"Argument '{key}' must be one of {spec['enum']}, got {coerced!r}.")
            cleaned[key] = coerced
        return cleaned

    def execute(
        self,
        arguments: Optional[dict[str, Any]] = None,
        *,
        secrets: Sequence[str] = (),
    ) -> ToolResult:
        t0 = time.perf_counter()
        try:
            kwargs = self.validate_and_coerce(arguments)
            result = self.handler(**kwargs)
            if isinstance(result, str):
                text = result
            else:
                text = json.dumps(result, ensure_ascii=False, default=str)
            text = redact_secrets(text, *secrets)
            if len(text) > self.max_output_chars:
                text = text[: self.max_output_chars - 18] + "\n...[truncated]"
            return ToolResult(
                name=self.name,
                ok=True,
                output=text,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except Exception as exc:
            err = redact_secrets(f"{type(exc).__name__}: {exc}", *secrets)
            return ToolResult(
                name=self.name,
                ok=False,
                output=json.dumps({"error": err}),
                error=err,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Registry managing validation, schema export, and safe execution of agent tools."""

    def __init__(self, *, secrets: Sequence[str] = (), max_output_chars: int = 4000):
        self._tools: dict[str, Tool] = {}
        self._secrets = tuple(s for s in secrets if s)
        self.max_output_chars = max_output_chars

    def register(self, tool: Tool) -> None:
        if not tool.name or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", tool.name):
            raise ValueError(f"Invalid tool name: {tool.name!r}")
        if tool.max_output_chars > self.max_output_chars:
            tool.max_output_chars = self.max_output_chars
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> bool:
        return self._tools.pop(name, None) is not None

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def to_openai_tools(self) -> list[dict[str, Any]]:
        return [t.to_openai_schema() for t in self._tools.values()]

    def execute(self, name: str, arguments: Optional[dict[str, Any]] = None) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            available = ", ".join(self._tools.keys()) or "none"
            err = f"Unknown tool '{name}'. Available tools: {available}."
            return ToolResult(name=name, ok=False, output=json.dumps({"error": err}), error=err)
        return tool.execute(arguments, secrets=self._secrets)


def build_default_registry(
    *,
    store=None,
    client=None,
    settings: Optional[Settings] = None,
    include_rag: bool = True,
    enabled_tools: Optional[Sequence[str]] = None,
) -> ToolRegistry:
    """Create a ToolRegistry preloaded with basic utility tools and optional RAG knowledge tools."""
    s = settings or Settings()
    secrets = (s.api_key, s.spark_api_key)
    max_chars = getattr(s, "agent_max_output_chars", 4000)
    registry = ToolRegistry(secrets=secrets, max_output_chars=max_chars)

    tools: list[Tool] = [
        Tool(
            name="calculator",
            description="Safely evaluate a mathematical expression (arithmetic, powers, sqrt, sin, cos, log, abs, round, pi, e).",
            parameters={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Math expression to evaluate, e.g. 'sqrt(144) * 25 + 10'.",
                    }
                },
                "required": ["expression"],
            },
            handler=safe_calculate,
            max_output_chars=max_chars,
        ),
        Tool(
            name="current_datetime",
            description="Get the current date, time, weekday, and ISO-8601 timestamp (optionally at a UTC offset).",
            parameters={
                "type": "object",
                "properties": {
                    "tz_offset_hours": {
                        "type": "number",
                        "description": "UTC offset in hours from -12 to 14 (default 0.0 for UTC).",
                    }
                },
                "required": [],
            },
            handler=current_datetime_tool,
            max_output_chars=max_chars,
        ),
        Tool(
            name="unit_converter",
            description="Convert values between length (m, km, mi, ft, in), mass (kg, g, lb, oz), temperature (C, F, K), data (B, KB, MB, GB, KiB, MiB, GiB), and time (s, ms, min, h, d).",
            parameters={
                "type": "object",
                "properties": {
                    "value": {"type": "number", "description": "Numeric value to convert."},
                    "from_unit": {"type": "string", "description": "Source unit symbol (e.g. 'km', 'C', 'gb')."},
                    "to_unit": {"type": "string", "description": "Target unit symbol (e.g. 'mi', 'F', 'mib')."},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
            handler=convert_units,
            max_output_chars=max_chars,
        ),
        Tool(
            name="text_analyzer",
            description="Count characters, words, sentences, lines, reading time, and top keywords in a text passage.",
            parameters={
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Input text to analyze."},
                    "top_n": {"type": "integer", "description": "Number of top keywords to return (1-20)."},
                },
                "required": ["text"],
            },
            handler=analyze_text,
            max_output_chars=max_chars,
        ),
        Tool(
            name="json_inspector",
            description="Validate a JSON string and optionally extract a nested field or array item via dot-separated path.",
            parameters={
                "type": "object",
                "properties": {
                    "json_text": {"type": "string", "description": "Raw JSON payload to validate/inspect."},
                    "path": {"type": "string", "description": "Optional dot-path, e.g. 'user.roles.0'."},
                },
                "required": ["json_text"],
            },
            handler=inspect_json,
            max_output_chars=max_chars,
        ),
    ]

    if include_rag and store is not None:
        from .pipeline import RAGPipeline

        rag = RAGPipeline(store, client, s)

        def _list_docs() -> dict[str, Any]:
            docs = store.list_documents()
            return {
                "stats": store.stats(),
                "documents": [
                    {
                        "name": d["name"],
                        "n_chunks": d["n_chunks"],
                        "chunk_strategy": d.get("chunk_strategy", "semantic"),
                    }
                    for d in docs
                ],
            }

        def _rag_search(query: str, pipeline: str = "hybrid", top_k: int = 4) -> dict[str, Any]:
            if store.stats()["chunks"] == 0:
                return {"hits": [], "note": "No documents are indexed in the vector store."}
            eff_pipe = pipeline.strip().lower()
            kwargs: dict[str, Any] = {"top_k": max(1, min(int(top_k), 10))}
            if not s.has_embedding_key() or client is None:
                if eff_pipe in ("dense", "hybrid", "mmr"):
                    eff_pipe = "sparse"
                else:
                    kwargs["alpha"] = 0.0
            hits = rag.retrieve(query, pipeline=eff_pipe, **kwargs)
            return {
                "pipeline_used": eff_pipe,
                "hits": [
                    {
                        "source": h.chunk.doc_name,
                        "page": h.chunk.page,
                        "score": round(h.score, 4),
                        "text": h.chunk.text[:600],
                    }
                    for h in hits
                ],
            }

        tools.extend(
            [
                Tool(
                    name="list_documents",
                    description="List all documents currently indexed in the local RAG knowledge base.",
                    parameters={"type": "object", "properties": {}, "required": []},
                    handler=_list_docs,
                    max_output_chars=max_chars,
                ),
                Tool(
                    name="rag_search",
                    description="Search the indexed RAG knowledge base for relevant passages using hybrid, dense, sparse, mmr, rerank, or multi_query pipelines.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Search query for the knowledge base."},
                            "pipeline": {
                                "type": "string",
                                "enum": ["hybrid", "dense", "sparse", "mmr", "rerank", "multi_query"],
                                "description": "Retrieval pipeline to run (default 'hybrid').",
                            },
                            "top_k": {"type": "integer", "description": "Number of passages to return (1-10)."},
                        },
                        "required": ["query"],
                    },
                    handler=_rag_search,
                    max_output_chars=max_chars,
                ),
            ]
        )

    allowed_set = {t.strip() for t in enabled_tools} if enabled_tools is not None else None
    for tool in tools:
        if allowed_set is None or tool.name in allowed_set:
            registry.register(tool)

    return registry
