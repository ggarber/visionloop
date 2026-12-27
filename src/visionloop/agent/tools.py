"""Tools a model can call, and the set of them a node offers.

A Toolset can be given to a node (e.g. AgentNode) when it is built, and changed at any time after:
add, remove or update tools from any thread, including from inside a tool while the node's tool
loop is running. The AgentNode reads the set at every turn of its loop, so a change shows up on the
model's next turn.
"""

import asyncio
import dataclasses
import inspect
import logging
import threading
import types
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Any, Union, get_args, get_origin, get_type_hints

log = logging.getLogger(__name__)


@dataclass
class ToolContext:
    """Hidden runtime context injected into tools that accept it (not shown in Tool.schema())."""

    node: Any = None
    tool_call_id: str | None = None
    turn: int = 0
    state: dict = field(default_factory=dict)


@dataclass
class ToolResult:
    """Optional wrapper returned by a tool to control whether the agent continues with another
    LLM turn (`run_llm=False` ends the loop silently after this turn)."""

    data: Any = None
    run_llm: bool = True


def _is_tool_context_type(annotation):
    if annotation is ToolContext:
        return True
    origin = get_origin(annotation)
    if origin is Annotated:
        return _is_tool_context_type(get_args(annotation)[0])
    if origin is types.UnionType or origin is Union:
        return any(_is_tool_context_type(a) for a in get_args(annotation) if a is not type(None))
    return False


def _detect_context_mode(fn):
    """Returns ('none', None), ('positional', None), or ('keyword', param_name)."""
    if getattr(fn, "_visionloop_ctx_mode", None) is not None:
        return fn._visionloop_ctx_mode
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return ("none", None)
    try:
        hints = get_type_hints(fn, include_extras=True)
    except Exception:
        hints = {}
    positional = []
    for p in sig.parameters.values():
        ann = hints.get(p.name, p.annotation)
        if _is_tool_context_type(ann):
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
                if len(positional) >= 1:
                    return ("positional", None)
            return ("keyword", p.name)
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            positional.append(p)
    if len(positional) >= 2:
        return ("positional", None)
    return ("none", None)


def _call_fn(fn, arguments, context):
    mode, param = _detect_context_mode(fn)
    if mode == "positional":
        return fn(arguments, context)
    if mode == "keyword":
        return fn(arguments, **{param: context})
    return fn(arguments)


@dataclass
class Tool:
    """A function the model can call. `parameters` is a JSON Schema; `fn(arguments: dict)` (or
    `fn(arguments, ctx)` when `fn` takes a `ToolContext` or second positional parameter) returns
    something JSON-serializable or a `ToolResult`. `fn` may be synchronous or async."""

    name: str
    description: str
    parameters: dict
    fn: Callable[..., Any]
    timeout_secs: float | None = None
    silent: bool = False
    phases: tuple[str, ...] | None = None

    def __post_init__(self):
        if self.phases is not None:
            self.phases = tuple(self.phases)

    def schema(self):
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }


def _parse_docstring_args(doc):
    """Extract parameter descriptions from Google/Sphinx-style `Args:` sections in a docstring."""
    if not doc:
        return {}
    descs = {}
    in_args = False
    current = None
    for raw in doc.splitlines():
        line = raw.strip()
        if line.lower() in ("args:", "arguments:", "parameters:"):
            in_args = True
            current = None
            continue
        if in_args:
            if not line:
                continue
            if line.lower().startswith(("returns:", "raises:", "example:", "examples:", "note:", "notes:")):
                in_args = False
                continue
            if ":" in line and not raw.startswith(" " * 8):
                param, rest = line.split(":", 1)
                param = param.split("(")[0].strip().lstrip("*")
                if param.isidentifier():
                    current = param
                    descs[current] = rest.strip()
                    continue
            if current is not None:
                descs[current] = (descs[current] + " " + line).strip()
    return descs


def _summary_from_doc(doc):
    if not doc:
        return ""
    lines = []
    for line in doc.splitlines():
        s = line.strip()
        if s.lower() in ("args:", "arguments:", "parameters:", "returns:", "raises:"):
            break
        if not s and lines:
            break
        if s:
            lines.append(s)
    return " ".join(lines)


def tool(fn=None, *, name=None, description=None, timeout_secs=None, silent=False, phases=None):
    """Decorator that turns a typed Python function into a `Tool` with Pydantic argument
    validation and auto-generated JSON Schema.

    Parameters annotated with `ToolContext` are hidden from the schema and injected at runtime.
    Supports both `@tool` and `@tool(name=..., description=..., timeout_secs=..., silent=..., phases=...)`.
    """

    def decorate(func):
        from pydantic import ConfigDict, Field, ValidationError, create_model

        sig = inspect.signature(func)
        try:
            hints = get_type_hints(func, include_extras=True)
        except Exception:
            hints = {}
        doc = inspect.getdoc(func) or ""
        arg_descs = _parse_docstring_args(doc)
        tool_name = name or func.__name__
        tool_desc = description if description is not None else _summary_from_doc(doc)

        ctx_param = None
        fields = {}
        for p in sig.parameters.values():
            if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue
            ann = hints.get(p.name, p.annotation)
            if ann is inspect.Parameter.empty:
                ann = Any
            if _is_tool_context_type(ann):
                ctx_param = p.name
                continue
            param_desc = arg_descs.get(p.name)
            base_type = ann
            if get_origin(ann) is Annotated:
                args = get_args(ann)
                base_type = args[0]
                for meta in args[1:]:
                    if isinstance(meta, str) and param_desc is None:
                        param_desc = meta
            default = ... if p.default is inspect.Parameter.empty else p.default
            field_info = Field(default=default, description=param_desc) if param_desc else default
            fields[p.name] = (base_type, field_info)

        args_model = create_model(f"{tool_name}_Args", __config__=ConfigDict(extra="forbid"), **fields)
        raw_schema = args_model.model_json_schema()
        parameters = {
            "type": "object",
            "properties": raw_schema.get("properties", {}),
        }
        if raw_schema.get("required"):
            parameters["required"] = raw_schema["required"]
        if "$defs" in raw_schema:
            parameters["$defs"] = raw_schema["$defs"]

        def _validate(arguments):
            try:
                validated = args_model.model_validate(arguments or {})
            except ValidationError as e:
                raise ValueError(str(e)) from e
            return {k: getattr(validated, k) for k in fields}

        if inspect.iscoroutinefunction(func):

            async def wrapped(arguments, ctx=None):
                kwargs = _validate(arguments)
                if ctx_param is not None:
                    kwargs[ctx_param] = ctx
                return await func(**kwargs)

        else:

            def wrapped(arguments, ctx=None):
                kwargs = _validate(arguments)
                if ctx_param is not None:
                    kwargs[ctx_param] = ctx
                return func(**kwargs)

        wrapped._visionloop_ctx_mode = ("positional", None) if ctx_param is not None else ("none", None)
        return Tool(
            name=tool_name,
            description=tool_desc,
            parameters=parameters,
            fn=wrapped,
            timeout_secs=timeout_secs,
            silent=silent,
            phases=phases,
        )

    if fn is not None:
        return decorate(fn)
    return decorate


class Toolset:
    """A thread-safe, ordered set of tools, by name."""

    def __init__(self, tools=()):
        self._lock = threading.RLock()
        self._tools = {}
        for t in tools:
            self.add(t)

    @classmethod
    def of(cls, tools):
        """`tools` as a Toolset: the same object if it already is one (so changes to it stay
        visible), a new one from an iterable of Tools, or an empty one for None."""
        if isinstance(tools, Toolset):
            return tools
        return cls(tools or ())

    # -- changing it ----------------------------------------------------------
    def add(self, t, replace=False):
        """Adds `t`. A tool with the same name raises ValueError unless `replace`."""
        if not isinstance(t, Tool):
            raise TypeError("expected a Tool, got %s" % type(t).__name__)
        with self._lock:
            if t.name in self._tools and not replace:
                raise ValueError("tool %r is already in the set (use replace=True)" % t.name)
            self._tools[t.name] = t
        return t

    def remove(self, name):
        """Removes the tool called `name`; returns it, or None if there was none."""
        with self._lock:
            return self._tools.pop(name, None)

    def update(self, name, /, **changes):
        """Changes fields of a tool (description, parameters, fn, timeout_secs, silent, phases; or
        name, to rename it). Returns the new Tool; KeyError if there is no such tool. The change
        is atomic: readers see the old tool or the new one, never a mix."""
        with self._lock:
            new = dataclasses.replace(self._tools[name], **changes)
            if new.name != name:
                if new.name in self._tools:
                    raise ValueError("tool %r is already in the set" % new.name)
                self._tools = {(new.name if k == name else k): v for k, v in self._tools.items()}
            self._tools[new.name] = new
            return new

    def clear(self):
        with self._lock:
            self._tools.clear()

    # -- reading it -------------------------------------------------------------
    def get(self, name):
        with self._lock:
            return self._tools.get(name)

    def names(self):
        with self._lock:
            return list(self._tools)

    @property
    def tools(self):
        """A snapshot {name: Tool}; changing it doesn't change the set (use add/remove/update)."""
        with self._lock:
            return dict(self._tools)

    def __contains__(self, name):
        with self._lock:
            return name in self._tools

    def __len__(self):
        with self._lock:
            return len(self._tools)

    def __iter__(self):
        return iter(list(self.tools.values()))

    def schemas(self, phase=None):
        """The tools' schemas, as they are now (filtered to `phase` when given)."""
        with self._lock:
            return [t.schema() for t in self._tools.values() if phase is None or t.phases is None or phase in t.phases]

    def call(self, name, arguments, *, context=None):
        """Synchronous tool call; failures come back as {"error": ...} for the model to read.
        The tool runs outside the set's lock, so it may change the set itself."""
        t = self.get(name)
        if t is None:
            return {"error": "unknown tool %s" % name}
        try:
            res = _call_fn(t.fn, arguments, context)
            if inspect.isawaitable(res):
                res = asyncio.run(res)
            return res
        except Exception as e:
            log.exception("Tool %s failed", name)
            return {"error": str(e)}

    async def acall(self, name, arguments, *, context=None):
        """Async tool call with optional `timeout_secs`; runs sync functions in a worker thread
        so the event loop never blocks. Failures come back as {"error": ...}."""
        t = self.get(name)
        if t is None:
            return {"error": "unknown tool %s" % name}
        try:
            if inspect.iscoroutinefunction(t.fn):
                coro = _call_fn(t.fn, arguments, context)
            else:
                coro = self._run_sync_in_thread(t.fn, arguments, context)
            if t.timeout_secs is not None:
                return await asyncio.wait_for(coro, timeout=t.timeout_secs)
            return await coro
        except (TimeoutError, asyncio.TimeoutError):
            log.warning("Tool %s timed out after %ss", name, t.timeout_secs)
            return {"error": "tool %s timed out after %ss" % (name, t.timeout_secs)}
        except Exception as e:
            log.exception("Tool %s failed", name)
            return {"error": str(e)}

    @staticmethod
    async def _run_sync_in_thread(fn, arguments, context):
        res = await asyncio.to_thread(_call_fn, fn, arguments, context)
        if inspect.isawaitable(res):
            return await res
        return res
