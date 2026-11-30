"""Tool registry: decorate a function with @tool and the LLM can call it.

The JSON schema is generated from the function signature + type hints, and
parameter descriptions are passed in the decorator.
"""
from __future__ import annotations

import inspect
import json
import traceback
import types
import typing
from dataclasses import dataclass, field
from typing import Any, Callable, get_type_hints

_TYPE_MAP = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


@dataclass
class Tool:
    name: str
    description: str
    func: Callable
    schema: dict
    dangerous: bool = False
    category: str = "general"
    extra: dict = field(default_factory=dict)

    def openai_spec(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": self.schema}}


TOOLS: dict[str, Tool] = {}


def tool(description: str, params: dict[str, str] | None = None, dangerous: bool = False, category: str = "general"):
    """Register a function as an LLM tool.

    params: {param_name: description}. Types/required-ness come from the signature.
    dangerous: if True the user is asked to confirm before it runs (see CONFIRM_MODE).
    """
    params = params or {}

    def deco(func: Callable):
        sig = inspect.signature(func)
        hints = get_type_hints(func)
        props, required = {}, []
        for pname, p in sig.parameters.items():
            t = hints.get(pname, str)
            if isinstance(t, types.UnionType) or getattr(t, "__origin__", None) is typing.Union:
                t = next((a for a in typing.get_args(t) if a is not type(None)), str)
            origin = getattr(t, "__origin__", None)
            jtype = _TYPE_MAP.get(origin or t, "string")
            prop: dict[str, Any] = {"type": jtype}
            if jtype == "array":
                prop["items"] = {"type": "string"}
            if pname in params:
                prop["description"] = params[pname]
            props[pname] = prop
            if p.default is inspect.Parameter.empty:
                required.append(pname)
        schema = {"type": "object", "properties": props, "required": required}
        TOOLS[func.__name__] = Tool(func.__name__, description, func, schema, dangerous, category)
        return func

    return deco


def run_tool(name: str, args_json: str | dict) -> str:
    t = TOOLS.get(name)
    if not t:
        return f"Error: unknown tool '{name}'."
    try:
        args = json.loads(args_json) if isinstance(args_json, str) else (args_json or {})
        if args is None or not isinstance(args, dict):
            args = {}
        cleaned_args = {}
        unused_args = {}
        props = t.schema.get("properties", {})
        sig = inspect.signature(t.func)
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        valid_params = set(sig.parameters.keys())
        for k, v in args.items():
            if not accepts_var_kw and k not in valid_params:
                unused_args[k] = v
                continue
            if v in ("None", "null", None):
                cleaned_args[k] = None
                continue
            jtype = props.get(k, {}).get("type")
            if jtype == "integer" and isinstance(v, str):
                try:
                    v = int(float(v))
                except ValueError:
                    pass
            elif jtype == "number" and isinstance(v, str):
                try:
                    v = float(v)
                except ValueError:
                    pass
            elif jtype == "boolean" and isinstance(v, str):
                if v.lower() in ("true", "1", "yes"):
                    v = True
                elif v.lower() in ("false", "0", "no"):
                    v = False
            cleaned_args[k] = v
        if not accepts_var_kw and len(unused_args) == 1:
            missing_req = [r for r in t.schema.get("required", []) if r not in cleaned_args]
            if len(missing_req) == 1:
                cleaned_args[missing_req[0]] = next(iter(unused_args.values()))
        result = t.func(**cleaned_args)
        if result is None:
            return "Done."
        if not isinstance(result, str):
            result = json.dumps(result, ensure_ascii=False, default=str, indent=1)
        return result[:20000]
    except Exception as e:  # noqa: BLE001 - surface errors to the LLM so it can recover
        return f"Error running {name}: {e}\n{traceback.format_exc(limit=2)}"
