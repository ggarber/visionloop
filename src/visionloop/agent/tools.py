"""Tools a model can call, and the set of them a node offers.

A Toolset can be given to a node (e.g. AgentNode) when it is built, and changed at any time after:
add, remove or update tools from any thread, including from inside a tool while the node's tool
loop is running. The AgentNode reads the set at every turn of its loop, so a change shows up on the
model's next turn.
"""

import dataclasses
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)


@dataclass
class Tool:
    """A function the model can call. `parameters` is a JSON Schema; `fn(arguments: dict)` returns
    something JSON-serializable."""
    name: str
    description: str
    parameters: dict
    fn: Callable[[dict], Any]

    def schema(self):
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": self.parameters}}


class Toolset:
    """A thread-safe, ordered set of tools, by name."""

    def __init__(self, tools=()):
        self._lock = threading.RLock()
        self._tools = {}
        for tool in tools:
            self.add(tool)

    @classmethod
    def of(cls, tools):
        """`tools` as a Toolset: the same object if it already is one (so changes to it stay
        visible), a new one from an iterable of Tools, or an empty one for None."""
        if isinstance(tools, Toolset):
            return tools
        return cls(tools or ())

    # -- changing it ----------------------------------------------------------
    def add(self, tool, replace=False):
        """Adds `tool`. A tool with the same name raises ValueError unless `replace`."""
        if not isinstance(tool, Tool):
            raise TypeError("expected a Tool, got %s" % type(tool).__name__)
        with self._lock:
            if tool.name in self._tools and not replace:
                raise ValueError("tool %r is already in the set (use replace=True)" % tool.name)
            self._tools[tool.name] = tool
        return tool

    def remove(self, name):
        """Removes the tool called `name`; returns it, or None if there was none."""
        with self._lock:
            return self._tools.pop(name, None)

    def update(self, name, /, **changes):
        """Changes fields of a tool (description, parameters, fn; or name, to rename it). Returns
        the new Tool; KeyError if there is no such tool. The change is atomic: readers see the old
        tool or the new one, never a mix."""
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

    def schemas(self):
        """The tools' schemas, as they are now."""
        with self._lock:
            return [t.schema() for t in self._tools.values()]

    def call(self, name, arguments):
        """The tool's result; failures come back as {"error": ...} for the model to read. The tool
        runs outside the set's lock, so it may change the set itself."""
        tool = self.get(name)
        if tool is None:
            return {"error": "unknown tool %s" % name}
        try:
            return tool.fn(arguments)
        except Exception as e:
            log.exception("Tool %s failed", name)
            return {"error": str(e)}
