"""Record static contract evidence for names in the healpy compatibility ledger.

This does not execute the APIs or infer the absence of errors or mutation.
Use the specified healpy 1.18.1 environment and review untested behavior later.
"""

import argparse
import ast
import inspect
import json
import re
import textwrap
from pathlib import Path

import healpy


ROOT = Path(__file__).resolve().parents[1]
DATA_ARGUMENTS = {"filename", "file", "filepath", "datapath", "use_weights", "use_pixel_weights", "pixwin", "beam_window"}
MUTATION_ARGUMENTS = {"inplace", "copy", "overwrite", "out", "output", "buff"}
IO_CALLS = {"open", "get_pkg_data_filename", "get_pkg_data_contents", "writeto", "read_map", "write_map", "read_alm", "write_alm", "read_cl", "write_cl"}


def inspect_name(name, source_root):
    """Collect source location, directly written raises, and relevant arguments."""
    obj = healpy
    for part in name.split(".")[1:]:
        obj = getattr(obj, part)
    record = {"name": name, "kind": type(obj).__name__, "source": None, "source_kind": None,
              "syntactic_raises": None, "data_arguments": None,
              "mutation_arguments": None, "parameter_writes": None,
              "assertions_present": None, "deprecated_decorators": None,
              "parameters": None, "possible_io_calls": None, "warning_calls": None,
              "reference_identity": None}
    try:
        signature = inspect.signature(obj)
    except (TypeError, ValueError):
        signature = None
    if signature is not None:
        record["parameters"] = [
            {"name": param.name, "kind": param.kind.name,
             "required": param.default is inspect.Parameter.empty and param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD),
             "default": None if param.default is inspect.Parameter.empty else repr(param.default)}
            for param in signature.parameters.values()
        ]
        record["data_arguments"] = [param for param in signature.parameters if param in DATA_ARGUMENTS]
        record["mutation_arguments"] = [param for param in signature.parameters if param in MUTATION_ARGUMENTS]
    source_obj = obj.fget if isinstance(obj, property) else obj.__init__ if inspect.isclass(obj) else obj
    module = getattr(source_obj, "__module__", None)
    qualname = getattr(source_obj, "__qualname__", None)
    if module and qualname:
        record["reference_identity"] = f"{module}:{qualname}"
    if not (inspect.isfunction(source_obj) or inspect.ismethod(source_obj)):
        if source_root is not None and inspect.isroutine(obj):
            module = getattr(obj, "__module__", "").rsplit(".", 1)[-1]
            source_path = source_root / "src" / f"{module}.pyx"
            if source_path.is_file():
                lines = source_path.read_text().splitlines()
                function_name = getattr(obj, "__name__", "")
                start = next((i for i, line in enumerate(lines) if re.match(rf"^(?:def|cpdef)\s+{re.escape(function_name)}\s*\(", line)), None)
                if start is not None:
                    end = next((i for i in range(start + 1, len(lines)) if re.match(r"^(?:def|cpdef|cdef|class)\s+", lines[i])), len(lines))
                    body = lines[start:end]
                    record["source"] = f"healpy-sdist/src/{module}.pyx:{start + 1}"
                    record["source_kind"] = "cython"
                    record["syntactic_raises"] = sorted({match.group(1) for line in body if (match := re.match(r"^\s+raise\s+([\w.]+)", line))})
                    record["assertions_present"] = any(re.match(r"^\s+assert\b", line) for line in body)
        return record
    original = inspect.unwrap(source_obj)
    try:
        source = inspect.getsourcefile(original)
        lines, first = inspect.getsourcelines(original)
        node = ast.parse(textwrap.dedent("".join(lines)))
    except (OSError, TypeError, IndentationError, SyntaxError):
        return record
    package = Path(healpy.__file__).resolve().parent
    try:
        relative = str(Path(source).resolve().relative_to(package))
    except ValueError:
        relative = str(source)
    record["source"] = f"healpy/{relative}:{first}"
    record["source_kind"] = "python"
    exceptions = set()
    parameter_writes = set()
    io_calls = set()
    warning_calls = set()
    for item in ast.walk(node):
        if isinstance(item, ast.Raise) and item.exc is not None:
            exception = item.exc.func if isinstance(item.exc, ast.Call) else item.exc
            exceptions.add(ast.unparse(exception))
        if isinstance(item, ast.Call):
            called = ast.unparse(item.func)
            leaf = called.rsplit(".", 1)[-1]
            if leaf in IO_CALLS:
                io_calls.add(called)
            if leaf in ("warn", "warning", "warn_explicit"):
                warning_calls.add(called)
        targets = item.targets if isinstance(item, ast.Assign) else [item.target] if isinstance(item, (ast.AnnAssign, ast.AugAssign)) else []
        for target in targets:
            for candidate in ast.walk(target):
                if not isinstance(candidate, (ast.Subscript, ast.Attribute)):
                    continue
                root = candidate
                while isinstance(root, (ast.Subscript, ast.Attribute)):
                    root = root.value
                if isinstance(root, ast.Name) and signature is not None and root.id in signature.parameters:
                    parameter_writes.add(ast.unparse(candidate))
    record["syntactic_raises"] = sorted(exceptions)
    record["parameter_writes"] = sorted(parameter_writes)
    record["possible_io_calls"] = sorted(io_calls)
    record["warning_calls"] = sorted(warning_calls)
    record["assertions_present"] = any(isinstance(item, ast.Assert) for item in ast.walk(node))
    functions = [item for item in node.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))]
    record["deprecated_decorators"] = [ast.unparse(decorator) for function in functions for decorator in function.decorator_list if "deprecat" in ast.unparse(decorator).lower()]
    return record


def main():
    """Generate an auditable, versioned snapshot without copying upstream docs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, help="Extracted matching healpy 1.18.1 sdist, for Cython source locations.")
    args = parser.parse_args()
    if healpy.__version__ != "1.18.1":
        raise RuntimeError("the reference inventory requires healpy 1.18.1")
    text = (ROOT / "docs/compatibility.md").read_text()
    names = re.findall(r"^\| `(healpy\.[^`]+)` \|", text, re.MULTILINE)
    if len(names) != len(set(names)):
        raise ValueError("duplicate reference names in the compatibility ledger")
    records = [inspect_name(name, args.source_root) for name in names]
    output = {
        "healpy_version": healpy.__version__,
        "limitations": "Static source evidence only: raises may be delegated or caught; parameter writes can be conditional, aliased or absent from the source; I/O and warning calls may be conditional, indirect or missed; Cython raises are identified by text and native calls are not audited; arguments do not establish runtime mutation or data access; null means unavailable, not absent.",
        "records": records,
    }
    target = ROOT / "docs/reference_contract_evidence.json"
    target.write_text(json.dumps(output, indent=2) + "\n")
    print(f"Recorded static evidence for {len(records)} names in {target}")


if __name__ == "__main__":
    main()
