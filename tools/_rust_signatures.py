"""Read the Python-facing types of the `mboostrs-py` bindings from their Rust source.

`tools/generate_rust_stub.py` takes each symbol's argument names and defaults
from the compiled module, where PyO3 records them in ``__text_signature__``.
PyO3 does not record argument or return types, so this module reads them from
the `#[pyfunction]` and `#[pymethods]` items in `crates/mboostrs-py/src` and
maps each Rust type to the Python type PyO3 accepts or returns for it.

The parser is deliberately narrow: it understands the shapes of signature
that appear in the binding crate and returns ``Any`` for a type it does not
know, which `unknown_types` lists so a new shape is noticed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

#: numpy scalar type for each Rust element type of a numpy array.
_DTYPES = {
    "f64": "np.float64",
    "f32": "np.float32",
    "i64": "np.int64",
    "i32": "np.int32",
    "i16": "np.int16",
    "i8": "np.int8",
    "u64": "np.uint64",
    "u32": "np.uint32",
    "u16": "np.uint16",
    "u8": "np.uint8",
    "usize": "np.uintp",
    "isize": "np.intp",
    "bool": "np.bool_",
}

_INTS = {"i8", "i16", "i32", "i64", "i128", "isize", "u8", "u16", "u32", "u64", "u128", "usize"}
_FLOATS = {"f32", "f64"}
_STRINGS = {"String", "str", "&str", "Cow<str>", "PyString", "PyBackedStr"}

_ATTRIBUTE = re.compile(r"#\[(?P<body>[^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*)\]")
_FN = re.compile(r"\bfn\s+(?P<name>\w+)\s*(?:<[^>]*>)?\s*\(")
_IMPL = re.compile(r"\bimpl\s+(?P<name>\w+)\s*\{")
_PYCLASS = re.compile(r"#\[pyclass(?:\((?P<args>[^)]*)\))?\]\s*(?:#\[[^\]]*\]\s*)*(?:pub(?:\([^)]*\))?\s+)?struct\s+(?P<name>\w+)")


@dataclass
class Signature:
    """The Python-facing types of one binding: argument name to type, and the return type."""

    arguments: dict[str, str]
    returns: str
    getter: bool = False


@dataclass
class Bindings:
    functions: dict[str, Signature] = field(default_factory=dict)
    methods: dict[tuple[str, str], Signature] = field(default_factory=dict)
    unknown_types: set[str] = field(default_factory=set)


def _split_top_level(text: str, separator: str = ",") -> list[str]:
    parts, depth, current = [], 0, ""
    for character in text:
        if character in "<([{":
            depth += 1
        elif character in ">)]}":
            depth -= 1
        if character == separator and depth == 0:
            parts.append(current)
            current = ""
            continue
        current += character
    if current.strip():
        parts.append(current)
    return [part.strip() for part in parts if part.strip()]


def _matching(text: str, start: int, open_: str, close: str) -> int:
    """Index just past the bracket that closes the one at ``start``."""
    depth = 0
    for index in range(start, len(text)):
        if text[index] == open_:
            depth += 1
        elif text[index] == close:
            depth -= 1
            if depth == 0:
                return index + 1
    raise ValueError(f"unbalanced {open_!r} at {start}")


def _strip_comments(source: str) -> str:
    source = re.sub(r"/\*.*?\*/", "", source, flags=re.S)
    return re.sub(r"//[^\n]*", "", source)


def _generic(type_text: str) -> tuple[str, list[str]]:
    """``Outer<A, B>`` as ``("Outer", ["A", "B"])``; a plain name has no arguments."""
    if "<" not in type_text or not type_text.endswith(">"):
        return type_text, []
    head, _, rest = type_text.partition("<")
    return head.strip(), _split_top_level(rest[:-1])


class _Mapper:
    def __init__(self, classes: dict[str, str], aliases: dict[str, str], unknown: set[str]) -> None:
        self.classes = classes
        self.aliases = aliases
        self.unknown = unknown

    def __call__(self, rust: str, *, argument: bool) -> str:
        text = re.sub(r"'\w+\s*,?\s*", "", rust).replace("<>", "").strip()  # drop lifetimes
        text = re.sub(r"\s+", " ", text).replace("< ", "<").replace(" >", ">")
        text = text.replace("&mut ", "").lstrip("&").strip()
        text = re.sub(r"^(?:\w+::)+", "", text)
        if text in ("", "()"):
            return "None"
        if text.startswith("(") and text.endswith(")"):
            items = [self(item, argument=argument) for item in _split_top_level(text[1:-1])]
            return f"tuple[{', '.join(items)}]"
        if text in _FLOATS:
            return "float"
        if text in _INTS:
            return "int"
        if text == "bool":
            return "bool"
        if text in _STRINGS or text.startswith("Cow<"):
            return "str"
        if text in self.classes:
            return self.classes[text]
        if text in self.aliases:
            return self(self.aliases[text], argument=argument)
        head, args = _generic(text)
        head = re.sub(r"^(?:\w+::)+", "", head)
        if head in ("PyResult", "Result"):
            return self(args[0], argument=argument)
        if head == "Option":
            inner = self(args[0], argument=argument)
            return inner if inner in ("Any", "None") else f"{inner} | None"
        if head in ("Vec", "VecDeque"):
            return f"{'Sequence' if argument else 'list'}[{self(args[0], argument=argument)}]"
        if head in ("HashMap", "BTreeMap", "IndexMap"):
            key, value = (self(item, argument=argument) for item in args[:2])
            return f"{'Mapping' if argument else 'dict'}[{key}, {value}]"
        if head in ("HashSet", "BTreeSet"):
            return f"set[{self(args[0], argument=argument)}]"
        if head in ("PyReadonlyArray1", "PyReadonlyArray2", "PyReadwriteArray1", "PyReadwriteArray2",
                    "PyArray1", "PyArray2", "PyReadonlyArrayDyn", "PyArrayDyn"):
            return f"npt.NDArray[{_DTYPES.get(args[0], 'Any')}]"
        if head in ("PyArrayLike1", "PyArrayLike2", "PyArrayLikeDyn"):
            return "npt.ArrayLike" if argument else f"npt.NDArray[{_DTYPES.get(args[0], 'Any')}]"
        if head in ("Bound", "Py", "Borrowed", "PyRef", "PyRefMut"):
            return self(args[-1], argument=argument) if args else "Any"
        if text in ("PyAny", "PyObject", "Self"):
            return "Any"
        if text == "PyDict":
            return "dict[str, Any]"
        if text == "PyList":
            return "list[Any]"
        if text == "PyTuple":
            return "tuple[Any, ...]"
        if text in ("PyFloat",):
            return "float"
        if text in ("PyInt", "PyLong"):
            return "int"
        if text == "PyBool":
            return "bool"
        if text == "PyBytes" or text == "Vec<u8>":
            return "bytes"
        self.unknown.add(rust.strip())
        return "Any"


def _attributes_before(source: str, position: int) -> list[str]:
    """The ``#[...]`` attributes directly above the item that starts at ``position``."""
    head = re.sub(r"(?:\bpub(?:\([^)]*\))?\s*)?$", "", source[:position].rstrip()).rstrip()
    found: list[str] = []
    while head.endswith("]"):
        start = head.rfind("#[")
        if start < 0:
            break
        found.append(head[start + 2:-1].strip())
        head = head[:start].rstrip()
    return found


def _impl_ranges(source: str) -> list[tuple[int, int, str, bool]]:
    ranges = []
    for match in _IMPL.finditer(source):
        brace = match.end() - 1
        end = _matching(source, brace, "{", "}")
        pymethods = any(attr == "pymethods" for attr in _attributes_before(source, match.start()))
        ranges.append((match.start(), end, match.group("name"), pymethods))
    return ranges


def _python_name(attributes: list[str], fn_name: str) -> str:
    for attr in attributes:
        found = re.search(r'name\s*=\s*"([^"]+)"', attr)
        if found and (attr.startswith("pyo3") or attr.startswith("pyfunction")):
            return found.group(1)
        getter = re.fullmatch(r"getter\((\w+)\)", attr)
        if getter:
            return getter.group(1)
    if "getter" in attributes and fn_name.startswith("get_"):
        return fn_name[len("get_"):]
    return fn_name


def read(crate_source: Path) -> Bindings:
    """The binding signatures of every ``.rs`` file under ``crate_source``."""
    sources = {path: _strip_comments(path.read_text()) for path in sorted(crate_source.glob("*.rs"))}
    classes: dict[str, str] = {}
    for source in sources.values():
        for match in _PYCLASS.finditer(source):
            args = match.group("args") or ""
            named = re.search(r'name\s*=\s*"([^"]+)"', args)
            classes[match.group("name")] = named.group(1) if named else match.group("name")

    aliases: dict[str, str] = {}
    for source in sources.values():
        for match in re.finditer(r"\btype\s+(\w+)\s*(?:<[^>=]*>)?\s*=\s*(.*?);", source, flags=re.S):
            aliases[match.group(1)] = match.group(2)

    bindings = Bindings()
    mapper = _Mapper(classes, aliases, bindings.unknown_types)
    for source in sources.values():
        impls = _impl_ranges(source)
        for match in _FN.finditer(source):
            attributes = _attributes_before(source, match.start())
            owner = next(((name, py) for start, end, name, py in impls if start < match.start() < end), None)
            is_function = any(attr.startswith("pyfunction") for attr in attributes)
            is_method = owner is not None and owner[1]
            if not (is_function or is_method):
                continue
            open_paren = match.end() - 1
            close_paren = _matching(source, open_paren, "(", ")")
            parameters = _split_top_level(source[open_paren + 1:close_paren - 1])
            tail = source[close_paren:source.index("{", close_paren)]
            tail = tail.split(" where ")[0]
            returns_rust = tail.split("->", 1)[1].strip() if "->" in tail else "()"

            arguments: dict[str, str] = {}
            for parameter in parameters:
                if parameter in ("self", "&self", "&mut self") or ":" not in parameter:
                    continue
                name, rust_type = (piece.strip() for piece in parameter.split(":", 1))
                name = name.removeprefix("mut ").strip()
                bare = re.sub(r"'\w+\s*,?\s*", "", rust_type)
                if re.search(r"\bPython<", bare + "<") and bare.strip().startswith("Python"):
                    continue
                if re.match(r"&?\s*(?:Py)?(?:Ref|RefMut)<\s*Self\s*>", bare.replace("Py", "", 0)) or "Self>" in bare:
                    continue
                arguments[name.removeprefix("r#")] = mapper(rust_type, argument=True)

            signature = Signature(arguments, mapper(returns_rust, argument=False), getter="getter" in attributes
                                  or any(attr.startswith("getter(") for attr in attributes))
            python_name = _python_name(attributes, match.group("name"))
            if is_method:
                bindings.methods[(classes.get(owner[0], owner[0]), python_name)] = signature
            else:
                bindings.functions[python_name] = signature
    return bindings
