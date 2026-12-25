"""Extracts a source file's structure, imports, and docstring from its text.

The text comes from the analyzed repository, so every rule here runs in time
linear in it: no input may stall a scan, and none may abort one.
"""

import ast
import logging
import re
import warnings
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# Languages whose module docstring is a leading comment header. Ruby is listed
# for the branch it has always taken; it uses "#" comments, so it yields "".
_COMMENT_LANGUAGES = (
    "Java",
    "JavaScript",
    "TypeScript",
    "C++",
    "C#",
    "Ruby",
    "Go",
    "PHP",
)

# Modifiers that may precede a Java or C# member's return type.
_MEMBER_MODIFIER = (
    r"(?:public|protected|private|internal|static|final|abstract|sealed|override"
    r"|virtual|synchronized|native|async|unsafe|extern|partial|readonly|new)"
)

# "modifier ... name(", capturing everything between the first modifier and the
# parenthesis: further modifiers, a return type unless it is a constructor, and
# the name, which `_member_name()` takes off the end.
_MEMBER_HEAD = re.compile(rf"\s*+{_MEMBER_MODIFIER}\s++([\w.<>\[\],?\s]++)\(")

# Modifiers that may precede a class declaration in Java, C#, or ECMAScript.
_CLASS_MODIFIER = (
    r"(?:public|protected|private|internal|static|final|abstract|sealed|partial"
    r"|export|default|declare)"
)

# A Java/TypeScript annotation or a C# attribute placed on the declaration line.
_CLASS_ANNOTATION = r"(?:@\w+(?:\([^)]*\))?|\[[^\]]*\])\s*"

# "annotations modifiers class Name" anchored to the start of a line, so the
# word "class" in prose is not read as a declaration. The lookahead keeps an
# anonymous class from being named after its clause; generic parameters fall
# outside the captured name.
_CLASS_PATTERN = re.compile(
    rf"^\s*(?:{_CLASS_ANNOTATION})*(?:{_CLASS_MODIFIER}\s+)*"
    r"class\s+(?!extends\b|implements\b)(\w+)"
)

# "modifiers name<T>(", the start of a JavaScript or TypeScript method.
_JS_METHOD_HEAD = re.compile(
    r"\s*+(?:(?:public|private|protected|static|readonly|override|abstract|async"
    r"|get|set|\*)\s++)*([A-Za-z_$][\w$]*+)\s*+(?:<[^>]*+>\s*+)?\("
)

# What comes between a method's last ")" and its body brace: nothing, or a
# TypeScript return type.
_JS_SIGNATURE_END = re.compile(r"\)\s*+(?::.|\Z)", re.DOTALL)

# Keywords that open a braced block and would otherwise read as a method.
_JS_BLOCK_KEYWORDS = frozenset(
    {"catch", "do", "else", "for", "function", "if", "switch", "while", "with"}
)

_JS_FUNCTION_PATTERN = re.compile(r"function\s+(\w+)\s*\(")
_JS_CONSTANT_PATTERN = re.compile(r"const\s+(\w+)\s*=")

_JAVA_CONSTANT_PATTERN = re.compile(r"public\s+static\s+final\s+\w+\s+(\w+)\s*=")
_CSHARP_CONSTANT_PATTERN = re.compile(r"public\s+const\s+\w+\s+(\w+)\s*=")

# Module specifiers reach the quoted string directly on a side-effect import
# ("import './polyfills'") and through a "from" clause otherwise, including on
# an "export … from" re-export. A list of names wrapped over several lines
# leaves the clause on its last one ("} from './x'"), after any names that line
# holds. The trailing semicolon is optional.
_MODULE_SPECIFIER = re.compile(
    r"^\s*+(?:(?:import|export)\s(?:\s*+|[^'\"]*?\sfrom\s++)"
    r"|[\w$,\s]*+\}\s*+from\s*+)['\"]([^'\"]+)['\"]"
)

_IMPORT_PATTERNS = {
    "Java": re.compile(r"^\s*import\s+(?:static\s+)?([\w.]+\*?)\s*;?"),
    "JavaScript": _MODULE_SPECIFIER,
    "TypeScript": _MODULE_SPECIFIER,
    "Vue": _MODULE_SPECIFIER,
    "Svelte": _MODULE_SPECIFIER,
    "Astro": _MODULE_SPECIFIER,
    "C#": re.compile(r"using\s+([\w\.]+);"),
    "PHP": re.compile(r"use\s+([\w\\]+);"),
}

# The openings `_strip_noise()` acts on, and a complete string per quote.
_NOISE_START = re.compile(r"['\"`]|//|/\*")
_CLOSED_STRING = {
    quote: re.compile(rf"{quote}(?:\\.|[^{quote}\\])*+{quote}") for quote in "'\"`"
}

type _Structure = tuple[dict[str, list[str]], list[str], list[str]]


@dataclass(frozen=True, slots=True)
class SourceOutline:
    """What a file declares and imports; a part its language has no rule for is empty."""

    classes: dict[str, list[str]] = field(default_factory=dict)
    """Method names by class name."""
    functions: list[str] = field(default_factory=list)
    constants: list[str] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)
    docstring: str = ""


def outline_source(source: str, language: str, path: str) -> SourceOutline:
    """Extract what ``source`` declares and imports, by its language's rules.

    Never raises for the content: Python that does not parse yields an empty
    outline and one warning, which is all ``path`` is used for.
    """
    text = source.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    if language == "Python":
        return _outline_python(text, path)

    lines = text.split("\n")
    match language:
        case "Java":
            structure = _braced_structure(lines, _JAVA_CONSTANT_PATTERN)
        case "C#":
            structure = _braced_structure(lines, _CSHARP_CONSTANT_PATTERN)
        case "JavaScript" | "TypeScript":
            structure = _javascript_structure(lines)
        case _:
            structure = {}, [], []
    classes, functions, constants = structure

    imports: list[str] = []
    if pattern := _IMPORT_PATTERNS.get(language):
        imports = [match[1] for line in lines if (match := pattern.search(line))]
    docstring = _extract_header_comment(text) if language in _COMMENT_LANGUAGES else ""
    return SourceOutline(classes, functions, constants, imports, docstring)


def _outline_python(source: str, path: str) -> SourceOutline:
    """Outline a Python file from its syntax tree.

    Besides a syntax error, the parser raises `RecursionError` or `MemoryError`
    on expressions nested past its limits. Its own warnings, such as one per
    invalid escape sequence, concern the analyzed code and are dropped.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(source, filename=path)
    except (SyntaxError, RecursionError, MemoryError) as exc:
        logger.warning(
            "Cannot parse %s as Python (%s); its structure and imports are left out.",
            path,
            exc,
        )
        return SourceOutline()

    outline = SourceOutline(docstring=ast.get_docstring(tree) or "")
    for node in tree.body:
        match node:
            case ast.ClassDef():
                outline.classes[node.name] = [
                    member.name
                    for member in node.body
                    if isinstance(member, ast.FunctionDef | ast.AsyncFunctionDef)
                ]
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                outline.functions.append(node.name)
            case ast.Assign():
                outline.constants.extend(
                    target.id
                    for target in node.targets
                    if isinstance(target, ast.Name) and target.id.isupper()
                )
            case ast.AnnAssign(target=ast.Name(id=name), value=ast.expr()):
                if name.isupper():
                    outline.constants.append(name)

    # An import can sit in a function, or under `if TYPE_CHECKING:` or `try:`,
    # and repeat in several. Those at the top level come first.
    imports: dict[str, None] = {}
    for node in ast.walk(tree):
        match node:
            case ast.Import():
                imports.update((alias.name, None) for alias in node.names)
            case ast.ImportFrom():
                module = node.module or ""
                imports.update((f"{module}.{alias.name}", None) for alias in node.names)
    outline.imports.extend(imports)
    return outline


def _strip_noise(line: str, in_block_comment: bool) -> tuple[str, bool]:
    """Drop a line's strings and comments, carrying block-comment state.

    Whichever opens first wins, so a quote inside a comment and a comment
    marker inside a string are both inert. A quote with no partner on the line
    stays as code. Every later quote of that kind is then unpartnered too (it
    was escaped in the text already searched), so each kind is searched to the
    end of the line at most once.
    """
    position = 0
    if in_block_comment:
        end = line.find("*/")
        if end == -1:
            return "", True
        position = end + len("*/")

    code: list[str] = []
    unpartnered: set[str] = set()
    search_from = position
    while opening := _NOISE_START.search(line, search_from):
        token, start = opening[0], opening.start()
        if token == "//":
            code.append(line[position:start])
            return "".join(code), False
        if token == "/*":
            code.append(line[position:start])
            end = line.find("*/", opening.end())
            if end == -1:
                return "".join(code), True
            position = search_from = end + len("*/")
        elif token not in unpartnered and (
            string := _CLOSED_STRING[token].match(line, start)
        ):
            code.append(line[position:start])
            position = search_from = string.end()
        else:
            unpartnered.add(token)
            search_from = opening.end()
    code.append(line[position:])
    return "".join(code), False


def _iter_code_lines(lines: Iterable[str]) -> Iterator[str]:
    """Yield each line without its strings and comments."""
    in_block_comment = False
    for line in lines:
        code, in_block_comment = _strip_noise(line, in_block_comment)
        yield code


def _net_brace_change(code: str) -> int:
    """Count the brace depth change of a line already stripped of noise."""
    return code.count("{") - code.count("}")


def _member_name(code: str) -> str | None:
    """The Java or C# member a line declares: the last word before its parenthesis."""
    head = _MEMBER_HEAD.match(code)
    if head is None:
        return None
    name = head[1].split()[-1]
    return name if re.fullmatch(r"\w+", name) else None


def _js_method_name(code: str) -> str | None:
    """The method a JavaScript or TypeScript line declares.

    A body brace has to follow the parameters, with at most a return type
    between, which is what separates a declaration from a call. Each brace is
    checked against the text since the last brace or semicolon before it.
    """
    head = _JS_METHOD_HEAD.match(code)
    if head is None or head[1] in _JS_BLOCK_KEYWORDS:
        return None
    *before_braces, _ = code[head.end() :].split("{")
    if any(_JS_SIGNATURE_END.search(text.rpartition(";")[2]) for text in before_braces):
        return head[1]
    return None


def _braced_structure(
    lines: Iterable[str], constant_pattern: re.Pattern[str]
) -> _Structure:
    """Extract classes, methods, and constants from Java or C# lines.

    Class scope closes on the brace that ends the class body, so a member
    declared past it is reported as a top-level function.
    """
    classes: dict[str, list[str]] = {}
    functions: list[str] = []
    constants: list[str] = []

    current_class: str | None = None
    class_depth = 0
    class_body_opened = False
    depth = 0
    for code in _iter_code_lines(lines):
        if class_match := _CLASS_PATTERN.search(code):
            current_class = class_match[1]
            classes[class_match[1]] = []
            class_depth = depth
            depth += _net_brace_change(code)
            class_body_opened = depth > class_depth
            continue

        if name := _member_name(code):
            (classes[current_class] if current_class else functions).append(name)
        if constant_match := constant_pattern.search(code):
            constants.append(constant_match[1])

        depth += _net_brace_change(code)
        if current_class:
            if depth > class_depth:
                class_body_opened = True
            elif class_body_opened:
                current_class = None

    return classes, functions, constants


def _javascript_structure(lines: Iterable[str]) -> _Structure:
    """Extract classes, functions, and constants from JavaScript or TypeScript lines."""
    classes: dict[str, list[str]] = {}
    functions: list[str] = []
    constants: list[str] = []

    current_class: str | None = None
    class_depth = 0
    class_body_opened = False
    depth = 0
    for code in _iter_code_lines(lines):
        if class_match := _CLASS_PATTERN.search(code):
            current_class = class_match[1]
            classes[class_match[1]] = []
            class_depth = depth
            depth += _net_brace_change(code)
            class_body_opened = depth > class_depth
            continue

        if current_class and (name := _js_method_name(code)):
            classes[current_class].append(name)
        elif function_match := _JS_FUNCTION_PATTERN.search(code):
            functions.append(function_match[1])
        if constant_match := _JS_CONSTANT_PATTERN.search(code):
            constants.append(constant_match[1])

        depth += _net_brace_change(code)
        if current_class:
            if depth > class_depth:
                class_body_opened = True
            elif class_body_opened:
                current_class = None

    return classes, functions, constants


def _extract_block_comment(lines: list[str]) -> str:
    """Read a leading ``/** … */`` block, stripping its gutter characters."""
    body: list[str] = []
    for offset, line in enumerate(lines):
        text = line.strip()
        if offset == 0:
            text = text[len("/**") :]
        end = text.find("*/")
        if end != -1:
            text = text[:end]
        text = text.lstrip("*").strip()
        if text:
            body.append(text)
        if end != -1:
            break
    return " ".join(body)


def _extract_header_comment(content: str) -> str:
    """Extract a file's leading comment header, stopping where it ends."""
    lines = content.splitlines()
    start = 0
    while start < len(lines) and not lines[start].strip():
        start += 1
    if start >= len(lines):
        return ""

    header = lines[start].strip()
    if header.startswith("/**"):
        return _extract_block_comment(lines[start:])
    if not header.startswith("//"):
        return ""

    body: list[str] = []
    for line in lines[start:]:
        text = line.strip()
        if not text.startswith("//"):
            break
        text = text.removeprefix("//").strip()
        if text:
            body.append(text)
    return " ".join(body)
