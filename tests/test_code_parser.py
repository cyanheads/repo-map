"""Tests for language-specific structural extraction."""

import json
import logging
import subprocess
import sys

import pytest

from repo_map.code_parser import outline_source

JAVA_MAIN_SOURCE = """import java.util.List;
import static java.util.Arrays.asList;

public class Main {
    public static void main(String[] args) { }
    public List<String> getNames() { return null; }
    public Main() {}
    private int count(int x) { return x; }
}
"""


def get_structure(
    source: str, language: str
) -> tuple[dict[str, list[str]], list[str], list[str]]:
    """The classes, functions, and constants of ``source``'s outline."""
    outline = outline_source(source, language, "sample")
    return outline.classes, outline.functions, outline.constants


def get_imports(source: str, language: str) -> list[str]:
    return outline_source(source, language, "sample").imports


def get_module_docstring(source: str, language: str) -> str:
    return outline_source(source, language, "sample").docstring


def test_python_extraction_reports_top_level_structure() -> None:
    source = '''"""Module summary."""

import os
from pathlib import Path

LIMIT = 3

class Runner:
    def run(self):
        return Path(os.getcwd())

def main():
    return Runner().run()
'''

    classes, functions, constants = get_structure(source, "Python")

    assert classes == {"Runner": ["run"]}
    assert functions == ["main"]
    assert constants == ["LIMIT"]
    assert get_imports(source, "Python") == ["os", "pathlib.Path"]
    assert get_module_docstring(source, "Python") == "Module summary."


def test_javascript_extraction_reports_simple_class_and_function() -> None:
    source = "class Runner {\n  run() {}\n}\nconst LIMIT = 3;\n"

    classes, functions, constants = get_structure(source, "JavaScript")

    assert classes == {"Runner": ["run"]}
    assert functions == []
    assert constants == ["LIMIT"]


def test_java_extraction_reports_class_method_and_constant() -> None:
    source = """import java.util.List;

public class Counter {
    public static final int LIMIT = 3;

    private int count(int x) { return x; }
}
"""

    classes, functions, constants = get_structure(source, "Java")

    assert classes == {"Counter": ["count"]}
    assert functions == []
    assert constants == ["LIMIT"]
    assert get_imports(source, "Java") == ["java.util.List"]


def test_csharp_extraction_reports_class_method_and_constant() -> None:
    source = """using System.Text;

public class Counter
{
    public const int LIMIT = 3;

    private int Count(int x) { return x; }
}
"""

    classes, functions, constants = get_structure(source, "C#")

    assert classes == {"Counter": ["Count"]}
    assert functions == []
    assert constants == ["LIMIT"]
    assert get_imports(source, "C#") == ["System.Text"]


def test_typescript_extraction_reports_class_and_relative_import() -> None:
    source = """import { Local } from "./local";

export class Service {
  fetch() {}
}

const LIMIT = 3;
"""

    classes, functions, constants = get_structure(source, "TypeScript")

    assert classes == {"Service": ["fetch"]}
    assert functions == []
    assert constants == ["LIMIT"]
    assert get_imports(source, "TypeScript") == ["./local"]


def test_ruby_module_docstring_is_empty() -> None:
    source = "# Runner for the batch job.\nclass Runner\nend\n"

    assert get_module_docstring(source, "Ruby") == ""


def test_python_extraction_reports_module_level_async_function() -> None:
    source = "async def run():\n    pass\n"

    classes, functions, constants = get_structure(source, "Python")

    assert classes == {}
    assert functions == ["run"]
    assert constants == []


def test_python_extraction_reports_async_method_in_class() -> None:
    source = "class Runner:\n    async def run(self):\n        pass\n"

    classes, _, _ = get_structure(source, "Python")

    assert classes == {"Runner": ["run"]}


def test_javascript_class_scope_closes_at_end_of_class_body() -> None:
    source = "class A {\n  method() {}\n}\nfunction outside() {}\n"

    classes, functions, _ = get_structure(source, "JavaScript")

    assert classes == {"A": ["method"]}
    assert functions == ["outside"]


def test_javascript_call_expression_is_not_reported_as_method() -> None:
    source = "class B {\n  init() {\n    helper();\n  }\n}\n"

    classes, functions, _ = get_structure(source, "JavaScript")

    assert classes == {"B": ["init"]}
    assert functions == []


def test_javascript_control_flow_is_not_reported_as_method() -> None:
    source = """class C {
  run(items) {
    for (const item of items) {
      if (item) {
        handle(item);
      }
    }
  }
}
"""

    classes, functions, _ = get_structure(source, "JavaScript")

    assert classes == {"C": ["run"]}
    assert functions == []


def test_typescript_annotated_methods_are_reported() -> None:
    source = """export class Queue {
  private readonly items: string[] = [];

  constructor(private ttl: number) {}

  private get size(): number {
    return this.items.length;
  }

  async enqueue(item: string): Promise<void> {
    this.items.push(item);
  }

  map<T>(fn: (value: string) => T): T[] {
    return this.items.map(fn);
  }
}
"""

    classes, functions, _ = get_structure(source, "TypeScript")

    assert classes == {"Queue": ["constructor", "size", "enqueue", "map"]}
    assert functions == []


def test_typescript_module_docstring_returns_only_jsdoc_header() -> None:
    source = """/**
 * Service for fetching users.
 */
import { Local } from "./local";

// helper for retries
export const retry = () => 1;
// another note
"""

    assert get_module_docstring(source, "TypeScript") == "Service for fetching users."


def test_typescript_module_docstring_returns_leading_line_comment_run() -> None:
    source = """
// Utility helpers.
// Shared across services.
import { Local } from "./local";
// unrelated trailing note
"""

    docstring = get_module_docstring(source, "TypeScript")

    assert docstring == "Utility helpers. Shared across services."


def test_typescript_module_docstring_excludes_comments_after_header() -> None:
    source = """import { Local } from "./local";

// helper for retries
export const retry = () => 1;
"""

    assert get_module_docstring(source, "TypeScript") == ""


def test_java_imports_include_static_targets() -> None:
    source = JAVA_MAIN_SOURCE

    assert get_imports(source, "Java") == [
        "java.util.List",
        "java.util.Arrays.asList",
    ]


def test_java_imports_keep_wildcard_specifier_intact() -> None:
    source = "import java.util.*;\n"

    assert get_imports(source, "Java") == ["java.util.*"]


def test_java_structure_reports_static_generic_and_constructor_methods() -> None:
    source = JAVA_MAIN_SOURCE

    assert get_structure(source, "Java") == (
        {"Main": ["main", "getNames", "Main", "count"]},
        [],
        [],
    )


def test_java_structure_ignores_field_initializers_and_calls() -> None:
    source = """public class Widget {
    public static final int LIMIT = compute(3);

    private void render() {
        helper();
    }
}
"""

    classes, functions, constants = get_structure(source, "Java")

    assert classes == {"Widget": ["render"]}
    assert functions == []
    assert constants == ["LIMIT"]


def test_csharp_structure_reports_static_generic_and_constructor_methods() -> None:
    source = """using System.Collections.Generic;

public class Main
{
    public static void Run(string[] args) { }
    public List<string> GetNames() { return null; }
    public Main() {}
    private int Count(int x) { return x; }
}
"""

    assert get_structure(source, "C#") == (
        {"Main": ["Run", "GetNames", "Main", "Count"]},
        [],
        [],
    )


def test_typescript_imports_accept_scoped_and_hyphenated_specifiers() -> None:
    source = """import { useQuery } from "@tanstack/react-query";
import { format } from "date-fns";
import { Local } from "./local";
"""

    assert get_imports(source, "TypeScript") == [
        "@tanstack/react-query",
        "date-fns",
        "./local",
    ]


def test_typescript_imports_accept_side_effect_and_reexport_forms() -> None:
    source = """import "./polyfills";
export { format } from "date-fns";
import Default from "lodash";
"""

    assert get_imports(source, "TypeScript") == [
        "./polyfills",
        "date-fns",
        "lodash",
    ]


def test_typescript_imports_accept_names_wrapped_over_lines() -> None:
    source = """import {
  first,
  second,
} from "./names";
import Default, {
  type Third,
} from './mixed'
export {
  fourth,
}from "./reexport";
import { fifth,
  type Sixth as $sixth } from "./tail";
const { from } = { from: "./not-an-import" };
"""

    assert get_imports(source, "TypeScript") == [
        "./names",
        "./mixed",
        "./reexport",
        "./tail",
    ]


@pytest.mark.parametrize("language", ["Vue", "Svelte", "Astro"])
def test_component_files_report_their_script_imports(language) -> None:
    source = """<script setup lang="ts">
import Child from './Child.vue'
</script>
<template><p>import nothing from 'here'</p></template>
"""

    assert get_imports(source, language) == ["./Child.vue"]


def test_python_imports_below_the_top_level_follow_those_at_it() -> None:
    source = """from typing import TYPE_CHECKING
try:
    import tomllib
except ImportError:
    import tomli
if TYPE_CHECKING:
    from pkg.models import Order

def main():
    from pkg.app import App

def other():
    from pkg.app import App

import os
"""

    assert get_imports(source, "Python") == [
        "typing.TYPE_CHECKING",
        "os",
        "tomllib",
        "pkg.models.Order",
        "pkg.app.App",
        "tomli",
    ]


def test_python_constants_include_annotated_assignments() -> None:
    source = "LIMIT: int = 3\nDECLARED: int\nname: str = 'x'\nBOX.LID: int = 1\n"

    assert get_structure(source, "Python") == ({}, [], ["LIMIT"])


def test_javascript_imports_accept_omitted_semicolons() -> None:
    source = """import { format } from 'date-fns'
import Default from "lodash"
export * from "./local"
"""

    assert get_imports(source, "JavaScript") == ["date-fns", "lodash", "./local"]


def test_typescript_imports_accept_type_only_imports_from_es_modules() -> None:
    source = """import type { T } from './t.mjs'
export type { U } from "./u.mts";
"""

    assert get_imports(source, "TypeScript") == ["./t.mjs", "./u.mts"]


def test_javascript_imports_skip_commonjs_require_calls() -> None:
    """A `.cjs` file contributes only its ES module syntax lines."""
    source = """const local = require('./local.cjs')
const { format } = require("date-fns");
import Default from './default.mjs'
"""

    assert get_imports(source, "JavaScript") == ["./default.mjs"]


def test_typescript_imports_ignore_non_import_statements() -> None:
    source = """const label = "import { a } from 'b';";
export const NAME = "date-fns";
export default class Service {}
"""

    assert get_imports(source, "TypeScript") == []


def test_java_structure_reports_sequential_classes_separately() -> None:
    source = """public class First {
    public void alpha() {}
}

public class Second {
    public void beta() {}
}
"""

    classes, functions, _ = get_structure(source, "Java")

    assert classes == {"First": ["alpha"], "Second": ["beta"]}
    assert functions == []


def test_csharp_structure_reports_sequential_classes_separately() -> None:
    source = """public class First
{
    public void Alpha() {}
}

public class Second
{
    public void Beta() {}
}
"""

    classes, functions, _ = get_structure(source, "C#")

    assert classes == {"First": ["Alpha"], "Second": ["Beta"]}
    assert functions == []


def test_structure_of_empty_file_is_empty() -> None:
    assert get_structure((""), "Java") == ({}, [], [])
    assert get_structure((""), "C#") == ({}, [], [])
    assert get_structure((""), "JavaScript") == ({}, [], [])


def test_javascript_prose_in_line_comment_is_not_reported_as_class() -> None:
    source = "// This helper is the class of thing we need.\nconst x = 1;\n"

    classes, functions, constants = get_structure(source, "JavaScript")

    assert classes == {}
    assert functions == []
    assert constants == ["x"]


def test_javascript_commented_out_class_is_not_reported() -> None:
    source = """/*
class Legacy {
  gone() {}
}
*/
function live() {}
"""

    classes, functions, _ = get_structure(source, "JavaScript")

    assert classes == {}
    assert functions == ["live"]


def test_javascript_class_in_string_literal_is_not_reported() -> None:
    source = 'const label = "class Ghost {";\nfunction live() {}\n'

    classes, functions, constants = get_structure(source, "JavaScript")

    assert classes == {}
    assert functions == ["live"]
    assert constants == ["label"]


def test_java_prose_in_comments_is_not_reported_as_class() -> None:
    source = """// This helper is the class of thing we need.
/*
public class Legacy {
    public void gone() {}
}
*/
public class Real {
    public void alpha() {}
}
"""

    classes, functions, _ = get_structure(source, "Java")

    assert classes == {"Real": ["alpha"]}
    assert functions == []


def test_java_class_in_string_literal_is_not_reported() -> None:
    source = """public class Holder {
    public static final String LABEL = "class Ghost";

    public void alpha() {}
}
"""

    classes, functions, constants = get_structure(source, "Java")

    assert classes == {"Holder": ["alpha"]}
    assert functions == []
    assert constants == ["LABEL"]


def test_csharp_prose_in_comments_is_not_reported_as_class() -> None:
    source = """// This helper is the class of thing we need.
/*
public class Legacy
{
    public void Gone() {}
}
*/
public class Real
{
    public void Alpha() {}
}
"""

    classes, functions, _ = get_structure(source, "C#")

    assert classes == {"Real": ["Alpha"]}
    assert functions == []


def test_csharp_class_in_string_literal_is_not_reported() -> None:
    source = """public class Holder
{
    public const string LABEL = "class Ghost";

    public void Alpha() {}
}
"""

    classes, functions, constants = get_structure(source, "C#")

    assert classes == {"Holder": ["Alpha"]}
    assert functions == []
    assert constants == ["LABEL"]


def test_java_class_declaration_modifiers_and_generics_are_recognized() -> None:
    source = """public abstract class Shape<T extends Number> {
    public abstract double area();
}

final class Circle extends Shape<Double> {
    public double area() { return 0; }
}
"""

    classes, functions, _ = get_structure(source, "Java")

    assert classes == {"Shape": ["area"], "Circle": ["area"]}
    assert functions == []


def test_csharp_class_declaration_modifiers_and_generics_are_recognized() -> None:
    source = """namespace N
{
    internal sealed partial class Box<T>
    {
        public void Put(T item) {}
    }

    public static class Helpers
    {
        public static int Count() { return 0; }
    }
}
"""

    classes, functions, _ = get_structure(source, "C#")

    assert classes == {"Box": ["Put"], "Helpers": ["Count"]}
    assert functions == []


def test_java_annotated_class_declaration_is_recognized() -> None:
    source = """@Deprecated public class Old {
    public void gone() {}
}
"""

    classes, functions, _ = get_structure(source, "Java")

    assert classes == {"Old": ["gone"]}
    assert functions == []


def test_csharp_attributed_class_declaration_is_recognized() -> None:
    source = """[Obsolete("retired")] public class Old
{
    public void Gone() {}
}
"""

    classes, functions, _ = get_structure(source, "C#")

    assert classes == {"Old": ["Gone"]}
    assert functions == []


def test_javascript_anonymous_class_is_not_named_after_its_clause() -> None:
    source = "export default class extends Base {\n  method() {}\n}\n"

    classes, functions, _ = get_structure(source, "JavaScript")

    assert classes == {}
    assert functions == []


def test_typescript_exported_default_class_is_recognized() -> None:
    source = """export default abstract class Widget<T> {
  render(value: T): void {}
}

function helper() {}
"""

    classes, functions, _ = get_structure(source, "TypeScript")

    assert classes == {"Widget": ["render"]}
    assert functions == ["helper"]


def test_java_member_after_class_body_is_a_top_level_function() -> None:
    source = """public class First {
  public void alpha() {}
}

public void orphan() {}
"""

    classes, functions, _ = get_structure(source, "Java")

    assert classes == {"First": ["alpha"]}
    assert functions == ["orphan"]


def test_csharp_member_after_class_body_is_a_top_level_function() -> None:
    source = """namespace N {
  public class C {
    public void alpha() {}
  }
}
public static void Helper() {}
"""

    classes, functions, _ = get_structure(source, "C#")

    assert classes == {"C": ["alpha"]}
    assert functions == ["Helper"]


def test_java_nested_blocks_do_not_close_class_scope_early() -> None:
    source = """public class Widget {
    private void render(boolean ready) {
        if (ready) {
            draw();
        }
    }

    private void reset() {}
}

public static void main(String[] args) {}
"""

    classes, functions, _ = get_structure(source, "Java")

    assert classes == {"Widget": ["render", "reset"]}
    assert functions == ["main"]


def test_csharp_nested_blocks_do_not_close_class_scope_early() -> None:
    source = """public class Widget
{
    private void Render(bool ready)
    {
        if (ready)
        {
            Draw();
        }
    }

    private void Reset() {}
}

public static void Main() {}
"""

    classes, functions, _ = get_structure(source, "C#")

    assert classes == {"Widget": ["Render", "Reset"]}
    assert functions == ["Main"]


def test_java_braces_in_strings_and_comments_do_not_shift_class_scope() -> None:
    source = """public class Braces {
    public String template() {
        return "{ not a block";  // a trailing } in a comment
    }
}

public void orphan() {}
"""

    classes, functions, _ = get_structure(source, "Java")

    assert classes == {"Braces": ["template"]}
    assert functions == ["orphan"]


def test_javascript_braces_in_block_comment_do_not_close_class_scope() -> None:
    source = """class A {
  /* closes with } here
     and opens with { there */
  method() {}
}
function outside() {}
"""

    classes, functions, _ = get_structure(source, "JavaScript")

    assert classes == {"A": ["method"]}
    assert functions == ["outside"]


#: Long enough that a pattern which backtracks needs minutes for one line, while
#: a linear one takes about a second.
LONG = 1_000_000

OUTLINE_STDIN = """
import json, sys
from repo_map.code_parser import outline_source
outline = outline_source(sys.stdin.read(), sys.argv[1], "sample")
print(json.dumps([outline.classes, outline.functions, outline.imports]))
"""


@pytest.mark.parametrize(
    ("language", "line"),
    [
        ("Java", "public" + " " * LONG),
        ("Java", "public " + "a " * (LONG // 2)),
        ("C#", "public " * (LONG // 7) + "!"),
        ("JavaScript", "class A {\na" + " " * LONG),
        ("JavaScript", "class A {\nstatic" + " " * LONG),
        ("JavaScript", "class A {\na(" + "):" * (LONG // 2)),
        ("JavaScript", "import" + " " * LONG),
        ("TypeScript", "export " + " from" * (LONG // 5)),
        ("JavaScript", "'\\" * (LONG // 2)),
        ("JavaScript", "/*" * (LONG // 2)),
    ],
)
def test_a_hostile_line_cannot_stall_the_parser(language: str, line: str) -> None:
    """The child process is what bounds a regression, which would never return."""
    result = subprocess.run(
        [sys.executable, "-c", OUTLINE_STDIN, language],
        input=line,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    classes, functions, imports = json.loads(result.stdout)
    assert (functions, imports) == ([], [])
    assert classes in ({}, {"A": []})


@pytest.mark.parametrize(
    "source",
    [
        pytest.param("x = " + "-" * 60_000 + "1\n", id="parser-stack"),
        pytest.param('print "python 2"\n', id="syntax-error"),
    ],
)
def test_python_that_cannot_be_parsed_is_one_warning_and_an_empty_outline(
    caplog, source: str
) -> None:
    with caplog.at_level(logging.WARNING, logger="repo_map.code_parser"):
        outline = outline_source(source, "Python", "src/odd.py")

    assert (outline.classes, outline.functions, outline.constants) == ({}, [], [])
    assert (outline.imports, outline.docstring) == ([], "")
    assert [record.levelname for record in caplog.records] == ["WARNING"]
    assert "src/odd.py" in caplog.text


def test_python_nested_past_the_recursion_limit_is_outlined_without_raising() -> None:
    """Python 3.15 parses this chain; earlier versions raise `RecursionError`."""
    outline = outline_source("x = a" + ".a" * 30_000 + "\n", "Python", "odd.py")

    assert (outline.functions, outline.constants, outline.imports) == ([], [], [])


def test_warnings_about_the_analyzed_code_are_not_repeated(recwarn) -> None:
    """An invalid escape sequence is the analyzed file's business, not the run's."""
    outline = outline_source('PATTERN = "\\d+"\n', "Python", "sample.py")

    assert outline.constants == ["PATTERN"]
    assert list(recwarn) == []


@pytest.mark.parametrize(
    ("language", "source", "imports", "docstring"),
    [
        ("Python", '"""Doc."""\r\nimport os\r\n', ["os"], "Doc."),
        ("Java", "import java.util.List;\r\n", ["java.util.List"], ""),
        ("TypeScript", "// Doc.\r\nimport './a'\r\n", ["./a"], "Doc."),
    ],
)
def test_a_byte_order_mark_and_crlf_line_ends_change_nothing(
    language: str, source: str, imports: list[str], docstring: str
) -> None:
    outline = outline_source(f"\ufeff{source}", language, "sample")

    assert outline.imports == imports
    assert outline.docstring == docstring


def test_a_lone_carriage_return_ends_a_line() -> None:
    outline = outline_source("import './a'\rimport './b'\r", "JavaScript", "sample")

    assert outline.imports == ["./a", "./b"]


def test_a_call_before_a_block_on_one_line_is_not_a_method() -> None:
    """The brace opens a statement after the semicolon, not the call's body."""
    source = "class A {\n  run() { }\n  pick(a ? f(b) : c); { }\n}\n"

    assert get_structure(source, "JavaScript")[0] == {"A": ["run"]}


def test_a_java_line_whose_last_word_is_not_a_name_declares_no_member() -> None:
    source = "class A {\n  private Map<K, V> (x);\n  public int size() { }\n}\n"

    assert get_structure(source, "Java")[0] == {"A": ["size"]}
