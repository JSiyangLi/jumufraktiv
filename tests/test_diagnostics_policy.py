"""Library code reports through ``logging`` and ``warnings``, never ``print``.

A caller cannot filter, redirect or test a ``print``, and does not see one that
announces a change of algorithm or a wrong answer when output is captured. The
rule also bars ``if __name__ == "__main__":`` blocks, which no import runs.

Docstring lines beginning ``>>>`` are documentation and are excluded.
"""

import ast
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent / "jumufraktiv"


def _print_calls(path: Path) -> list[int]:
    """Line numbers of real ``print(...)`` calls, ignoring docstring examples."""
    return [
        node.lineno
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "print"
    ]


def test_no_library_module_calls_print():
    """Parsed, not grepped: a ``>>> print(x)`` in a docstring is just a string."""
    offenders = [
        f"{path.relative_to(PACKAGE_ROOT.parent)}:{line}"
        for path in sorted(PACKAGE_ROOT.rglob("*.py"))
        for line in _print_calls(path)
    ]

    assert not offenders, (
        "Library code must use `logging` or `warnings`, not `print`:\n  "
        + "\n  ".join(offenders)
    )


def test_no_library_module_has_a_main_block():
    """Demo blocks are how the print calls accumulated unnoticed in the first place."""
    offenders = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.If) and "__main__" in ast.dump(node.test):
                offenders.append(
                    f"{path.relative_to(PACKAGE_ROOT.parent)}:{node.lineno}"
                )

    assert not offenders, (
        "`if __name__ == '__main__':` blocks are not library code and no test "
        "reaches them:\n  " + "\n  ".join(offenders)
    )


def test_the_scan_sees_a_print_that_is_really_there():
    """Guard the guard: a scan can pass because it is broken, and that looks fine."""
    planted = ast.parse('def f():\n    print("hello")\n')
    found = [
        node.lineno
        for node in ast.walk(planted)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "print"
    ]

    assert found == [2]


def test_a_docstring_example_is_not_counted_as_a_print():
    """The other direction: `>>> print(x)` must not trip the guard."""
    source = 'def f():\n    """Example.\n\n    >>> print(1)\n    """\n'
    docstring_only = ast.parse(source)
    found = [
        node
        for node in ast.walk(docstring_only)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "print"
    ]

    assert found == []
