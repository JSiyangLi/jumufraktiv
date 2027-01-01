"""The pages on the Lean proofs: what they name exists, and they can be built.

``docs/_ext/proofs.py`` builds the pages from ``proofs/THEOREM_MAP.md`` and
``proofs/STATEMENTS.md``. These tests read the same files. They need neither Lean nor
Sphinx. Lean checks in its own CI job that ``STATEMENTS.md`` is up to date.
"""

import ast
import importlib.util
import json
import math
import pathlib
import re
import sys
import textwrap

import pytest
from docutils import core, nodes
from docutils.parsers.rst import directives

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGES = ROOT / "docs" / "proofs"


def load_extension():
    """Import docs/_ext/proofs.py, whose folder is not on the path of the tests."""
    path = ROOT / "docs" / "_ext" / "proofs.py"
    spec = importlib.util.spec_from_file_location("proofs_extension", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


extension = load_extension()
MAP = ROOT / "proofs" / "THEOREM_MAP.md"


def test_the_map_agrees_with_lean_python_and_the_tests():
    """Every theorem is in the map, and every name in the map exists.

    Each theorem with a docstring, outside the worked examples, is in one result. Every
    result has a formula and all fields, and its Lean names, functions and tests exist.
    """
    assert extension.Proofs().problems() == []


def edit(pattern, new):
    """Return an edit that replaces the first match of a pattern in the map."""
    flags = re.MULTILINE | re.DOTALL
    return lambda text: re.sub(pattern, new, text, count=1, flags=flags)


def without_field(name):
    """Return an edit that removes one field from the first result that has it."""
    return edit(rf"^- \*\*{name}:.*?(?=^- |^#)", "")


def in_field(name, new):
    """Return an edit that replaces the text of one field of the first result."""
    return edit(rf"(^- \*\*{name}:\*\* ).*?(?=^- |^#)", rf"\g<1>{new}\n")


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (without_field("Holds when"), "no field 'Holds when'"),
        (without_field("Used by"), "no field 'Used by'"),
        (without_field("Tested by"), "no field 'Tested by'"),
        (without_field("Lean"), "has a docstring in Lean and is in no result"),
        (in_field("Lean", "`no_such_theorem`"), "no_such_theorem is not in STATEMENTS"),
        (
            in_field("Used by", "`no_such_function`"),
            "no_such_function is not in the pack",
        ),
        (
            in_field("Used by", "`MGFDerivative.no_method`"),
            "no_method is not in the pack",
        ),
        (
            in_field("Used by", "`no_such_file.py`"),
            "no_such_file.py is not in the pack",
        ),
        (in_field("Used by", "a function"), "'Used by' names nothing"),
        (
            in_field("Tested by", "`test_linear_model.py::test_no`"),
            "test_no is not a test",
        ),
        (in_field("Tested by", "`test_linear_model.py`"), "model.py is not a test"),
        (in_field("Tested by", "a test"), "'Tested by' names nothing"),
        (edit(r"\$\$.*?\$\$", ""), "no formula"),
        (edit("^## Not proved", "## Other"), "no list under"),
        (edit(r"^(### [^\n]*)\n", r"\1\n\n\1\n"), "two headings with the address"),
        # The first result a second time, under another title.
        (edit("^### (.*?)(?=^### )", r"### \1### Again \1"), "in more than one result"),
    ],
)
def test_a_fault_in_the_map_is_found(tmp_path, change, problem):
    """The test above can fail: each edit of the map leads to its message."""
    original = MAP.read_text(encoding="utf-8")
    changed = tmp_path / "THEOREM_MAP.md"
    changed.write_text(change(original), encoding="utf-8")
    found = extension.Proofs(map_file=changed).problems()
    assert any(problem in line for line in found), found


def test_an_unknown_field_is_refused(tmp_path):
    """A misspelt field name stops the build and is not left out without a word."""
    changed = tmp_path / "THEOREM_MAP.md"
    text = MAP.read_text(encoding="utf-8").replace(
        "**Holds when:**", "**Hold when:**", 1
    )
    changed.write_text(text, encoding="utf-8")
    with pytest.raises(extension.ProofError, match="unknown or second field"):
        extension.Proofs(map_file=changed)


def test_every_statement_is_read():
    """No entry of STATEMENTS.md is lost, and the proofs cite recorded results only."""
    proofs = extension.Proofs()
    text = proofs.statement_file.read_text(encoding="utf-8")
    assert len(proofs.statements) == len(re.findall("^### ", text, flags=re.M))
    assert sum(len(s.proof_uses) for s in proofs.statements.values()) == sum(
        line.count("`") // 2
        for line in text.splitlines()
        if line.startswith("Proof uses")
    )
    cited = {name for s in proofs.statements.values() for name in s.proof_uses}
    assert cited
    assert cited <= set(proofs.statements)


def directive_blocks(page):
    """Return the text of each directive of the extension on a page."""
    text = (PAGES / f"{page}.rst").read_text(encoding="utf-8")
    return re.findall(r"^\.\. proof-.*(?:\n(?:   .*)?(?=\n|$))*", text, flags=re.M)


def build(text):
    """Return the document that docutils makes of a directive. A warning is an error."""
    for name, directive in extension.DIRECTIVES.items():
        directives.register_directive(name, directive)
    settings = {"report_level": 2, "halt_level": 2, "raw_enabled": True}
    return core.publish_doctree(text, settings_overrides=settings)


def test_every_directive_is_on_a_page_and_builds():
    """The pages use each directive, and docutils accepts what it returns."""
    used = set()
    for page in ("index", "results", "map"):
        for block in directive_blocks(page):
            used.add(re.match(r"\.\. ([\w-]+)::", block)[1])
            document = build(block)
            assert not list(document.findall(nodes.system_message))
            for formula in document.findall(nodes.math_block):
                # Sphinx reads these, and a formula without them stops its build.
                assert {"nowrap", "no-wrap", "number"} <= set(formula.attributes)
    assert used == set(extension.DIRECTIVES)


def test_every_result_has_a_card_and_a_place_on_the_map():
    """A card has its address and its Lean statements, and every link ends at a card."""
    proofs = extension.Proofs()
    slugs = {entry.slug for entry in proofs.entries}
    results = build(".. proof-explorer::")
    cards = {
        node["ids"][0]: node
        for node in results.findall(nodes.section)
        if "proof-card" in node["classes"]
    }
    assert set(cards) == slugs
    for entry in proofs.entries:
        text = cards[entry.slug].astext()
        assert all(proofs.statement(name).lean in text for name in entry.lean_names)

    places = build(".. proof-map::")
    chips = {i for node in places.findall(nodes.list_item) for i in node["ids"]}
    assert chips == {f"map-{slug}" for slug in slugs}
    data = re.search(r"<script[^>]*>(.*)</script>", places.astext())[1]
    uses = json.loads(data)
    assert set(uses) == slugs
    assert any(uses.values())

    links = {
        node["refuri"]
        for page in (results, places)
        for node in page.findall(nodes.reference)
        if node["internal"]
    }
    assert {link.partition("#")[2].removeprefix("map-") for link in links} <= slugs


def test_a_long_list_of_links_is_folded():
    """A card shows up to five links, and a longer list opens with a press."""
    lists = [
        node
        for node in build(".. proof-explorer::").findall(nodes.bullet_list)
        if "proof-links" in node["classes"]
    ]
    folded = [node for node in lists if isinstance(node.parent, nodes.container)]
    assert folded
    for node in lists:
        assert (node in folded) == (len(node) > extension.LONGEST_LIST)
    for node in folded:
        start, _, end = node.parent
        assert f">{len(node)} " in start.astext()
        assert end.astext() == "</details>"


def test_every_line_of_lean_can_be_indented():
    """The style needs an element for each line, which Sphinx makes of these numbers."""
    for page in ("index", "results"):
        (block,) = (b for b in directive_blocks(page) if "limits" not in b)
        for code in build(block).findall(nodes.literal_block):
            lines = code.astext().splitlines()
            assert code["highlight_args"]["hl_lines"] == [*range(1, len(lines) + 1)]


def test_what_is_not_proved_is_a_list():
    """Each part without a proof is an item, and the list keeps its bullets."""
    (found,) = build(".. proof-limits::").children
    assert isinstance(found, nodes.bullet_list)
    assert len(found) == len(re.findall("^- ", extension.Proofs().limits, re.M))
    assert "proof-links" not in found["classes"]


def test_the_explained_theorem_must_contain_the_explained_parts():
    """The reading on the first page cannot describe a condition that Lean lacks."""
    (block,) = (b for b in directive_blocks("index") if "proof-statement" in b)
    part = re.search(r"^   `(.+?)`: ", block, flags=re.M)[1]
    with pytest.raises(Exception, match="does not contain"):
        build(block.replace(part, "(hfalse : False)"))


def test_the_overview_links_to_headings_that_exist():
    """A box on the first page names a section or a result by its label."""
    page = (PAGES / "index.rst").read_text(encoding="utf-8")
    labels = re.findall(r":link: (proof-\S+)", page)
    assert labels
    assert set(labels) <= set(build(".. proof-explorer::").nameids)


def test_sphinx_does_not_take_the_extension_for_a_tutorial():
    """MyST-NB makes a page of every Python file that is not in `exclude_patterns`."""
    config = (ROOT / "docs" / "conf.py").read_text(encoding="utf-8")
    excluded = ast.literal_eval(
        re.search(r"^exclude_patterns = (\[.*?\])$", config, flags=re.M | re.S)[1]
    )
    files = {path.relative_to(ROOT / "docs") for path in ROOT.glob("docs/**/*.py")}
    pages = {path for path in files if path.parts[0] not in {*excluded, "tutorials"}}
    assert pages == set()


def test_the_python_example_agrees_with_its_comments():
    """Both sides of the formula on the first page have the printed value 5/324."""
    page = (PAGES / "index.rst").read_text(encoding="utf-8")
    block = re.search(r"\.\. code-block:: python\n\n((?:   .*\n|\n)+)", page)[1]
    lines = textwrap.dedent(block).strip().splitlines()
    setup = "\n".join(line for line in lines if "side:" not in line)
    variables = {}
    exec(setup, variables)
    sides = [line.split("#") for line in lines if "side:" in line]
    assert len(sides) == 2
    for code, comment in sides:
        value = eval(code, variables)
        # c D^5 M(-3) with c = 2/3 and the gamma prior of shape 2 and rate 3.
        assert value == pytest.approx(2 / 3 * math.factorial(6) * 3**2 / 6**7, rel=1e-9)
        assert float(comment.split(":")[1]) == pytest.approx(value, rel=1e-5)
