"""The pages on the Lean proofs, built from the files in ``proofs/``.

``proofs/THEOREM_MAP.md`` holds the results in words. ``proofs/STATEMENTS.md``, which
Lean writes, holds the Lean statements and which results each proof uses. This Sphinx
extension reads both while the site is built. A name in the map that exists in neither
Lean nor Python stops the build. The directives:

``proof-explorer``
    Every result as a card, in the sections of ``THEOREM_MAP.md``.
``proof-map``
    Every result as a link in its section. ``proofs.js`` adds what rests on what.
``proof-statement``
    One Lean statement with an explanation of its parts.
``proof-limits``
    The list under "Not proved" in ``THEOREM_MAP.md``.

Every section and result has the label ``proof-<its address>``, so ``:ref:`` links to it
from any page. Nothing here imports Sphinx, so the tests need docutils alone.
"""

from __future__ import annotations

import ast
import functools
import json
import pathlib
import re
from dataclasses import dataclass, field

from docutils import nodes
from docutils.parsers.rst import Directive

ROOT = pathlib.Path(__file__).resolve().parents[2]
SOURCE = "https://github.com/JSiyangLi/jumufraktiv/blob/main/"
NAMESPACE = "Jumufraktiv."

REQUIRED = ("Holds when", "Used by", "Tested by", "Lean")
FIELDS = (*REQUIRED, "Limits")
NOT_PROVED = "Not proved"
# A field that starts with one of these names nothing on purpose.
NOTHING = re.compile(r"(none|no code)\b", re.IGNORECASE)
# A card folds a list of links that is longer than this.
LONGEST_LIST = 5


class ProofError(ValueError):
    """A file in ``proofs/`` that the pages cannot be built from."""


# -- Reading the two files ----------------------------------------------------


@dataclass(frozen=True)
class Statement:
    """A theorem or definition as ``STATEMENTS.md`` records it."""

    name: str  # without the namespace `Jumufraktiv`
    words: str
    lean: str
    rests_on: tuple[str, ...]  # the definitions in the statement
    proof_uses: tuple[str, ...]  # the recorded results that the proof cites

    @property
    def is_example(self) -> bool:
        """Whether it is in the namespace of the worked examples."""
        return self.name.startswith("Example.")


@dataclass(eq=False)
class Entry:
    """One result of ``THEOREM_MAP.md``, under a heading of level three."""

    title: str
    text: str  # the paragraphs and formulas above the fields
    fields: dict[str, str]

    @property
    def slug(self) -> str:
        """The address of the result on its page."""
        return slugify(self.title)

    @property
    def lean_names(self) -> list[str]:
        """The Lean theorems and definitions of the result."""
        return [without_namespace(name) for name in codes(self.fields.get("Lean", ""))]


@dataclass(eq=False)
class Section:
    """A heading of level two in ``THEOREM_MAP.md``, with its introduction."""

    title: str
    text: str
    entries: list[Entry] = field(default_factory=list)

    @property
    def slug(self) -> str:
        """The address of the section on the page of results."""
        return slugify(self.title)


def slugify(title: str) -> str:
    """Return the address for a title: lower-case letters and digits with hyphens."""
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def codes(text: str) -> list[str]:
    """Return what stands in backticks, in order."""
    return re.findall(r"`([^`]+)`", text)


def without_namespace(name: str) -> str:
    """Return a Lean name without the namespace that all of them share."""
    return name.removeprefix(NAMESPACE)


def parse_statements(text: str) -> dict[str, Statement]:
    """Read ``STATEMENTS.md`` and return its entries by name."""
    statements = {}
    for block in re.split(r"^### ", text, flags=re.M)[1:]:
        match = re.match(
            r"`(?P<name>[^`]+)`\n<!-- .*? -->\n\n(?P<words>.*?)\n\n"
            r"```lean\n(?P<lean>.*?)\n```\n(?P<lists>.*)",
            block,
            flags=re.S,
        )
        if match is None:
            raise ProofError(f"STATEMENTS.md: cannot read {block.splitlines()[0]}")
        lists = dict(re.findall(r"^(Rests on|Proof uses): (.*)$", match["lists"], re.M))
        rests_on, proof_uses = (
            tuple(without_namespace(name) for name in codes(lists.get(key, "")))
            for key in ("Rests on", "Proof uses")
        )
        name = without_namespace(match["name"])
        statements[name] = Statement(
            name, match["words"], match["lean"], rests_on, proof_uses
        )
    return statements


def parse_map(text: str) -> list[Section]:
    """Read ``THEOREM_MAP.md`` and return its sections in order."""
    sections = []
    for part in re.split(r"^## ", text, flags=re.M)[1:]:
        head, *results = re.split(r"^### ", part, flags=re.M)
        title, _, intro = head.partition("\n")
        section = Section(title.strip(), intro.strip())
        for result in results:
            title, _, body = result.partition("\n")
            above, *bullets = re.split(r"^- (?=\*\*)", body, flags=re.M)
            fields: dict[str, str] = {}
            for bullet in bullets:
                name, _, content = bullet.removeprefix("**").partition(":**")
                if name not in FIELDS or name in fields:
                    raise ProofError(
                        f"THEOREM_MAP.md, {title}: unknown or second field {name!r}"
                    )
                fields[name] = " ".join(content.split())
            section.entries.append(Entry(title.strip(), above.strip(), fields))
        sections.append(section)
    return sections


# -- Finding names in the sources ---------------------------------------------


class PythonSources:
    """The names in a folder of Python files, read without importing them.

    Attributes:
        places: The addresses on GitHub of files, folders, functions and classes.
        words: Every identifier and string, which covers parameters and settings.
    """

    def __init__(self, folder: pathlib.Path):
        self.places: dict[str, list[str]] = {}
        self.words: set[str] = set()
        for path in sorted(folder.rglob("*.py")):
            file = path.relative_to(folder.parent).as_posix()
            self.places.setdefault(path.name, []).append(SOURCE + file)
            self.places[f"{path.parent.name}/{path.name}"] = [SOURCE + file]
            self.places[f"{path.parent.name}/"] = [SOURCE + file.rpartition("/")[0]]
            tree = ast.parse(path.read_text(encoding="utf-8"))
            self._add(tree.body, "", f"{SOURCE}{file}#L")
            for node in ast.walk(tree):
                for key in ("arg", "attr", "id", "value"):
                    word = getattr(node, key, None)
                    if isinstance(word, str):
                        self.words.add(word)

    def _add(self, body: list[ast.stmt], prefix: str, url: str) -> None:
        for node in body:
            if isinstance(node, ast.FunctionDef | ast.ClassDef):
                name = prefix + node.name
                self.places.setdefault(name, []).append(f"{url}{node.lineno}")
                if isinstance(node, ast.ClassDef):
                    self._add(node.body, f"{name}.", url)

    def find(self, name: str, near: tuple[str, ...] = ()) -> str | None:
        """Return the address of a name on GitHub.

        Args:
            name: Such as ``MGFDerivative.evidence`` or ``like_stats/Poisson.py``.
            near: Other names in the same sentence. A file among them settles which
                function is meant when several files have one of this name.
        """
        found = self.places.get(name.removesuffix("()"), [])
        if len(found) > 1:
            files = [self.places.get(n, []) for n in near if n.endswith(".py")]
            starts = tuple(f"{url}#" for urls in files for url in urls)
            found = [url for url in found if url.startswith(starts)]
        return found[0] if len(found) == 1 else None

    def knows(self, name: str, near: tuple[str, ...]) -> bool:
        """Whether the name is in the sources, also as a parameter or a setting."""
        word = name.partition("=")[0].strip("\"'")
        return word in self.words or self.find(name, near) is not None


@functools.cache
def read_python(folder: pathlib.Path) -> PythonSources:
    """Return the names in a folder, which is read once in each run."""
    return PythonSources(folder)


def find_test(reference: str, tests: PythonSources) -> str | None:
    """Return the address of a test, given as ``file.py::[Class::]test_name``."""
    file, *names = reference.split("::")
    url = tests.find(".".join(names), (file,))
    return url if url and f"/{file}#" in url else None


DECLARATION = re.compile(
    r"(?:@\[[^\]]*\]\s*)?(?:(?:noncomputable|protected|scoped|nonrec|partial)\s+)*"
    r"(?:theorem|lemma|def|abbrev|structure|class|inductive|instance)\s+([^\s:({\[]+)"
)


def find_lean(folder: pathlib.Path) -> dict[str, str]:
    """Return the address on GitHub of every named declaration in the Lean files."""
    places = {}
    for path in sorted((folder / "Jumufraktiv").rglob("*.lean")):
        spaces: list[str] = []
        url = SOURCE + path.relative_to(folder.parent).as_posix()
        lines = path.read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(lines, start=1):
            if line.startswith("namespace "):
                spaces.append(line.split()[1])
            elif spaces and line.split() == ["end", spaces[-1]]:
                spaces.pop()
            elif match := DECLARATION.match(line):
                name = without_namespace(".".join([*spaces, match[1]]))
                places[name] = f"{url}#L{number}"
    return places


# -- What rests on what -------------------------------------------------------


class Proofs:
    """The results, their Lean statements and the links between them."""

    def __init__(self, root: pathlib.Path = ROOT, map_file: pathlib.Path | None = None):
        self.map_file = map_file or root / "proofs" / "THEOREM_MAP.md"
        self.statement_file = root / "proofs" / "STATEMENTS.md"
        sections = parse_map(self.map_file.read_text(encoding="utf-8"))
        self.sections = [s for s in sections if s.title != NOT_PROVED]
        self.limits = next((s.text for s in sections if s.title == NOT_PROVED), "")
        self.statements = parse_statements(
            self.statement_file.read_text(encoding="utf-8")
        )
        self.lean = find_lean(root / "proofs")
        self.package = read_python(root / "jumufraktiv")
        self.tests = read_python(root / "tests")
        self.entries = [entry for section in self.sections for entry in section.entries]
        self.owner = {
            name: entry for entry in self.entries for name in entry.lean_names
        }
        # A definition that no result names goes to the first result stated with it.
        self.added: dict[str, list[str]] = {entry.slug: [] for entry in self.entries}
        for entry in self.entries:
            for name in self.definitions(entry):
                if name in self.statements and name not in self.owner:
                    self.owner[name] = entry
                    self.added[entry.slug].append(name)

    def statement(self, name: str) -> Statement:
        """Return the record of a Lean name."""
        try:
            return self.statements[without_namespace(name)]
        except KeyError:
            raise ProofError(f"{name} is not in STATEMENTS.md") from None

    def definitions(self, entry: Entry) -> list[str]:
        """Return the definitions in the Lean statements of a result."""
        found = [self.statements[n] for n in entry.lean_names if n in self.statements]
        return sorted({name for s in found for name in s.rests_on})

    @functools.cached_property
    def rests_on(self) -> dict[str, list[Entry]]:
        """The results that the proof of each result uses, by address."""
        return {entry.slug: self._cited(entry) for entry in self.entries}

    def _cited(self, entry: Entry) -> list[Entry]:
        found = [self.statement(name) for name in entry.lean_names]
        # The proof of an example says nothing about what the result rests on.
        cited = {name for s in found if not s.is_example for name in s.proof_uses}
        owners = {self.owner.get(name) for name in cited} - {entry}
        return [other for other in self.entries if other in owners]

    def needed_for(self, entry: Entry) -> list[Entry]:
        """Return the results whose proofs use this one, in the order of the map."""
        return [other for other in self.entries if entry in self.rests_on[other.slug]]

    def problems(self) -> list[str]:
        """Return everything in the map that does not hold, in words."""
        slugs = [item.slug for item in [*self.sections, *self.entries]]
        found = [f"two headings with the address {s!r}" for s in repeated(slugs)]
        listed = [name for entry in self.entries for name in entry.lean_names]
        found += [
            f"{name} is in more than one result"
            for name in repeated(listed)
            if not name.startswith("Example.")
        ]
        found += [
            f"{name} has a docstring in Lean and is in no result"
            for name, statement in self.statements.items()
            if not statement.is_example and name not in self.owner
        ]
        if not self.limits:
            found.append(f"no list under {NOT_PROVED!r}")
        for entry in self.entries:
            found += [f"{entry.title}: {text}" for text in self._problems_of(entry)]
        return found

    def _problems_of(self, entry: Entry) -> list[str]:
        found = [
            f"no field {name!r}" for name in REQUIRED if not entry.fields.get(name)
        ]
        if "$$" not in entry.text:
            found.append("no formula")
        if not entry.lean_names:
            found.append("no name in the field 'Lean'")
        for name in entry.lean_names:
            if name not in self.statements:
                found.append(f"{name} is not in STATEMENTS.md")
            elif name not in self.lean:
                found.append(f"{name} is in no Lean file")
        used = tuple(codes(entry.fields.get("Used by", "")))
        found += [
            f"{name} is not in the package, or in several files"
            for name in used
            if not self.package.knows(name, used)
        ]
        found += [
            f"{name} is not a test"
            for name in codes(entry.fields.get("Tested by", ""))
            if not find_test(name, self.tests)
        ]
        for name in ("Used by", "Tested by"):
            text = entry.fields.get(name, "")
            if text and not codes(text) and not NOTHING.match(text):
                found.append(f"the field {name!r} names nothing")
        return found


def repeated(items: list[str]) -> list[str]:
    """Return the items that occur more than once."""
    return sorted({item for item in items if items.count(item) > 1})


@functools.cache
def load() -> Proofs:
    """Read the files once in each build, and refuse a map with a fault."""
    proofs = Proofs()
    if problems := proofs.problems():
        raise ProofError("proofs/THEOREM_MAP.md:\n" + "\n".join(problems))
    return proofs


# -- From Markdown to docutils ------------------------------------------------


def inline(text: str, code=None) -> list[nodes.Node]:
    """Return the docutils nodes of one paragraph.

    Args:
        text: Text with code in backticks and mathematics in single dollars.
        code: Called with what stands in backticks. It returns the node for it.
    """
    code = code or (lambda name: nodes.literal("", name))
    found = []
    for part in re.split(r"(`[^`]+`|\$[^$]+\$)", " ".join(text.split())):
        if part.startswith("`"):
            found.append(code(part[1:-1]))
        elif part.startswith("$"):
            found.append(nodes.math(part[1:-1], part[1:-1]))
        elif part:
            found.append(nodes.Text(part))
    return found


def display_math(tex: str) -> nodes.math_block:
    """Return a displayed formula with the attributes that Sphinx reads."""
    # Older versions of Sphinx read `nowrap`, and newer ones `no-wrap`.
    flags = {"nowrap": False, "no-wrap": False, "number": None}
    return nodes.math_block(tex.strip(), tex.strip(), **flags)


def blocks(text: str) -> list[nodes.Node]:
    """Return the paragraphs, formulas, lists and tables of a Markdown text."""
    found = []
    for part in filter(None, map(str.strip, re.split(r"\n\s*\n", text))):
        if part.startswith("$$"):
            found.append(display_math(part.strip("$")))
        elif part.startswith("- "):
            items = re.split(r"^- ", part, flags=re.M)[1:]
            found.append(bullets([inline(item) for item in items]))
        elif part.startswith("|"):
            found.append(table(part))
        else:
            found.append(nodes.paragraph("", "", *inline(part)))
    return found


def table(text: str) -> nodes.table:
    """Return a Markdown table, whose second line separates the head from the rows."""
    lines = [line.strip().strip("|").split("|") for line in text.splitlines()]
    rows = [
        nodes.row(
            "", *(nodes.entry("", nodes.paragraph("", "", *inline(c))) for c in cells)
        )
        for cells in (lines[0], *lines[2:])
    ]
    columns = [nodes.colspec(colwidth=1) for _ in lines[0]]
    head, body = nodes.thead("", rows[0]), nodes.tbody("", *rows[1:])
    group = nodes.tgroup("", *columns, head, body, cols=len(columns))
    return nodes.table("", group, classes=["colwidths-auto"])


def bullets(items: list[list[nodes.Node]], *classes: str) -> nodes.bullet_list:
    """Return a bullet list with one paragraph in each item."""
    made = [nodes.list_item("", nodes.paragraph("", "", *item)) for item in items]
    return nodes.bullet_list("", *made, classes=list(classes), bullet="-")


def facts(rows: list[tuple], kind: str) -> nodes.definition_list:
    """Return a definition list. A row has the node of its term and that of its text."""
    made = [
        nodes.definition_list_item(
            "", nodes.term("", "", term), nodes.definition("", text)
        )
        for term, text in rows
    ]
    return nodes.definition_list("", *made, classes=[kind, "simple"])


def html(text: str) -> nodes.raw:
    """Return HTML that docutils copies to the page."""
    return nodes.raw("", text, format="html")


def fold(summary: str, content: list[nodes.Node], label: str = "") -> list[nodes.Node]:
    """Return content that opens with a press on its summary.

    Args:
        summary: The text that is always shown.
        content: What the fold hides.
        label: What a screen reader says in place of the summary.
    """
    spoken = f' aria-label="{label}"' if label else ""
    start = html(f"<details><summary{spoken}>{summary}</summary>")
    return [start, *content, html("</details>")]


def code_link(name: str, url: str | None) -> nodes.Element:
    """Return a name as code, which links to its source if the address is known."""
    literal = nodes.literal("", name)
    if url is None:
        return literal
    return nodes.reference("", "", literal, refuri=url, internal=False)


# -- The directives -----------------------------------------------------------


class ProofDirective(Directive):
    """The files, and the parts that several directives use."""

    def run(self) -> list[nodes.Node]:
        """Build the nodes, and report a fault in the files as an error of the page."""
        for name in ("THEOREM_MAP.md", "STATEMENTS.md"):
            # A change in one of them makes Sphinx read the page again.
            path = ROOT / "proofs" / name
            self.state.document.settings.record_dependencies.add(str(path))
        try:
            self.proofs = load()
            return self.build()
        except ProofError as error:
            raise self.error(str(error)) from error

    def build(self) -> list[nodes.Node]:
        """Return the nodes of the directive."""
        raise NotImplementedError

    def label(self, node: nodes.Element, address: str) -> nodes.Element:
        """Give a node an address on its page and a label for ``:ref:``."""
        node["ids"] = [address]
        node["names"] = [f"proof-{address}"]
        self.state.document.note_explicit_target(node, node)
        return node

    def statement_nodes(self, name: str) -> list[nodes.Node]:
        """Return the name, which links to the source, the words and the Lean code."""
        statement = self.proofs.statement(name)
        link = code_link(statement.name, self.proofs.lean.get(statement.name))
        # Syntax colours would make the page 3 times larger. Emphasis on every line puts
        # each one in an element, and the style indents the rest of a line that wraps.
        every_line = list(range(1, statement.lean.count("\n") + 2))
        lean = nodes.literal_block(
            statement.lean,
            statement.lean,
            language="text",
            highlight_args={"hl_lines": every_line},
            classes=["proof-lean"],
        )
        return [
            nodes.paragraph("", "", link, classes=["proof-name"]),
            *blocks(statement.words),
            lean,
        ]


class ProofExplorer(ProofDirective):
    """All results as cards."""

    def build(self) -> list[nodes.Node]:
        """Return one section of the page for each section of the map."""
        sections = []
        for part in self.proofs.sections:
            title = nodes.title("", part.title)
            section = nodes.section("", title, classes=["proof-section"])
            section += blocks(part.text)
            section += [self.card(entry) for entry in part.entries]
            sections.append(self.label(section, part.slug))
        return sections

    def card(self, entry: Entry) -> nodes.Element:
        """Return the card of a result."""
        title = nodes.title("", entry.title)
        card = nodes.section("", title, classes=["proof-card"])
        card += blocks(entry.text)
        card += self.facts(entry)
        names = [*entry.lean_names, *self.proofs.added[entry.slug]]
        count = "statement" if len(names) == 1 else "statements"
        statements = [node for name in names for node in self.statement_nodes(name)]
        card += fold(f"{len(names)} {count} in Lean", statements)
        return self.label(card, entry.slug)

    def facts(self, entry: Entry) -> nodes.definition_list:
        """Return the fields of a result and its links to other results."""
        proofs, used = self.proofs, tuple(codes(entry.fields["Used by"]))
        links = {
            "Used by": lambda name: code_link(name, proofs.package.find(name, used)),
            # The name of the file is left to the link.
            "Tested by": lambda name: code_link(
                name.rpartition("::")[2], find_test(name, proofs.tests)
            ),
        }
        rows = []
        for name in ("Holds when", "Limits", "Used by", "Tested by"):
            if text := entry.fields.get(name):
                content = inline(text[0].upper() + text[1:], links.get(name))
                rows.append((name, nodes.paragraph("", "", *content)))
        related = {
            "Proof uses": [(o.title, o) for o in proofs.rests_on[entry.slug]],
            "Needed for": [(o.title, o) for o in proofs.needed_for(entry)],
            "Definitions": [
                (name, proofs.owner[name])
                for name in proofs.definitions(entry)
                if proofs.owner.get(name, entry) is not entry
            ],
        }
        for name, others in related.items():
            items = [
                [nodes.reference("", text, refuri=f"#{other.slug}", internal=True)]
                for text, other in others
            ]
            links = bullets(items, "proof-links")
            if len(items) > LONGEST_LIST:
                noun = "definitions" if name == "Definitions" else "results"
                summary = f"{len(items)} {noun}"
                folded = fold(summary, [links], f"{name}: {summary}")
                links = nodes.container("", *folded)
            if items:
                rows.append((name, links))
        on_map = nodes.reference(
            "", "Show on the map", refuri=f"map.html#map-{entry.slug}", internal=True
        )
        rows.append(("Map", nodes.paragraph("", "", on_map)))
        return facts([(nodes.Text(name), text) for name, text in rows], "proof-facts")


class ProofMap(ProofDirective):
    """All results by section, which ``proofs.js`` makes into a map."""

    def build(self) -> list[nodes.Node]:
        """Return the sections of the map, each with a list of links to the cards."""
        uses = {
            slug: [other.slug for other in others]
            for slug, others in self.proofs.rests_on.items()
        }
        data = f'<script type="application/json">{json.dumps(uses)}</script>'
        found = nodes.container("", html(data), classes=["proof-map"])
        for part in self.proofs.sections:
            links = [
                nodes.reference(
                    "", entry.title, refuri=f"results.html#{entry.slug}", internal=True
                )
                for entry in part.entries
            ]
            chips = bullets([[link] for link in links], "proof-chips")
            for item, entry in zip(chips, part.entries, strict=True):
                self.label(item, f"map-{entry.slug}")
            found += [nodes.paragraph("", "", nodes.strong("", part.title)), chips]
        return [found]


class ProofLimits(ProofDirective):
    """The list of what is not proved."""

    def build(self) -> list[nodes.Node]:
        """Return the text under the heading "Not proved"."""
        return blocks(self.proofs.limits)


class ProofStatement(ProofDirective):
    """A Lean statement and the meaning of its parts.

    The argument is the Lean name. Each line of the content has a part of the statement
    in backticks, a colon, and what it means. A part that the statement does not contain
    is an error, so the explanation stays with the theorem.
    """

    required_arguments = 1
    has_content = True

    def build(self) -> list[nodes.Node]:
        """Return the statement and the list of its parts."""
        statement = self.proofs.statement(self.arguments[0])
        name, *_, code = self.statement_nodes(statement.name)
        rows = []
        for item in re.split(r"\n(?=`)", "\n".join(self.content).strip()):
            part, _, meaning = item.removeprefix("`").partition("`: ")
            if "".join(part.split()) not in "".join(statement.lean.split()):
                raise ProofError(f"{statement.name} does not contain {part!r}")
            text = nodes.paragraph("", "", *inline(meaning))
            rows.append((nodes.literal("", part), text))
        return [name, code, facts(rows, "proof-parts")]


DIRECTIVES = {
    "proof-explorer": ProofExplorer,
    "proof-map": ProofMap,
    "proof-statement": ProofStatement,
    "proof-limits": ProofLimits,
}


def add_assets(app, pagename, templatename, context, doctree):
    """Load the style and the script on the pages on the proofs only."""
    del templatename, context, doctree
    if pagename.startswith("proofs/"):
        app.add_css_file("proofs.css")
        # A priority below 500 runs it before MathJax, whose work it puts off.
        app.add_js_file("proofs.js", priority=400, loading_method="defer")


def setup(app):
    """Register the directives with Sphinx."""
    for name, directive in DIRECTIVES.items():
        app.add_directive(name, directive)
    app.connect("html-page-context", add_assets)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
