"""The pages on the Lean proofs, built from the files in ``proofs/``.

``proofs/THEOREM_MAP.md`` holds the results in words. ``proofs/STATEMENTS.md``, which
Lean writes, holds the Lean statements and which results each proof uses. This Sphinx
extension reads both while the site is built, so the pages say what the files say. A
name in the map that exists in neither Lean nor Python stops the build.

The directives:

``proof-explorer``
    Every result as a card, in the sections of ``THEOREM_MAP.md``.
``proof-map``
    Every result as a link in its section, which ``proofs.js`` makes into a map of what
    rests on what.
``proof-chain``
    A diagram of boxes in rows. See :class:`ProofChain` for its content.
``proof-statement``
    One Lean statement with an explanation of its parts.
``proof-limits``
    The list under "Not proved" in ``THEOREM_MAP.md``.

Every result has the label ``proof-<its address>``, so ``:ref:`` links to it from any
page. Only :func:`setup` and the links between pages need Sphinx. The tests use the rest
with docutils alone.
"""

from __future__ import annotations

import ast
import functools
import json
import pathlib
import re
import unicodedata
from dataclasses import dataclass, field

from docutils import nodes
from docutils.parsers.rst import Directive

ROOT = pathlib.Path(__file__).resolve().parents[2]
SOURCE = "https://github.com/JSiyangLi/jumufraktiv/blob/main/"
NAMESPACE = "Jumufraktiv."
EXPLORER = "proofs/results"  # the page with the directive `proof-explorer`
MAP = "proofs/map"  # the page with the directive `proof-map`

REQUIRED = ("Holds when", "Used by", "Tested by", "Lean")
FIELDS = (*REQUIRED, "Limits")
NOT_PROVED = "Not proved"
# A field that starts with one of these names nothing on purpose.
NOTHING = re.compile(r"(none|nothing|no code)\b", re.IGNORECASE)

LONG = 8  # a longer list of links on a card is folded

KINDS = {
    "used": "Used in the code",
    "background": "Background",
    "definition": "Definition",
    "example": "Worked example",
}


class ProofError(ValueError):
    """A file in ``proofs/`` that the pages cannot be built from."""


# What the page of results can be filtered by, besides the sections.
FILTERS = {
    **KINDS,
    "numbers": "With an example in numbers",
    "limits": "With a stated limit",
}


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

    @property
    def is_definition(self) -> bool:
        """Whether Lean shows a body, which it does for definitions only."""
        return " :=\n" in self.lean


@dataclass(eq=False)
class Entry:
    """One result of ``THEOREM_MAP.md``, under a heading of level three."""

    title: str
    section: str
    text: str = ""  # the paragraphs and formulas above the fields
    fields: dict[str, str] = field(default_factory=dict)

    @property
    def slug(self) -> str:
        """The address of the result on its page."""
        return slugify(self.title)

    @property
    def lean_names(self) -> list[str]:
        """The Lean theorems and definitions of the result."""
        return [without_namespace(name) for name in codes(self.fields.get("Lean", ""))]

    @property
    def is_used(self) -> bool:
        """Whether the package uses the result."""
        return NOTHING.match(self.fields.get("Used by", "")) is None


@dataclass(eq=False)
class Section:
    """A heading of level two in ``THEOREM_MAP.md``, with its introduction."""

    title: str
    text: str = ""
    entries: list[Entry] = field(default_factory=list)

    @property
    def slug(self) -> str:
        """The address of the section on the page of results."""
        return slugify(self.title)


def slugify(title: str) -> str:
    """Return the address for a title: lower-case letters and digits with hyphens."""
    plain = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-")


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
        block = re.split(r"^## ", block, flags=re.M)[0]
        match = re.match(
            r"`(?P<name>[^`]+)`\n<!-- .*? -->\n\n(?P<words>.*?)\n\n"
            r"```lean\n(?P<lean>.*?)\n```\n(?P<lists>.*)",
            block,
            flags=re.S,
        )
        if match is None:
            raise ProofError(f"STATEMENTS.md: cannot read {block.splitlines()[0]}")
        lists = {"Rests on": (), "Proof uses": ()}
        for key, names in re.findall(r"^([A-Z][a-z ]+): (.*)$", match["lists"], re.M):
            lists[key] = tuple(without_namespace(name) for name in codes(names))
        name = without_namespace(match["name"])
        statements[name] = Statement(
            name, match["words"], match["lean"], lists["Rests on"], lists["Proof uses"]
        )
    return statements


def parse_map(text: str) -> list[Section]:
    """Read ``THEOREM_MAP.md`` and return its sections in order."""
    sections = []
    for part in re.split(r"^## ", text, flags=re.M)[1:]:
        heads = re.split(r"^### ", part, flags=re.M)
        title, _, intro = heads[0].partition("\n")
        section = Section(title.strip(), intro.strip())
        for head in heads[1:]:
            name, _, body = head.partition("\n")
            above, *bullets = re.split(r"^- (?=\*\*)", body, flags=re.M)
            entry = Entry(name.strip(), section.title, above.strip())
            for bullet in bullets:
                match = re.match(r"\*\*([^*:]+):?\*\*:?\s*(.*)", bullet, flags=re.S)
                if match is None or match[1] not in FIELDS:
                    raise ProofError(
                        f"THEOREM_MAP.md, {name}: unknown field {bullet[:40]!r}"
                    )
                if match[1] in entry.fields:
                    raise ProofError(f"THEOREM_MAP.md, {name}: two fields {match[1]!r}")
                entry.fields[match[1]] = " ".join(match[2].split())
            section.entries.append(entry)
        sections.append(section)
    return sections


# -- Finding names in the sources ---------------------------------------------


@dataclass(frozen=True)
class Place:
    """Where a name is in the repository."""

    path: str
    line: int | None = None
    python: str = ""  # the full name of a Python object

    @property
    def url(self) -> str:
        """The address on GitHub."""
        return f"{SOURCE}{self.path}" + (f"#L{self.line}" if self.line else "")


class PythonSources:
    """The names in a folder of Python files, read without importing them."""

    def __init__(self, folder: pathlib.Path):
        self.folder = folder
        self.files: dict[str, Place] = {}
        self.objects: dict[str, list[Place]] = {}
        # Parameters, attributes, constants and quoted options, which get no link.
        self.other: set[str] = set()
        for path in sorted(folder.rglob("*.py")):
            relative = path.relative_to(folder.parent).as_posix()
            module = relative.removesuffix(".py").replace("/", ".")
            self.files[relative] = Place(relative)
            self._read(ast.parse(path.read_text(encoding="utf-8")), relative, module)

    def _read(self, tree: ast.Module, path: str, module: str) -> None:
        def visit(body, prefix):
            for node in body:
                if isinstance(node, ast.FunctionDef | ast.ClassDef):
                    name = f"{prefix}{node.name}"
                    place = Place(path, node.lineno, f"{module}.{name}")
                    self.objects.setdefault(name, []).append(place)
                    if isinstance(node, ast.ClassDef):
                        visit(node.body, f"{name}.")

        visit(tree.body, "")
        for node in ast.walk(tree):
            if isinstance(node, ast.arg):
                self.other.add(node.arg)
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                self.other.add(node.attr)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                self.other.add(node.id)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                self.other.update((node.value, f'"{node.value}"', f"'{node.value}'"))

    def find(self, name: str, near: tuple[str, ...] = ()) -> Place | None:
        """Return the place of a file, folder, function, class or method.

        Args:
            name: Such as ``MGFDerivative.evidence``, ``like_stats/Poisson.py`` or
                ``like_stats/``.
            near: Other names in the same sentence. A file among them settles which
                function is meant when several files have one of this name.
        """
        name = name.removesuffix("()")
        if name.endswith("/"):
            known = (self.folder / name).is_dir()
            return Place(f"{self.folder.name}/{name}") if known else None
        if name.endswith(".py"):
            found = [
                p for path, p in self.files.items() if f"/{path}".endswith(f"/{name}")
            ]
            return found[0] if len(found) == 1 else None
        found = self.objects.get(name, [])
        if len(found) > 1:
            files = [self.find(other) for other in near if other.endswith(".py")]
            paths = [file.path for file in files if file]
            found = [place for place in found if place.path in paths]
        return found[0] if len(found) == 1 else None

    def knows(self, name: str, near: tuple[str, ...] = ()) -> bool:
        """Whether the name is in the sources, also as a parameter or a setting."""
        word = re.match(r"(\w+)=", name)
        known = name in self.other or (word is not None and word[1] in self.other)
        return known or self.find(name, near) is not None


@functools.cache
def read_python(folder: pathlib.Path) -> PythonSources:
    """Return the names in a folder, which is read once in each run."""
    return PythonSources(folder)


def find_test(reference: str, tests: PythonSources) -> Place | None:
    """Return the place of a test, given as ``file.py::[Class::]test_name``."""
    file, *names = reference.split("::")
    for place in tests.objects.get(".".join(names), []):
        if names and place.path == f"{tests.folder.name}/{file}":
            return place
    return None


DECLARATION = re.compile(
    r"(?:@\[[^\]]*\]\s*)?(?:(?:noncomputable|protected|scoped|nonrec|partial)\s+)*"
    r"(?:theorem|lemma|def|abbrev|structure|class|inductive|instance)\s+([^\s:({\[]+)"
)


def find_lean(folder: pathlib.Path) -> dict[str, Place]:
    """Return the place of every named declaration in the Lean files of a folder."""
    places = {}
    for path in sorted((folder / "Jumufraktiv").rglob("*.lean")):
        spaces: list[str] = []
        lines = path.read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(lines, start=1):
            if line.startswith("namespace "):
                spaces.append(line.split()[1])
            elif spaces and line.split() == ["end", spaces[-1]]:
                spaces.pop()
            elif match := DECLARATION.match(line):
                name = without_namespace(".".join([*spaces, match[1]]))
                places[name] = Place(path.relative_to(folder.parent).as_posix(), number)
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
        self._owner = {
            name: entry for entry in self.entries for name in entry.lean_names
        }
        # A definition that no result names goes to the first result stated with it.
        self.added: dict[str, list[str]] = {entry.slug: [] for entry in self.entries}
        for entry in self.entries:
            named = [self.statements.get(name) for name in entry.lean_names]
            for name in dict.fromkeys(n for s in named if s for n in s.rests_on):
                if name in self.statements and name not in self._owner:
                    self._owner[name] = entry
                    self.added[entry.slug].append(name)

    def statement(self, name: str) -> Statement:
        """Return the record of a Lean name."""
        try:
            return self.statements[without_namespace(name)]
        except KeyError:
            raise ProofError(f"{name} is not in {self.statement_file.name}") from None

    @functools.cached_property
    def _below(self) -> dict[str, list[Entry]]:
        return {entry.slug: self._cited(entry) for entry in self.entries}

    def _cited(self, entry: Entry) -> list[Entry]:
        found = [self.statement(name) for name in entry.lean_names]
        # The proof of an example says nothing about what the result rests on.
        found = [s for s in found if not s.is_example] or found
        owners = {self._owner.get(name) for s in found for name in s.proof_uses}
        return [
            other for other in self.entries if other in owners and other is not entry
        ]

    def kind(self, entry: Entry) -> str:
        """Return the key in ``KINDS`` of a result."""
        found = [self.statement(name) for name in entry.lean_names]
        if all(s.is_example for s in found):
            return "example"
        if all(s.is_definition for s in found):
            return "definition"
        return "used" if entry.is_used else "background"

    def tags(self, entry: Entry) -> list[str]:
        """Return the keys in ``FILTERS`` that hold for a result."""
        tags = [self.kind(entry)]
        if any(name.startswith("Example.") for name in entry.lean_names):
            tags.append("numbers")
        if "Limits" in entry.fields:
            tags.append("limits")
        return tags

    def rests_on(self, entry: Entry) -> list[Entry]:
        """Return the results that the proof of this one uses, in map order."""
        return self._below[entry.slug]

    def definitions(self, entry: Entry) -> list[tuple[str, Entry]]:
        """Return the definitions in the statements, with the results that hold them."""
        names = {n for name in entry.lean_names for n in self.statement(name).rests_on}
        owners = [
            (name, self._owner[name]) for name in sorted(names) if name in self._owner
        ]
        return [(name, owner) for name, owner in owners if owner is not entry]

    def needed_for(self, entry: Entry) -> list[Entry]:
        """Return the results whose proofs use this one, in the order of the map."""
        return [other for other in self.entries if entry in self.rests_on(other)]

    def graph(self) -> list[dict]:
        """Return the data of ``proofs.js``, one record for each result."""
        records = []
        for entry in self.entries:
            words = [entry.title, entry.section, entry.text, *entry.fields.values()]
            words += self.added[entry.slug]
            search = re.sub(r"\$\$.*?\$\$|[`*$\\{}]", " ", " ".join(words), flags=re.S)
            records.append(
                {
                    "id": entry.slug,
                    "title": entry.title,
                    "section": slugify(entry.section),
                    "tags": self.tags(entry),
                    "rests": [other.slug for other in self.rests_on(entry)],
                    "search": " ".join(search.lower().split()),
                }
            )
        return records

    def problems(self) -> list[str]:
        """Return everything in the map that does not hold, in words."""
        found = []
        slugs = [item.slug for item in [*self.sections, *self.entries]]
        found += [f"two headings with the address {s!r}" for s in repeated(slugs)]
        listed = [
            n
            for e in self.entries
            for n in e.lean_names
            if not n.startswith("Example.")
        ]
        found += [f"{name} is in more than one result" for name in repeated(listed)]
        found += [
            f"{name} has a docstring in Lean and is in no result"
            for name, statement in self.statements.items()
            if not statement.is_example and name not in self._owner
        ]
        if not self.limits:
            found.append(f"no list under {NOT_PROVED!r}")
        for entry in self.entries:
            found += [
                f"{entry.title}: {problem}" for problem in self._problems_of(entry)
            ]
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
        used = entry.fields.get("Used by", "")
        names = codes(used)
        known = [name for name in names if self.package.knows(name, tuple(names))]
        found += [
            f"{name} is not in the package, or in several files"
            for name in names
            if name not in known
        ]
        if used and entry.is_used and not known:
            found.append("the field 'Used by' names nothing of the package")
        tested = entry.fields.get("Tested by", "")
        found += [
            f"{name} is not a test"
            for name in codes(tested)
            if not find_test(name, self.tests)
        ]
        if tested and not codes(tested) and not NOTHING.match(tested):
            found.append("the field 'Tested by' names no test")
        return found


def repeated(items: list[str]) -> list[str]:
    """Return the items that occur more than once."""
    return sorted({item for item in items if items.count(item) > 1})


@functools.lru_cache(maxsize=1)
def _load(stamp: tuple[float, ...]) -> Proofs:
    del stamp  # Only there so that a changed file is read again.
    proofs = Proofs()
    if problems := proofs.problems():
        raise ProofError("proofs/THEOREM_MAP.md:\n" + "\n".join(problems))
    return proofs


def load() -> Proofs:
    """Read the files, or return what was read when they have not changed."""
    files = [ROOT / "proofs" / name for name in ("THEOREM_MAP.md", "STATEMENTS.md")]
    return _load(tuple(path.stat().st_mtime for path in files))


# -- From Markdown to docutils ------------------------------------------------

INLINE = re.compile(
    r"`(?P<code>[^`]+)`|\$(?P<math>[^$]+)\$|\*\*(?P<strong>[^*]+)\*\*"
    r"|(?<![\w*])\*(?P<emphasis>[^*\s][^*]*)\*(?![\w*])"
    r"|\[(?P<text>[^\]]+)\]\((?P<url>[^)\s]+)\)",
    flags=re.S,
)


def inline(text: str, code=None) -> list[nodes.Node]:
    """Return the docutils nodes of one paragraph.

    Args:
        text: Markdown with code, mathematics in single dollars, emphasis and links.
        code: Called with what stands in backticks. It returns the nodes for it.
    """
    text = " ".join(text.split())
    found, end = [], 0
    for match in INLINE.finditer(text):
        found.append(nodes.Text(text[end : match.start()]))
        end = match.end()
        if match["code"]:
            found += code(match["code"]) if code else [nodes.literal("", match["code"])]
        elif match["math"]:
            found.append(nodes.math(match["math"], match["math"]))
        elif match["strong"]:
            found.append(nodes.strong("", "", *inline(match["strong"], code)))
        elif match["emphasis"]:
            found.append(nodes.emphasis("", "", *inline(match["emphasis"], code)))
        else:
            url = match["url"]
            url = url if "://" in url else f"{SOURCE}proofs/{url}"
            found.append(nodes.reference("", match["text"], refuri=url, internal=False))
    found.append(nodes.Text(text[end:]))
    return [node for node in found if not (isinstance(node, nodes.Text) and not node)]


def display_math(tex: str) -> nodes.math_block:
    """Return a displayed formula with the attributes that Sphinx reads."""
    tex = tex.strip()
    block = nodes.math_block(tex, tex)
    # Older versions of Sphinx read `nowrap`, and newer ones `no-wrap`.
    block.attributes.update({"nowrap": False, "no-wrap": False, "number": None})
    return block


def blocks(text: str) -> list[nodes.Node]:
    """Return the paragraphs, formulas, lists and tables of a Markdown text."""
    found = []
    for index, part in enumerate(re.split(r"\$\$(.+?)\$\$", text, flags=re.S)):
        if index % 2:
            found.append(display_math(part))
            continue
        for paragraph in filter(None, map(str.strip, re.split(r"\n\s*\n", part))):
            if paragraph.startswith("- "):
                items = re.split(r"^- ", paragraph, flags=re.M)[1:]
                found.append(bullets([inline(item) for item in items]))
            elif paragraph.startswith("|"):
                found.append(table(paragraph))
            else:
                found.append(nodes.paragraph("", "", *inline(paragraph)))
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
    group = nodes.tgroup(
        "", *columns, nodes.thead("", rows[0]), nodes.tbody("", *rows[1:])
    )
    group["cols"] = len(columns)
    return nodes.table("", group)


def bullets(items: list[list[nodes.Node]], *classes: str) -> nodes.bullet_list:
    """Return a bullet list with one paragraph in each item."""
    made = [nodes.list_item("", nodes.paragraph("", "", *item)) for item in items]
    return nodes.bullet_list("", *made, classes=list(classes), bullet="-")


def box(*children: nodes.Node, classes: str) -> nodes.container:
    """Return a ``div``."""
    return nodes.container("", *children, classes=classes.split())


def html(text: str) -> nodes.raw:
    """Return HTML that docutils copies to the page."""
    return nodes.raw("", text, format="html")


def external(text: str, url: str, *classes: str) -> nodes.reference:
    """Return a link to another site."""
    return nodes.reference("", text, refuri=url, internal=False, classes=list(classes))


def lean_block(code: str) -> nodes.literal_block:
    """Return Lean code. Highlighting would make the page 3 times larger."""
    return nodes.literal_block(code, code, language="text", classes=["proof-lean"])


# -- The directives -----------------------------------------------------------


class ProofDirective(Directive):
    """The files, and links that work with and without Sphinx."""

    def run(self) -> list[nodes.Node]:
        """Build the nodes, and report a fault in the files as an error of the page."""
        self.env = getattr(self.state.document.settings, "env", None)
        try:
            self.proofs = load()
            if self.env is not None:
                for path in (self.proofs.map_file, self.proofs.statement_file):
                    self.env.note_dependency(str(path))
            return self.build()
        except ProofError as error:
            raise self.error(str(error)) from error

    def build(self) -> list[nodes.Node]:
        """Return the nodes of the directive."""
        raise NotImplementedError

    def link(self, text: str, label: str, page: str, *classes: str) -> nodes.Element:
        """Return a link to a labelled element of one of the two generated pages."""
        if self.env is None:
            address = label.removeprefix("proof-")
            url = f"{page.rpartition('/')[2]}.html#{address}"
            return nodes.reference(
                "", text, refuri=url, internal=True, classes=list(classes)
            )
        from sphinx import addnodes

        return addnodes.pending_xref(
            "",
            nodes.inline("", text, classes=list(classes)),
            refdomain="std",
            reftype="ref",
            reftarget=label,
            refexplicit=True,
            refwarn=True,
            refdoc=self.env.docname,
        )

    def entry_link(self, entry: Entry, *classes: str) -> nodes.Element:
        """Return a link to the card of a result."""
        return self.link(entry.title, f"proof-{entry.slug}", EXPLORER, *classes)

    def label(self, node: nodes.Element, address: str) -> nodes.Element:
        """Give a node an address on its page and a label for ``:ref:``."""
        node["ids"] = [address]
        node["names"] = [f"proof-{address}"]
        self.state.document.note_explicit_target(node, node)
        return node

    def python_link(self, near: tuple[str, ...]):
        """Return the function that makes links of Python names, for :func:`inline`."""

        def make(name: str) -> list[nodes.Node]:
            literal = nodes.literal("", name)
            place = self.proofs.package.find(name, near)
            if place is None:
                return [literal]
            if place.line is None:
                link = external("", place.url)
                link += literal
                return [link]
            source = external("source", place.url, "proof-source")
            return [self._api_link(literal, place), nodes.Text(" "), source]

        return make

    def _api_link(self, literal: nodes.literal, place: Place) -> nodes.Element:
        """Link to the API pages. Sphinx drops the link if they lack the object."""
        if self.env is None:
            return literal
        from sphinx import addnodes

        target = place.python
        # The API pages document the classes under the name that users import.
        if match := re.search(
            r"\.(MGF(?:Derivative|LinearModel|Prior)(?:\.\w+)?)$", target
        ):
            target = f"jumufraktiv.{match[1]}"
        literal["classes"] += ["xref", "py", "py-obj"]
        return addnodes.pending_xref(
            "",
            literal,
            refdomain="py",
            reftype="obj",
            reftarget=target,
            refexplicit=True,
            refwarn=False,
            refdoc=self.env.docname,
        )

    def statement_nodes(self, name: str) -> list[nodes.Node]:
        """Return a Lean statement below its name, which links to the source."""
        statement = self.proofs.statement(name)
        head = nodes.paragraph(
            "", "", nodes.literal("", statement.name), classes=["proof-name"]
        )
        if place := self.proofs.lean.get(statement.name):
            source = external("source", place.url, "proof-source")
            head += [nodes.Text(" "), source]
        return [head, *blocks(statement.words), lean_block(statement.lean)]


class ProofExplorer(ProofDirective):
    """All results as cards."""

    def build(self) -> list[nodes.Node]:
        """Return one section of the page for each section of the map."""
        data = json.dumps(self.proofs.graph(), ensure_ascii=False).replace("</", "<\\/")
        filters = json.dumps(FILTERS)
        head = (
            '<div id="proof-tools" hidden></div>'
            f'<script type="application/json" id="proof-filters">{filters}</script>'
            f'<script type="application/json" id="proof-data">{data}</script>'
        )
        sections = []
        for part in self.proofs.sections:
            section = nodes.section(
                "", nodes.title("", part.title), classes=["proof-section"]
            )
            section += blocks(part.text)
            section += [self.card(entry) for entry in part.entries]
            sections.append(self.label(section, part.slug))
        return [html(head), *sections]

    def card(self, entry: Entry) -> nodes.Element:
        """Return the card of a result."""
        kind = self.proofs.kind(entry)
        card = nodes.section(
            "", nodes.title("", "", *inline(entry.title)), classes=["proof-card"]
        )
        meta = nodes.paragraph("", "", classes=["proof-meta"])
        meta += nodes.inline(
            "", KINDS[kind], classes=["proof-kind", f"proof-kind-{kind}"]
        )
        meta += self.link(
            "Show on the map", f"proof-map-{entry.slug}", MAP, "proof-to-map"
        )
        card += meta
        card += blocks(entry.text)
        card += self.facts(entry)
        names = [*entry.lean_names, *self.proofs.added[entry.slug]]
        count = "statement" if len(names) == 1 else "statements"
        card += html(f"<details><summary>{len(names)} {count} in Lean</summary>")
        for name in names:
            card += self.statement_nodes(name)
        card += html("</details>")
        return self.label(card, entry.slug)

    def facts(self, entry: Entry) -> nodes.definition_list:
        """Return the fields of a result and its links to other results."""
        used = entry.fields["Used by"]
        links = {
            "Used by": self.python_link(tuple(codes(used))),
            "Tested by": self.test_link,
        }
        made = []
        for name in ("Holds when", "Limits", "Used by", "Tested by"):
            if text := entry.fields.get(name):
                content = inline(text[0].upper() + text[1:], links.get(name))
                made.append(self.fact(name, nodes.paragraph("", "", *content)))
        related = {
            "Proof uses": [self.entry_link(o) for o in self.proofs.rests_on(entry)],
            "Needed for": [self.entry_link(o) for o in self.proofs.needed_for(entry)],
            "Definitions": [
                self.link(name, f"proof-{owner.slug}", EXPLORER, "proof-definition")
                for name, owner in self.proofs.definitions(entry)
            ],
        }
        for name, links in related.items():
            content = [bullets([[link] for link in links], "proof-links")]
            if len(links) > LONG:
                summary = f"<details><summary>{len(links)} results</summary>"
                content = [html(summary), *content, html("</details>")]
            if links:
                made.append(self.fact(name, *content))
        return nodes.definition_list("", *made, classes=["proof-facts", "simple"])

    def fact(self, name: str, *content: nodes.Node) -> nodes.definition_list_item:
        """Return one row of the facts."""
        return nodes.definition_list_item(
            "", nodes.term("", name), nodes.definition("", *content)
        )

    def test_link(self, reference: str) -> list[nodes.Node]:
        """Return a link to a test. The name of its file is left to the link."""
        place = find_test(reference, self.proofs.tests)
        link = external("", place.url, "proof-test")
        link += nodes.literal("", reference.rpartition("::")[2])
        return [link]


class ProofMap(ProofDirective):
    """All results by section, which ``proofs.js`` makes into a map."""

    def build(self) -> list[nodes.Node]:
        """Return the sections of the map, each with a list of links to the cards."""
        data = json.dumps(self.proofs.graph(), ensure_ascii=False).replace("</", "<\\/")
        found = [
            html(
                '<div id="proof-focus" hidden></div>'
                f'<script type="application/json" id="proof-data">{data}</script>'
            )
        ]
        for part in self.proofs.sections:
            chips = bullets(
                [[self.entry_link(entry)] for entry in part.entries], "proof-chips"
            )
            for item, entry in zip(chips, part.entries, strict=True):
                self.label(item, f"map-{entry.slug}")
            title = nodes.paragraph("", "", nodes.strong("", part.title))
            found.append(box(title, chips, classes="proof-layer"))
        return [box(*found, classes="proof-map")]


class ProofLimits(ProofDirective):
    """The list of what is not proved."""

    def build(self) -> list[nodes.Node]:
        """Return the text under the heading "Not proved"."""
        return blocks(self.proofs.limits)


class ProofChain(ProofDirective):
    r"""A diagram of boxes in rows, with arrows from each row to the next.

    Blocks are separated by a blank line. The first line of a block has the number
    of its row, its title, and the heading of ``THEOREM_MAP.md`` that it links to. Then
    come a formula and a sentence::

        3 | Evidence | The evidence is a derivative
        $$ p(y) = c\, D^a M(-b) $$
        The integral of the likelihood over the prior.
    """

    has_content = True

    def build(self) -> list[nodes.Node]:
        """Return the rows, with the lines of the arrows between them."""
        headings = [*self.proofs.sections, *self.proofs.entries]
        slugs = {heading.title: heading.slug for heading in headings}
        rows: dict[str, list[nodes.Node]] = {}
        for block in re.split(r"\n\s*\n", "\n".join(self.content).strip()):
            head, _, body = block.partition("\n")
            row, title, target = (part.strip() for part in head.split("|"))
            if target not in slugs:
                raise ProofError(f"no heading {target!r} in THEOREM_MAP.md")
            link = self.link(title, f"proof-{slugs[target]}", EXPLORER)
            heading = nodes.paragraph("", "", link, classes=["proof-box-title"])
            rows.setdefault(row, []).append(
                box(heading, *blocks(body), classes="proof-box")
            )
        found, above = [], 0
        for boxes in rows.values():
            if above:
                found.append(html(connector(above, len(boxes))))
            found.append(box(*boxes, classes=f"proof-row proof-row-{len(boxes)}"))
            above = len(boxes)
        return [box(*found, classes="proof-chain")]


def connector(above: int, below: int) -> str:
    """Return the lines from the boxes of one row, over a bar, to the next row."""
    tops = [100 * (2 * i + 1) / (2 * above) for i in range(above)]
    ends = [100 * (2 * i + 1) / (2 * below) for i in range(below)]
    path = "".join(f"M{x:g} 0V10" for x in tops) + "".join(
        f"M{x:g} 10V20" for x in ends
    )
    path += f"M{min(tops + ends):g} 10H{max(tops + ends):g}"
    return (
        '<svg class="proof-join" viewBox="0 0 100 20" preserveAspectRatio="none" '
        f'aria-hidden="true"><path d="{path}"/></svg>'
    )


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
            term = nodes.term("", "", nodes.literal("", part))
            text = nodes.paragraph("", "", *inline(meaning))
            rows.append(
                nodes.definition_list_item("", term, nodes.definition("", text))
            )
        return [
            name,
            code,
            nodes.definition_list("", *rows, classes=["proof-parts", "simple"]),
        ]


DIRECTIVES = {
    "proof-explorer": ProofExplorer,
    "proof-map": ProofMap,
    "proof-chain": ProofChain,
    "proof-statement": ProofStatement,
    "proof-limits": ProofLimits,
}


def add_assets(app, pagename, templatename, context, doctree):
    """Load the style and the script on the pages on the proofs only."""
    del templatename, context, doctree
    if pagename.startswith("proofs/"):
        app.add_css_file("proofs.css")
        app.add_js_file("proofs.js", loading_method="defer")


def setup(app):
    """Register the directives with Sphinx."""
    for name, directive in DIRECTIVES.items():
        app.add_directive(name, directive)
    app.connect("html-page-context", add_assets)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
