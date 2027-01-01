/* The search on the page of results, and the map of what rests on what. Both pages are
   complete without this script. It reads the data that docs/_ext/proofs.py puts on them. */
(function () {
  "use strict";

  const LONG = 8; // a longer list on the map starts with this many results

  const read = (id) => {
    const node = document.getElementById(id);
    return node && JSON.parse(node.textContent);
  };

  /** Make an element. `children` are elements or text. */
  function make(tag, attributes, ...children) {
    const node = document.createElement(tag);
    for (const [name, value] of Object.entries(attributes || {})) {
      node.setAttribute(name, value);
    }
    node.append(...children);
    return node;
  }

  function option(value, text) {
    return make("option", { value }, text);
  }

  // -- The page of results -----------------------------------------------------

  function addSearch(tools, results, filters) {
    const cards = results.map((result) => ({
      result,
      node: document.getElementById(result.id),
    }));
    const sections = Array.from(document.querySelectorAll(".proof-section"));
    const title = (section) => {
      // The link to the heading is part of its text.
      const heading = section.querySelector("h2");
      return heading.firstChild.textContent;
    };

    const words = make("input", {
      type: "search",
      placeholder: "gamma, evidence, post_mgf, caputoDeriv",
      autocomplete: "off",
    });
    const section = make(
      "select",
      {},
      option("", "All topics"),
      ...sections.map((node) => option(node.id, title(node))),
    );
    const present = Object.keys(filters).filter((key) =>
      results.some((result) => result.tags.includes(key)),
    );
    const filter = make(
      "select",
      {},
      option("", "All results"),
      ...present.map((key) => option(key, filters[key])),
    );
    const count = make("span", { role: "status" });
    const clear = make("button", { type: "button" }, "Show all");

    function apply() {
      const wanted = words.value.toLowerCase().split(/\s+/).filter(Boolean);
      let shown = 0;
      for (const { result, node } of cards) {
        const match =
          (!section.value || result.section === section.value) &&
          (!filter.value || result.tags.includes(filter.value)) &&
          wanted.every((word) => result.search.includes(word));
        node.hidden = !match;
        shown += match ? 1 : 0;
      }
      for (const node of sections) {
        node.hidden = !node.querySelector(".proof-card:not([hidden])");
      }
      const all = shown === cards.length;
      count.textContent = all
        ? `${shown} results`
        : shown
          ? `${shown} of ${cards.length} results`
          : "No result has all of these words.";
      clear.hidden = all;
    }

    function reset() {
      words.value = "";
      section.value = "";
      filter.value = "";
      apply();
    }

    /** A link to a card that the filters hide shows all cards again. */
    function reveal() {
      const target = document.getElementById(
        decodeURIComponent(location.hash.slice(1)),
      );
      if (target && target.closest("[hidden]")) {
        reset();
        target.scrollIntoView();
      }
    }

    words.addEventListener("input", apply);
    section.addEventListener("change", apply);
    filter.addEventListener("change", apply);
    clear.addEventListener("click", () => {
      reset();
      words.focus();
    });
    window.addEventListener("hashchange", reveal);
    // A click on a link to the address that the page already has changes no hash.
    document.addEventListener("click", (event) => {
      if (event.target.closest('a[href^="#"]')) {
        setTimeout(reveal);
      }
    });

    tools.append(
      make(
        "div",
        { class: "proof-controls", role: "search", "aria-label": "Results" },
        make("label", {}, "Search", words),
        make("label", {}, "Topic", section),
        make("label", {}, "Show", filter),
      ),
      make("p", { class: "proof-count" }, count, clear),
    );
    tools.hidden = false;
    apply();
  }

  // -- The map -----------------------------------------------------------------

  function addMap(focus, results) {
    const byId = new Map(results.map((result) => [result.id, result]));
    const needs = (id) => results.filter((result) => result.rests.includes(id));
    const chips = new Map(
      results.map((result) => [
        result.id,
        document.getElementById(`map-${result.id}`).querySelector("a"),
      ]),
    );
    const card = new Map(
      results.map(({ id }) => [id, chips.get(id).getAttribute("href")]),
    );

    const pick = make("select", {});
    for (const layer of document.querySelectorAll(".proof-layer")) {
      const group = make("optgroup", { label: layer.querySelector("p").textContent });
      for (const item of layer.querySelectorAll("li")) {
        const id = item.id.replace(/^map-/, "");
        group.append(option(id, byId.get(id).title));
      }
      pick.append(group);
    }
    const diagram = make("div", { class: "proof-diagram", "aria-live": "polite" });
    focus.classList.add("proof-focus");
    focus.append(make("label", { class: "proof-pick" }, "Result", pick), diagram);

    function links(items) {
      return items.map((item) => {
        const link = make("a", { href: `#map-${item.id}` }, item.title);
        link.addEventListener("click", (event) => choose(event, item.id));
        return make("li", {}, link);
      });
    }

    function side(heading, items, none) {
      const list = make("ul", { class: "proof-tree" }, ...links(items));
      if (items.length > LONG + 1) {
        const more = make("button", { type: "button" }, `${items.length - LONG} more`);
        more.addEventListener("click", () => {
          list.replaceChildren(...links(items));
          list.children[LONG].querySelector("a").focus();
        });
        list.replaceChildren(...links(items.slice(0, LONG)), make("li", {}, more));
      }
      return make(
        "div",
        { class: "proof-side" },
        make("p", {}, heading),
        items.length ? list : make("span", { class: "proof-none" }, none),
      );
    }

    function select(id) {
      const result = byId.get(id);
      const below = result.rests.map((other) => byId.get(other));
      const above = needs(id);
      pick.value = id;
      diagram.replaceChildren(
        side("Its proof uses", below, "No other result of this list"),
        make(
          "div",
          { class: "proof-middle", tabindex: "-1" },
          make("strong", {}, result.title),
          make("a", { href: card.get(id) }, "Formula and conditions"),
        ),
        side("Needed for", above, "No other result of this list"),
      );
      diagram.classList.toggle("proof-has-below", below.length > 0);
      diagram.classList.toggle("proof-has-above", above.length > 0);
      for (const [other, chip] of chips) {
        const isBelow = result.rests.includes(other);
        const isAbove = above.includes(byId.get(other));
        chip.classList.toggle("proof-selected", other === id);
        chip.classList.toggle("proof-below", isBelow);
        chip.classList.toggle("proof-above", isAbove);
        chip.classList.toggle("proof-apart", other !== id && !isBelow && !isAbove);
        if (other === id) {
          chip.setAttribute("aria-current", "true");
        } else {
          chip.removeAttribute("aria-current");
        }
      }
    }

    function choose(event, id) {
      event.preventDefault();
      const inDiagram = diagram.contains(event.target);
      history.replaceState(null, "", `#map-${id}`);
      select(id);
      focus.scrollIntoView({ block: "nearest" });
      if (inDiagram) {
        // The link that was pressed is gone, and a keyboard needs a place to go on from.
        diagram.querySelector(".proof-middle").focus({ preventScroll: true });
      }
    }

    function fromAddress() {
      const id = decodeURIComponent(location.hash).replace(/^#map-/, "");
      if (byId.has(id)) {
        select(id);
        focus.scrollIntoView({ block: "nearest" });
        return true;
      }
      return false;
    }

    for (const [id, chip] of chips) {
      chip.setAttribute("href", `#map-${id}`);
      chip.addEventListener("click", (event) => choose(event, id));
    }
    pick.addEventListener("change", () => {
      history.replaceState(null, "", `#map-${pick.value}`);
      select(pick.value);
    });
    window.addEventListener("hashchange", fromAddress);
    focus.hidden = false;
    if (!fromAddress()) {
      // Start with the result that the most proofs use.
      const counts = results.map(({ id }) => needs(id).length);
      select(results[counts.indexOf(Math.max(...counts))].id);
    }
  }

  const results = read("proof-data");
  const tools = document.getElementById("proof-tools");
  const focus = document.getElementById("proof-focus");
  if (results && tools) {
    addSearch(tools, results, read("proof-filters"));
  } else if (results && focus) {
    addMap(focus, results);
  }
})();
