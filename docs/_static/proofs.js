/* For the pages that docs/_ext/proofs.py builds: formulas that are typeset when they are
   needed, the search on the page of results, and the map. Without this script the pages
   are complete, and MathJax typesets every formula at once. */
(function () {
  "use strict";

  const cards = Array.from(document.querySelectorAll(".proof-card"));

  // -- Formulas ----------------------------------------------------------------

  /* The page of results has more than 1,500 formulas. This script runs before MathJax and
     hides each card and each fold in it from the first pass, with the class that MathJax
     ignores. `processHtmlClass` would overrule that class inside elements named `math`. */
  const LATER = "mathjax_ignore";

  function typeset(node) {
    if (!node.classList.contains(LATER)) {
      return;
    }
    node.classList.remove(LATER);
    const startup = window.MathJax.startup;
    // Without a promise MathJax has not started, and its first pass will find the node.
    if (startup && startup.promise) {
      startup.promise = startup.promise.then(() => MathJax.typesetPromise([node]));
    }
  }

  if (cards.length && "IntersectionObserver" in window) {
    window.MathJax = window.MathJax || {};
    window.MathJax.options = {
      ...window.MathJax.options,
      processHtmlClass: "mathjax_process",
    };
    const near = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            near.unobserve(entry.target);
            typeset(entry.target);
          }
        }
      },
      { rootMargin: "100% 0%" },
    );
    for (const card of cards) {
      const fold = card.querySelector(":scope > details");
      fold.classList.add(LATER);
      // A click, a key and the browser's own search all open a fold with this event.
      fold.addEventListener("toggle", () => typeset(fold));
      card.classList.add(LATER);
      near.observe(card);
    }
    window.addEventListener("beforeprint", () => cards.forEach(typeset));
  }

  // -- Lean statements ---------------------------------------------------------

  // The rest of a line that wraps starts to the right of the line's own indentation.
  for (const line of document.querySelectorAll(".proof-lean .hll")) {
    line.style.setProperty("--indent", `${line.textContent.search(/\S|$/)}ch`);
  }

  // -- The search on the page of results ---------------------------------------

  function addSearch() {
    const sections = Array.from(document.querySelectorAll(".proof-section"));
    const tools = document.createElement("div");
    tools.setAttribute("role", "search");
    tools.className = "proof-tools";
    tools.innerHTML = `
      <label>Search
        <input type="search" placeholder="gamma, evidence, post_mgf" autocomplete="off">
      </label>
      <label>Topic <select><option value="">All topics</option></select></label>
      <p><span role="status"></span> <button type="button">Show all</button></p>`;
    const [words, topic, status, button] = ["input", "select", "span", "button"].map(
      (tag) => tools.querySelector(tag),
    );
    for (const section of sections) {
      // The heading also holds the link to itself.
      const title = section.querySelector("h2").firstChild.textContent;
      topic.append(new Option(title, section.id));
    }

    // Of a Lean statement only the name counts, because its code names much of the library.
    // A folded list of links does not count, because the match would be out of sight.
    const texts = cards.map((card) => {
      const copy = card.cloneNode(true);
      const names = Array.from(copy.querySelectorAll(".proof-name"));
      copy.querySelectorAll("details").forEach((fold) => fold.remove());
      return [copy, ...names].map((node) => node.textContent.toLowerCase()).join(" ");
    });

    function apply() {
      const wanted = words.value.toLowerCase().split(/\s+/).filter(Boolean);
      cards.forEach((card, i) => {
        card.hidden =
          !wanted.every((word) => texts[i].includes(word)) ||
          Boolean(topic.value && card.parentNode.id !== topic.value);
      });
      for (const section of sections) {
        section.hidden = !section.querySelector(".proof-card:not([hidden])");
      }
      const shown = cards.filter((card) => !card.hidden).length;
      const all = shown === cards.length;
      status.textContent = all ? `${shown} results` : `${shown} of ${cards.length} results`;
      button.hidden = all;
    }

    function reset() {
      words.value = "";
      topic.value = "";
      apply();
    }

    words.addEventListener("input", apply);
    topic.addEventListener("change", apply);
    button.addEventListener("click", () => {
      reset();
      words.focus();
    });
    // An address of a card that the search hides shows all cards again.
    function reveal(hash) {
      const target = document.getElementById(hash.slice(1));
      if (target && target.closest("[hidden]")) {
        reset();
        target.scrollIntoView();
      }
    }
    // A link to the address that the page already has changes nothing in the address.
    document.addEventListener("click", (event) => {
      const link = event.target.closest('a[href^="#"]');
      if (link) {
        reveal(link.hash);
      }
    });
    window.addEventListener("hashchange", () => reveal(location.hash));
    sections[0].before(tools);
    apply();
  }

  // -- The map -----------------------------------------------------------------

  function addMap(map) {
    const uses = JSON.parse(map.querySelector("script").textContent);
    const results = new Map();
    for (const item of map.querySelectorAll("li")) {
      const slug = item.id.replace("map-", "");
      const link = item.querySelector("a");
      results.set(slug, { link, title: link.textContent, card: link.href });
      // The address now selects a result, and the browser must not scroll to the item.
      item.removeAttribute("id");
      link.href = `#map-${slug}`;
    }
    const diagram = document.createElement("div");
    diagram.className = "proof-diagram";
    diagram.innerHTML = `
      <div><p>Its proof uses</p><ul class="proof-chips"></ul></div>
      <div class="proof-selected" tabindex="-1"><strong></strong><a>Formula and conditions</a></div>
      <div><p>Needed for</p><ul class="proof-chips"></ul></div>`;
    const [below, above] = diagram.querySelectorAll("ul");
    const middle = diagram.querySelector(".proof-selected");

    function fill(list, slugs) {
      list.replaceChildren(
        ...slugs.map((slug) => {
          const item = document.createElement("li");
          const link = document.createElement("a");
          link.href = `#map-${slug}`;
          link.textContent = results.get(slug).title;
          item.append(link);
          return item;
        }),
      );
      list.parentNode.classList.toggle("proof-empty", slugs.length === 0);
    }

    function show(slug) {
      for (const [other, { link }] of results) {
        link.setAttribute("aria-current", String(other === slug));
      }
      middle.querySelector("strong").textContent = results.get(slug).title;
      middle.querySelector("a").href = results.get(slug).card;
      fill(below, uses[slug]);
      fill(
        above,
        Object.keys(uses).filter((other) => uses[other].includes(slug)),
      );
    }

    function follow() {
      const slug = location.hash.replace("#map-", "");
      if (results.has(slug)) {
        show(slug);
        diagram.scrollIntoView({ block: "start" });
        // The link that was pressed may be gone. The focus also has the title read aloud.
        middle.focus({ preventScroll: true });
      }
    }

    map.prepend(diagram);
    show(results.keys().next().value);
    follow();
    window.addEventListener("hashchange", follow);
  }

  if (cards.length) {
    addSearch();
  }
  const map = document.querySelector(".proof-map");
  if (map) {
    addMap(map);
  }
})();
