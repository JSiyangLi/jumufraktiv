# Proofs

Lean 4 proofs of the exact identities behind jumufraktiv. They cover the mathematics, for
real numbers. They do not cover the Python code, its quadrature, its tolerances or
floating-point arithmetic, which the test suite checks. Work on the Python package does not
need Lean, and an installed package does not contain this folder.

The documentation has [a page on what is proved](https://jsiyangli.github.io/jumufraktiv/proofs/index.html),
with every result as a card that can be searched and a map of which result uses which. It is built from
the two Markdown files below.

| File | What it holds |
|---|---|
| [`THEOREM_MAP.md`](THEOREM_MAP.md) | each result in words, with its formula, its conditions, the Python code that uses it and the tests that check the code |
| [`STATEMENTS.md`](STATEMENTS.md) | the definitions and results, each in words and then in Lean, with the results that its proof uses |
| `Jumufraktiv/` | the Lean sources |
| `Audit.lean` | fails on an unfinished proof, an added axiom or a file outside the build |
| `Statements.lean` | writes `STATEMENTS.md`, and fails when the file is out of date |

## Build

With [elan](https://github.com/leanprover/elan) installed, in this folder:

```bash
lake exe cache get              # the compiled Mathlib, several gigabytes
lake build
lake lean Audit.lean
lake lean Statements.lean
```

`lean-toolchain` and `lakefile.toml` pin the versions of Lean and
[Mathlib](https://github.com/leanprover-community/mathlib4), Lean's mathematics library. CI
runs these commands when the folder changes.

## What the results assume

- **The prior is a measure on the real line** that gives no mass to zero or negative values.
  Its mass may be infinite, so improper priors are included. Working with measures covers
  densities, discrete priors and mixtures of both.
- **The moment-generating function $M$ is finite at the points that a result uses**, such as $-b$.
  The last point where $M$ is finite is included. A moment can be infinite there, and the derivative
  of $M$ of the same order then does not exist. Lean gives both the value 0, so the formulas have 0
  on both sides.
- **The orders are real numbers**, and one definition, `caputoDeriv`, covers them. At a whole order
  it is the ordinary derivative, taken from the left because $M$ can be infinite on the right. At
  any other order $a > 0$ it is the Liouville-Caputo derivative with lower limit $-\infty$, which the
  package uses. For $a < 0$ it is an integral of $M$ and gives negative moments. The package does not
  use such orders.
- **The Riemann-Liouville derivative is a different operator.** The Liouville-Caputo derivative
  differentiates first and integrates afterwards. The Riemann-Liouville derivative integrates first.
  The project does not define it, and two results give cases where its integral is infinite.
- **Several latent parameters have independent priors.** Two sets of results cover them. In the
  first, each observation depends on the parameter of one group. In the second, observation $i$
  depends on $\beta_i = d_i + \sum_j R_{ij}\, \theta_j$, where the offsets $d_i$ and the entries of
  the design matrix $R$ are not negative. The second set multiplies out the powers of the
  observations whose $\beta_i$ has several terms. The formulas need whole orders for these
  observations. The conditions for a finite evidence and a proper posterior do not. Each prior is
  σ-finite, which means that the real line is a countable union of sets of finite mass. Every prior
  with a density is σ-finite.
- **Three special functions are defined by their integrals**, because Mathlib does not have them:
  Tricomi's function $U$, the upper incomplete gamma function $\Gamma(a, z)$ and the modified Bessel
  function $K_\nu$. The link to the functions of SciPy for them, such as `hyperu`, `gammaincc` and
  `kv`, is not proved.

## Adding a result

1. State it in Lean, and give it a docstring that says the same in words. A helper lemma has no
   docstring, which keeps it out of `STATEMENTS.md`.
2. Name every condition in the statement. No proof may use `sorry` or a new axiom.
3. Run `ACCEPT=1 lake lean Statements.lean`, and read each new entry of `STATEMENTS.md`. Whether
   the words agree with the Lean version is for the reader to check. A changed proof can change the
   line `Proof uses` of an entry, so run the command after changing a proof too.
4. Add an entry to `THEOREM_MAP.md`, or add the theorem to the entry that it belongs to.
5. Run `pytest tests/test_proofs_page.py`, which needs no Lean. It fails when a theorem with a
   docstring is in no entry, and when an entry lacks a field or names a theorem, a function or a test
   that does not exist. Worked examples in the namespace `Jumufraktiv.Example` may be left out of the
   map.

An entry has this form. Its section is the `##` heading above it, and the title is its address on the
page of the documentation. The field `Limits` is optional, and it says what a reader might expect and the
result does not cover. A field without an answer says `none`.

```markdown
### Title in at most eight words

One to three sentences for a reader who knows basic probability.

$$ the formula $$

- **Holds when:** the conditions in words
- **Used by:** `MGFDerivative.evidence`, and what the code does with the result
- **Tested by:** `test_file.py::test_name`
- **Lean:** `theorem_name`, `Example.name`
- **Limits:** what is not covered
```

The list "Not proved" at the end of `THEOREM_MAP.md` is on the page too. Remove a line when its result is
proved. When the Python code named in the map changes, check that the result still describes it.
