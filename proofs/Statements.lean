import Jumufraktiv
import Lean.Elab.Command

/-!
Keeps the words and the Lean version of each result side by side in `STATEMENTS.md`, and
reports results where one changed without the other. Run it from the folder that holds
the lakefile:

    lake lean Statements.lean             -- compare with STATEMENTS.md, fail on a difference
    ACCEPT=1 lake lean Statements.lean    -- write STATEMENTS.md after reading each item
    BLIND=1 lake lean Statements.lean     -- print the Lean versions without the words
    LIST=1 lake lean Statements.lean      -- print every statement of the library, one per line

The words are the docstrings. Every theorem and definition with a docstring in a module below
`recorded` has an entry, and so has every definition of the project that one of them uses.

The Lean version is the type of a theorem together with every project definition that the
type depends on, so an edit deep inside a definition is reported at each affected theorem.
Two changes stay unnoticed: the body of a `partial` definition, and the default value of a field.

An entry ends with two lists of names. `Rests on` has the definitions that the statement needs to
be understood. `Proof uses` has the recorded theorems that the proof cites, in person or through
lemmas that have no docstring. The documentation draws its map of the results from the second list.
A module docstring with a `## Question` heading is copied to the top of the file.
-/

open Lean Elab Command

namespace Statements

def roots : List Name := [`Jumufraktiv]
def recorded : List Name := [`Jumufraktiv]
def record : System.FilePath := "STATEMENTS.md"

def isOwn (env : Environment) (name : Name) : Bool :=
  (env.getModuleIdxFor? name).any fun idx =>
    roots.any (·.isPrefixOf env.header.moduleNames[idx.toNat]!)

/-- The project definitions that `start` depends on, directly or through another definition. -/
partial def definitionsUsed (env : Environment) (start : Expr) : Array Name :=
  start.getUsedConstants.foldl visit #[]
where
  visit (seen : Array Name) (name : Name) : Array Name := Id.run do
    unless isOwn env name && !seen.contains name do return seen
    let some info := env.find? name | return seen
    if info matches .thmInfo _ then return seen
    let mut next := info.type.getUsedConstants
    if let .defnInfo d := info then next := next ++ d.value.getUsedConstants
    if let .inductInfo i := info then next := next ++ i.ctors
    return next.foldl visit (seen.push name)

/-- Whether `info` is proved, which includes an instance of a class of propositions. -/
def isResult (info : ConstantInfo) : CommandElabM Bool :=
  if info matches .thmInfo _ then return true else liftTermElabM (Meta.isProp info.type)

/-- The names in `recorded` that the proof of `start` cites. The search goes through every other
declaration of the project and stops at a recorded one. -/
partial def resultsUsed (env : Environment) (recorded : NameSet) (start : Name) : Array Name :=
  (visit (#[], {}) start).1
where
  visit (state : Array Name × NameSet) (name : Name) : Array Name × NameSet := Id.run do
    if state.2.contains name || !isOwn env name then return state
    let state := (state.1, state.2.insert name)
    if name != start && recorded.contains name then return (state.1.push name, state.2)
    let some info := env.find? name | return state
    let value := (info.value? (allowOpaque := true)).elim #[] (·.getUsedConstants)
    return (info.type.getUsedConstants ++ value).foldl visit state

/-- The type of `info`, and its body when `info` is a definition. -/
def ownHash (info : ConstantInfo) : UInt64 :=
  match info with
  | .defnInfo d => mixHash info.type.hash d.value.hash
  | _ => info.type.hash

structure Entry where
  name : String
  words : String
  lean : String
  leanHash : UInt64
  uses : String

def usesPrefix : String := "Proof uses: "

def Entry.tag (e : Entry) : String := s!"<!-- {e.name} | {e.leanHash} | {e.words.hash} -->"

/-- The name as the source has it. A private name comes with its module. -/
def shown (name : Name) : String :=
  match privatePrefix? name with
  | some p =>
    s!"{privateToUserName name} (private in {p.getPrefix.replacePrefix `_private .anonymous})"
  | none => name.toString

/-- Whether Lean compiled the recursion in `body` into a form that is hard to read. -/
def isCompiledRecursion (body : Expr) : Bool :=
  body.getUsedConstants.any fun n =>
    n matches .str _ "brecOn" | .str _ "_unary" | ``WellFounded.fix | ``WellFounded.Nat.fix

/-- The signature, followed by the body of a definition or the constructors of a structure.
A recursive definition is shown through its equations. Numerals show their type, because
`1 / 2` is `0` in the natural numbers. -/
def leanText (info : ConstantInfo) : CommandElabM String := liftTermElabM do
  withOptions (·.setBool `pp.numericTypes true) do
    let signature (n : Name) := return (← PrettyPrinter.ppSignature n).fmt.pretty
    match info with
    | .defnInfo d =>
      if isCompiledRecursion d.value then
        if let some equations ← Meta.getEqnsFor? d.name then
          let types ← equations.mapM fun e => do Meta.ppExpr (← getConstInfo e).type
          return "\n".intercalate ((← signature d.name) :: types.toList.map (·.pretty))
      let body ← Meta.lambdaTelescope d.value fun _ body => Meta.ppExpr body
      return s!"{← signature d.name} :=\n  {body.pretty}"
    | .inductInfo i => return "\n".intercalate (← (i.name :: i.ctors).mapM signature)
    | _ => signature info.name

/-- Names that belong to another declaration and get no entry of their own. -/
def isPart (env : Environment) (n : Name) : Bool :=
  (privateToUserName n).isInternalDetail || env.isProjectionFn n || isAuxRecursor env n ||
    env.find? n matches some (.ctorInfo _) | some (.recInfo _)

/-- What the entry of a declaration depends on: the statement of a theorem, all of a definition. -/
def startOf (info : ConstantInfo) : Expr :=
  if info matches .thmInfo _ then info.type else mkConst info.name

def entry (env : Environment) (results : NameSet) (info : ConstantInfo) :
    CommandElabM Entry := do
  let used := (definitionsUsed env (startOf info)).toList.filter (· != info.name)
  let leanHash := used.foldl (init := ownHash info) fun h n =>
    (env.find? n).elim h fun i => mixHash h (ownHash i)
  let names := used.filter (!isPart env ·) |>.map (s!"`{shown ·}`")
  let rests := if names.isEmpty then "" else s!"\nRests on: {", ".intercalate names}\n"
  let words := ((← findDocString? env info.name).getD "").trimAscii.toString
  let lean := s!"```lean\n{← leanText info}\n```\n{rests}"
  let cited := (resultsUsed env results info.name).qsort (·.toString < ·.toString)
  let uses := if cited.isEmpty || !results.contains info.name then "" else
    s!"{usesPrefix}{", ".intercalate (cited.toList.map (s!"`{shown ·}`"))}"
  return { name := shown info.name, words, lean, leanHash, uses }

/-- Every declaration that somebody wrote, documented or not, for searches with `grep`. -/
def printAll (env : Environment) : CommandElabM Unit := do
  for (module, data) in env.header.moduleNames.zip env.header.moduleData do
    unless roots.any (·.isPrefixOf module) do continue
    for name in data.constNames do
      if isPart env name || (← findDeclarationRanges? name).isNone then continue
      let text ← liftTermElabM do return (← PrettyPrinter.ppSignature name).fmt.pretty 1000000
      IO.println s!"{module}: {text}"

run_cmd do
  let env ← getEnv
  if (← IO.getEnv "LIST") == some "1" then
    printAll env
    return
  let mut results : NameSet := {}
  for (module, data) in env.header.moduleNames.zip env.header.moduleData do
    unless recorded.any (·.isPrefixOf module) do continue
    for name in data.constNames do
      if isPrivateName name || isPart env name then continue
      if (← findDocString? env name).isNone then continue
      if let some info := env.find? name then
        if ← isResult info then results := results.insert name
  let mut sections : Array (String × Array Entry) := #[]
  let mut known : NameSet := {}
  let mut used : NameSet := {}
  let mut order : Array Name := #[]
  let mut question := ""
  for (module, data) in env.header.moduleNames.zip env.header.moduleData do
    unless recorded.any (·.isPrefixOf module) do continue
    for doc in (getModuleDoc? env module).getD #[] do
      if doc.doc.contains "## Question" then question := question ++ s!"\n{doc.doc.trimAscii}\n"
    let mut found : Array (Nat × Entry) := #[]
    for name in data.constNames do
      if isPrivateName name || isPart env name then continue
      let some info := env.find? name | continue
      if (← findDocString? env name).isNone then continue
      let line := (← findDeclarationRanges? name).elim 0 (·.range.pos.line)
      found := found.push (line, ← entry env results info)
      known := known.insert name
      for d in definitionsUsed env (startOf info) do
        unless used.contains d do
          used := used.insert d
          order := order.push d
    unless found.isEmpty do
      sections := sections.push (module.toString, found.qsort (·.1 < ·.1) |>.map (·.2))
  if sections.isEmpty then throwError "no documented statement was found under {recorded}"
  let rest := order.filter fun d => !known.contains d && !isPart env d
  let rest ← rest.filterMapM fun d => do (env.find? d).mapM (entry env results)
  unless rest.isEmpty do
    sections := sections.push ("Other definitions that these results use", rest)
  let entries := sections.flatMap (·.2)
  let blind := (← IO.getEnv "BLIND") == some "1"
  let mut sheet := ""
  for (title, es) in sections do
    sheet := sheet ++ s!"\n## {title}\n"
    for e in es do
      let words := if e.words.isEmpty then "(no words)" else e.words
      let words := if blind then "" else s!"{e.tag}\n\n{words}\n\n"
      let uses := if blind || e.uses.isEmpty then "" else s!"\n{e.uses}\n"
      sheet := sheet ++ s!"\n### `{e.name}`\n{words}{e.lean}{uses}"
  if blind then
    IO.println sheet
    return
  if (← IO.getEnv "ACCEPT") == some "1" then
    let top := "# Statements\n\n" ++
      "Written by `Statements.lean`. Edit the docstrings in the Lean files.\n"
    IO.FS.writeFile record (top ++ question ++ sheet)
    logInfo m!"wrote {entries.size} statements to {record}"
    return
  unless ← record.pathExists do
    throwError "{record} does not exist. Read the statements, then run it again with `ACCEPT=1`"
  let mut old : Std.HashMap String (String × String) := {}
  let mut oldUses : Std.HashMap String String := {}
  let mut current := ""
  for line in (← IO.FS.readFile record).splitOn "\n" do
    if line.startsWith usesPrefix then oldUses := oldUses.insert current line
    unless line.startsWith "<!-- " && line.endsWith " -->" do continue
    if let [name, lean, words] := ((line.drop 5).dropEnd 4).toString.splitOn " | " then
      old := old.insert name (lean, words)
      current := name
  let mut report : Array String := #[]
  let mut present : Std.HashSet String := {}
  for e in entries do
    present := present.insert e.name
    match old[e.name]? with
    | none =>
      report := report.push s!"new: {e.name}{if e.words.isEmpty then " (no docstring)" else ""}"
    | some (lean, words) =>
      unless oldUses.getD e.name "" == e.uses do
        report := report.push s!"the proof uses other results: {e.name}"
      match lean == toString e.leanHash, words == toString e.words.hash with
      | true, true => continue
      | false, true => report := report.push s!"Lean changed, words did not: {e.name}"
      | true, false => report := report.push s!"words changed, Lean did not: {e.name}"
      | false, false => report := report.push s!"both changed: {e.name}"
  for (name, _) in old.toArray.qsort (·.1 < ·.1) do
    unless present.contains name do report := report.push s!"removed: {name}"
  unless report.isEmpty do throwError ("\n".intercalate report.toList)
  let silent := (entries.filter (·.words.isEmpty)).size
  let note := if silent == 0 then "" else s!", {silent} of them without a docstring"
  logInfo m!"{entries.size} statements match {record}{note}"

end Statements
