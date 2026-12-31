import Jumufraktiv
import Lean.Elab.Command
import Lean.Util.CollectAxioms

/-!
Checks what the library rests on. Run it from the folder that holds the lakefile:

    lake lean Audit.lean

It fails if a source file is not a loaded module of the libraries in `roots`, if anything rests on
an axiom beyond the standard three, or if no theorem was found. The search reads every statement and
every proof, those of Mathlib included, so it finds a `sorry` at any depth. After a failure it
names the declarations of the library where the axiom enters and the results that depend on them.

Every `.lean` file below this folder counts as a source file. Files whose names start with
`Scratch` are left out, and the message names them.

The count is the number of theorems that somebody wrote. Lean's own number is higher, because it
generates theorems for structures and definitions.
-/

open Lean Elab Command

namespace Audit

def roots : List Name := [`Jumufraktiv]
def allowed : List Name := [``propext, ``Classical.choice, ``Quot.sound]

/-- The number of constants that `start` uses, directly or not, and the axioms among them. -/
def closure (env : Environment) (start : Array Name) : Nat × Array Name := Id.run do
  let mut seen : Std.HashSet Name := {}
  let mut todo := start
  let mut axioms : Array Name := #[]
  while !todo.isEmpty do
    let name := todo.back!
    todo := todo.pop
    if seen.contains name then continue
    seen := seen.insert name
    let some info := env.find? name | axioms := axioms.push (`missing ++ name)
    if info matches .axiomInfo _ then axioms := axioms.push name
    let mut next := info.type.getUsedConstants
    if let some value := info.value? (allowOpaque := true) then
      next := next ++ value.getUsedConstants
    if let .inductInfo i := info then next := next ++ i.ctors
    todo := todo ++ next.filter (!seen.contains ·)
  return (seen.size, axioms)

/-- The module of the library that a file at this path stands for, below any source folder. -/
def moduleAt (loaded : Std.HashSet Name) (path : List String) : Option Name :=
  (List.range path.length).map (fun i => (path.drop i).foldl (init := Name.anonymous) Name.str)
    |>.find? loaded.contains

/-- Whether somebody wrote this theorem. Instances and generated theorems do not count. -/
def isWritten (env : Environment) (name : Name) : CommandElabM Bool := do
  unless env.find? name matches some (.thmInfo _) do return false
  if (privateToUserName name).isInternalDetail || env.isProjectionFn name then return false
  if ← liftCoreM (Meta.isInstance name) then return false
  let some r ← findDeclarationRanges? name | return false
  return r.range.pos != r.selectionRange.pos || r.range.endPos != r.selectionRange.endPos

run_cmd do
  let env ← getEnv
  let loaded := Std.HashSet.ofArray <|
    env.header.moduleNames.filter fun m => roots.any (·.isPrefixOf m)
  let mut files : Std.HashMap Name String := {}
  let mut scratch : Array String := #[]
  let visible (p : System.FilePath) := return !(p.fileName.getD "").startsWith "."
  for file in ← System.FilePath.walkDir "." visible do
    unless file.extension == some "lean" do continue
    let path := (file.withExtension "").components.filter (· != ".")
    if path matches ["lakefile"] | ["Audit"] | ["Statements"] then continue
    if (path.getLast?.getD "").startsWith "Scratch" then
      scratch := scratch.push file.toString
      continue
    let some module := moduleAt loaded path
      | throwError "{file} is not imported from {roots}. Import it there, or import its library \
          above and add it to `roots`"
    if let some other := files[module]? then
      throwError "{file} and {other} both stand for the module {module}"
    files := files.insert module file.toString
  let mut own : Array Name := #[]
  let mut modules : Nat := 0
  let mut theorems : Nat := 0
  for (module, data) in env.header.moduleNames.zip env.header.moduleData do
    unless roots.any (·.isPrefixOf module) do continue
    modules := modules + 1
    -- unsafe code cannot enter a proof
    own := own ++ data.constNames.filter fun n => !(env.find? n).any (·.isUnsafe)
    for name in data.constNames do
      if ← isWritten env name then theorems := theorems + 1
  if theorems == 0 then throwError "no theorem was found under {roots}"
  let (used, axioms) := closure env own
  if axioms.all allowed.contains then
    let left := if scratch.isEmpty then "" else s!". Not audited: {", ".intercalate scratch.toList}"
    logInfo m!"audited {theorems} theorems in {modules} modules and the {used} constants \
      that they use: standard axioms only{left}"
    return
  let mut sources : Array MessageData := #[]
  let mut affected : Array Name := #[]
  for name in own do
    let some info := env.find? name | continue
    let extra := (← liftCoreM (collectAxioms name)).filter (!allowed.contains ·)
    if extra.isEmpty then continue
    if extra.contains name || info.getUsedConstantsAsSet.toList.any extra.contains then
      sources := sources.push m!"{privateToUserName name} uses {extra}"
    else unless (privateToUserName name).isInternalDetail do
      affected := affected.push (privateToUserName name)
  throwError "{MessageData.joinSep sources.toList "\n"}\nresults that depend on them: \
    {affected}\naxioms found: {axioms.filter (!allowed.contains ·)}"

end Audit
