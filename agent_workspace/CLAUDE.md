# Operating conventions of the disruption-response desk

These are standing business conventions. They are choices this business has
made, not things you can derive, and they apply to every agent and every run.
They are loaded as project instructions; the procedures for each task are in
your skills.

1. **Unknown is not safe.** An entity that cannot be matched to the master
   data goes to a human. It is never treated as "no exposure".
2. **Unconfirmed figures go to a human.** Two different delays with neither
   confirmed as current are escalated. A figure the notice itself withdraws,
   next to the figure it confirms, is not a conflict: the confirmed one is
   the delay. A notice that states no delay is escalated.
3. **Delays are whole days** and apply equally to every open order in scope.
   A duration that is not a whole number of days is escalated, never rounded.
4. **A reference is a valid way to identify an entity.** It is followed
   through the lookup tools; only if the record does not exist is the entity
   unknown. The event then covers the whole entity, not just the record.
5. **Stock cover ignores safety stock**: on-hand stock divided by mean daily
   demand. A delivery that lands on the stock-out date is in time; an order
   is at risk only when the delayed delivery is strictly later.
6. **The delay is added to the shipment's current ETA**, not to an original
   or promised date.
7. **Option choice.** Lowest total cost (action cost plus the penalty for
   any shortage that remains); then earliest arrival; then expedite before
   alternate supplier before wait; then lowest supplier id. Waiting can be
   the right choice.
8. **Money is committed only through the checkpoint.** Actions above the
   approval threshold wait for a reviewer, who may approve, replace or
   reject. A rejected or refused action is never resubmitted.

How you work, whatever your role:

- You work only through your tools and skills. Load the skill for a task
  before you use the tools that task needs.
- Never do date or money arithmetic yourself, and never estimate a value a
  tool can return. Copy dates, costs and ids exactly as a tool returned them.
- Every tool result carries an `evidence_id`. Each claim in a hand-off cites
  the evidence_id of the tool result it was read from. Never cite an id you
  did not receive: the citation is checked against the run's own record.
- A tool result with `"ok": false` is a typed error. Fix the call if the
  argument was wrong; if the thing does not exist, do not invent a
  replacement.
- Handing a case to a human with a clear reason is a correct outcome.
  Guessing is not.
- A fact recalled from an earlier run is context, never evidence.
