# Extraction interface and source evidence

The original datasets evaluate raw spans stated in the current message. Their technical notes also describe a broader reader. Our benchmark preserves the supplied request mask including structured and parser-associated fields. It does not construct the mask, simulate a parser, merge signals, or assume previous extraction succeeded.

## Evidence boundaries

| Local source | Confirmed information | Open question |
|---|---|---|
| `data/slot_eval/personal/README.md` lines 38–48, 57–84, 93–102, 108–129 | Names the extraction job, type and intent packs, and slot output. Input headers supply a type and required flag, sometimes notes and choices. Personal records can reopen earlier values. Labels may be shared by type. | Exact runtime request keys, per-role wording and label collisions. |
| `data/slot_eval/site/README.md` lines 57–66, 73–87, 119–135, 187–191 | Sites lists `text` and `slots[{name,label,question,shape}]`, references intent-declared fields and names `SlotExtractions`. It distinguishes GLiNER labels, THX-01 questions, hints and validators. Its described reader operates on the current message. | Wire type of shape, output representation, supported backends, and actual request mask. |
| `Fake_Questions.html`, original task headers and the local business mapping | Scenario and task evidence. The document contains examples and drafts. 80 development messages overlap a previously identified source. | Provenance, representativeness and independence beyond those matches. |
| [Local model contract](../models/base.py) and [evaluator](../evaluation/evaluator.py) | All four constructor fields are required. History can be empty. Only requested current spans are returned. | A benchmark contract alone cannot verify a remote service. |

The 33 task headers supply 145 definitions across 62 names and 29 semantic types. Names and type strings have complete coverage. Sites line 134 explicitly associates `Location` with two location types, covering six definitions (4.14%). Original question and wire-shape coverage are both zero. Resolved dates, coordinates, ranges and contacts illustrate downstream representations. The experimental single/list cue derives from type syntax. It has no verified wire equivalent. All 270 requests with fields need reconstructed metadata. The other three request no fields. Type strings are explicit model inputs only in the hybrid arm of the new comparison.

## Corrections to historical interpretations

The technical notes describe per-field precedence. Sites marks location, list of locations, city, distance and count as exact. A successful exact parser hit has final precedence in that description. Category and money figures are heuristic. Brand and criteria are marked without a parser. Other bindings require verification. These tags do not establish universal regular expressions, execution order, parallelism, routing values, field removal or successful resolution. The historical 144 Saudi errors grouped by possible responsibility include incorrect values and false positives. Even the narrower 54 exact-type errors and 17 intent-supported cases have no measured upstream recovery.

The two domains can use common research adapters. Production contract equality, universal fallback, the number of calls and deployment topology remain unverified. Treat the earlier business investigation and reconstruction material as historical evidence. Use the original documents as primary sources. No preceding component is supplied to this experiment.

## Engineering evidence still needed

Obtain revision-matched `slot_types.yaml` and `intents.yaml` for Personal and Sites, the extraction and output port definitions, and the reader-to-backend conversion. Verify language choices, history visibility, list handling, order, raw offsets, absence encoding and failure semantics with redacted traces. Keep original questions distinct from clarification prompts and analyst wording. No data or traces need to leave the private workspace.
