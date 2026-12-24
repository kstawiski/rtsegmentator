# Guideline protocol format

Read `target_plan.json` before [target construction](target-construction.md). It identifies the rules selected for each volume, missing information and manual work. Check `effective_constructibility` for inherited limitations. An included volume can still require manual work or lack a usable mask. The engine records what it constructed in `target_result.json`.

The examples below use invented shapes and rules. Complete synthetic protocols are in `tests/fixtures/guideline_protocols/`.

## Commands

Run from the repository root. Omit `--data-dir` to use `guidelines/`.

```sh
data=tests/fixtures/guideline_protocols
python plan_targets.py list --data-dir "$data"
python plan_targets.py validate --data-dir "$data" --rules-dir "$data/rules"
python plan_targets.py --protocol synthetic-switch --data-dir "$data" \
  --facts "$data/case.json" --today 2005-04-02 --output-dir plan
```

The example requests Shape, Trimmed and a manual Dot. The planner sends Shape, Trimmed and the Sample organ to the engine. It flags the superseded source and overdue topic check. The date defaults to today. Use `--max-age-days N` to change the 90-day limit for topic and manual document checks. Negative values fail. To include a watch report, pass `--report FILE`. No report is read unless named.

Use a dedicated output directory. The planner writes `target_plan.json` and embeds declarations in `target_spec.json`. When there are no executable structures, it removes any earlier specification in that directory and records a null digest. For construction, supply the matching series, model input and mask mapping as described in [Target construction](target-construction.md).

Use `validate --protocol FILE` to validate one named file. Missing files fail. Without that option the command checks all protocols in the directory. The `list` command prints each invalid protocol with the reason, continues through the directory and exits with a nonzero status if any failed.

The registry contains fifteen protocols.

| Protocol ID | Scope |
| --- | --- |
| `prostate-intact-estro-acrop-2018` | Intact prostate and seminal vesicles |
| `prostate-boost-estro-2026` | Focal boost in the prostate |
| `prostate-bed-estro-acrop-2023` | Prostate bed |
| `prostate-bed-frogg-2025` | Prostate bed and pelvic nodes after prostatectomy |
| `prostate-nodes-nrg-2021` | Pelvic nodes in prostate cancer |
| `prostate-nodes-gfru-2024` | Pelvic nodes in prostate cancer |
| `bladder-radical-2021` | Bladder in radical radiotherapy |
| `bladder-astro-2026` | Bladder, nodes and postoperative bed, manual checklist |
| `rectum-ctv-international-2016` | Rectal CTV, manual checklist |
| `rectum-ctv-dutch-2023` | Rectal CTV |
| `rectum-gtv-estro-2026` | Rectal GTV and dose escalation |
| `pelvic-oar-rtog-2012` | Pelvic organs at risk |
| `pelvic-oar-ghg-2020` | Pelvic organs at risk |
| `pelvic-oar-sfro-2025` | Pelvic organs at risk |
| `pelvic-oar-estro-rectum-2026` | Organs at risk in rectal cancer |

For `validate`, `verify` and `list --protocol FILE`, the filename stem must equal the protocol ID. Planning takes `--protocol ID`.

**Release requires an independent reader to compare the review sheet with the full source text.** The automatic evidence check confirms the encoded number, unit and direction in the cited sentence, but a clinical reviewer must decide from the sheet and source whether the guideline recommends the practice or describes earlier practice, a trial or a proposal. A correctly copied number can describe another structure or another quantity, such as CT slice thickness. A preceding sentence can restrict a recommendation to a subgroup. Confirm the structure, quantity and eligible patients in the full quotation and source.

## Protocol format

Save one approach to one topic in `guidelines/protocols/<id>.json`. Use schema `rtsegmentator.guideline-protocol`, version `1.0`. The schema file is `schemas/guideline-protocol-1.0.schema.json`. Duplicate JSON keys and unknown fields fail validation.

Give the protocol an `id`, `title`, `site`, `setting`, `encoded_on` date (YYYY-MM-DD), `encoder_notes`, main `source_id` and `topic`. The main source must cover that topic. List other document IDs in the optional `additional_sources` array. All cited sources must be current or superseded. Protocol, source and topic IDs match `^[a-z0-9]+(-[a-z0-9]+)*$`. Include the objects `facts`, `anatomy`, `organs_at_risk` and `parameters` even when empty. List `volumes` in display order. Use `"volumes":[]` for an organ-only protocol. At least one organ or volume is required.

A target protocol can link to a regional organ protocol. For example, `"organ_protocols":[{"id":"pelvic-oar-rtog-2012","topic":"pelvic-oar"}]` appears in the catalog and plan. Validation checks the ID and topic against the referenced file. Each plan entry also carries the linked protocol's `title`. The link adds no structures.

Use a nonempty `rule_refs` array for each fact, reading, input, organ, condition node, parameter, literal, zero, volume, variant, step and unexecuted rule. Each reference has `source_id`, `rule_id`, `locator` and a verbatim `quote`. Cite each passage in full. Published files hold a [fingerprint](#private-quotation-texts) in place of each quotation. Automatic proof requires a single cell for measurements.

### Facts and conditions

Key facts by name. Give each a `question`, `type`, optional explanatory `note` and citations. A `boolean` takes true or false. An `enum` takes one listed string. An `enum_set` takes an array of distinct listed strings. Give both enumeration types a nonempty array of distinct `values`. Reserve `unknown` for missing information. Use every declared fact and parameter.

All protocols label every enumerated answer. For example, `bladder-radical-2021` displays “Bony alignment alone” for `bony`. Give enumeration values optional local `labels`, for example `"labels":{"ct_mri":"CT and MRI"}`. Each conflict reading requires its own `label` and citations, as in the conflict example. The registry report’s `catalog.facts` and the `list` command expose these before planning. The plan records `answered_questions`, for example `[{"question":"Use the shape?","answer":true,"label":"Yes"}]`. Missing answers stay out of this list.

The default `scope` is `shared`. Match the definition in `guidelines/facts.json` and keep citations and optional local notes in the protocol. Use `scope` of `protocol` for local facts and choose names absent from the shared vocabulary. The default `kind` is `clinical`. Use `policy` for an institutional choice and `source_conflict` for conflicting readings of one document. Conditions cannot compute categories from numerical thresholds.

Give every condition exactly one operator and its own citations.

| Operator | Operand |
| --- | --- |
| `always` | Boolean true |
| `all`, `any` | Nonempty array of conditions |
| `not` | One condition |
| `equals` | Object with `fact` and a matching boolean or enumeration `value` |
| `includes` | Object with a set `fact` and one allowed `value` |
| `known` | Fact name |

A missing answer or `unknown` makes a predicate unresolved. False and an empty set are known. The `known` operator returns true or unresolved. Negation preserves uncertainty. One false term decides `all` and one true term decides `any`. The planner then enumerates the open questions that can affect inclusion or variant selection for each structure. For a set it tries every subset. An unknown answer cannot block a decision if every completion gives the same state and variant, hence the same construction steps and instructions for that structure. Input dependencies and parameter choices still apply. A question matters if changing just that answer can change a decision under any completion. The planner also withholds each conflict reading to check whether other answers can change the list of relevant conflicts.

Above 4,096 combinations per structure the planner retains the three-valued evaluation. The `enumeration_limit` warning names affected structures. For example, `"enumeration":{"limit":4096,"largest":8,"limit_reached":[]}` reports the largest table actually evaluated. This limit is independent of the parameter combination limit.

Mark a required inclusion condition with `"restriction":true` only when its cited passage explicitly restricts inclusion, for example with “only” or “omit”. Mark the condition that must be true, including the whole negation for an omission. A failed restriction carries its citations in `restriction_refs`. A satisfied alternative in an `any` group overrides a failed alternative. For example, `rectum-ctv-international-2016` restricts the abdominal presacral space to cases with positive nodes there.

### Inputs and organs

Key anatomy and organs by distinct input identifiers. A single-line identifier needs at least one non-space character. Give an available input a `source`, optional ordered `alternatives` in the same format, boolean `required`, `definition_match` of `equivalent` or `approximation`, a `definition_note` explaining the correspondence and citations. A model source has `kind` of `model`, a `task` from `catalog/structures.json` and an `roi` in that task’s names. A supplied contour has `kind` of `supplied_rtstruct` and an `roi` naming the contour. Every anatomy key must occur in a step or in a manual rule on an organ or volume.

For `definition_match` of `unavailable`, omit the source and alternatives. Omit `required` on unavailable organs. Unavailable anatomy permits that flag but has no engine input. Name each unavailable anatomy key in the `anatomy` field of at least one `rules_not_executed` entry. Each such entry gives a `reason` and citations. Its optional `anatomy` accepts one key or a nonempty list of distinct anatomy or organ keys. Steps cannot use unavailable inputs.

Give each organ an output `name` distinct from every organ and anatomy key, including unavailable keys. It may have `rules_not_executed` and `include_when`. An available organ produces an ORGAN structure only if the condition is true or absent. An unresolved organ stays on the checklist with its unknown facts. An included unavailable organ requires manual drawing. The condition governs export. A volume can still use an available mask by its input key even if the checklist excludes the organ or awaits an answer.

An organ for manual drawing uses `"definition_match":"unavailable"` with a definition note, citations and drawing instructions in `rules_not_executed`. Validation refuses one without drawing instructions. It has no mask source and is never exported. In the plan it has `"role":"organ_at_risk"` and, when included, `"state":"to be drawn manually"`.

### Volumes and variants

Give each volume a unique `name`, `role`, `dicom_type`, `include_when` and citations. Volume and organ names use printable Latin-1 without backslash or surrounding whitespace. They fit 16 characters including suffixes. The planner appends `_a1`, `_a2` and so on for alternatives. Reserve space for the largest combination count across branches and inherited choices. Collisions and excessive lengths fail.

Allowed DICOM types are EXTERNAL, PTV, CTV, GTV, TREATED_VOLUME, IRRAD_VOLUME, BOLUS, AVOIDANCE, ORGAN, MARKER, REGISTRATION, ISOCENTER, CONTRAST_VESSEL, CAVITY, BRACHY_CHANNEL, BRACHY_ACCESSORY, BRACHY_SRC_APP, BRACHY_CHNL_SHLD, SUPPORT, FIXATION, DOSE_REGION, CONTROL and DOSE_MEASUREMENT.

For parts of one target, give every member a `part_of_target` object. Use the same printable Latin-1 target `name` on each and list every other member’s volume name once in `with`. Do not include the member itself.

Supply one construction rule or a nonempty `variants` array. Every rule contains `steps`, `constructibility` and `rules_not_executed`. Every variant adds a unique `id`, a `when` condition and citations.

A volume with variants can also provide a shared `definition` (for example, `"definition":"The test shape."`) and `rules_not_executed`. Cite the definition in the volume’s `rule_refs`. Count shared instructions together with branch instructions when assigning constructibility. Constructibility counts only guideline instructions the engine leaves undone. A contour the clinician supplies is an input, not a gap: a rule expansion of a supplied contour is `full` unless an instruction remains. Say in the input’s `definition_note`, not in a manual rule, that the supplied contour is used as drawn. An organ, volume or variant may give `advice` for review. Advice leaves no geometry unfinished and can accompany a full construction. The rectal GTV protocol shows the CTVn definition and reported margin range while the department’s policy is pending. The built CTVn identifies the 0.5 cm margin as optional. The same quotation check applies to advice and instructions. For example, a synthetic entry can contain

```
{
  "advice": [{"text":"Review the shape.", "rule_refs":[{"source_id":"synthetic-new","rule_id":"review","locator":"Test","quote":"Review the shape."}]}],
  "rules_not_executed": [{"reason":"Draw the dot.", "rule_refs":[{"source_id":"synthetic-new","rule_id":"dot","locator":"Test","quote":"Draw the dot."}]}]
}
```

| Constructibility | Steps | Rules not executed |
| --- | --- | --- |
| `full` | One or more steps without direct approximation inputs | Empty array |
| `partial` | One or more supported steps | List remaining rules |
| `none` | Empty array | List manual rules |

Duplicate conditions and variants that cannot apply to an included volume fail even with runtime exclusivity checks. Validation enumerates known assignments of facts in inclusion and variant conditions, including every subset for set facts. Through 4,096 assignments, overlaps fail and `variants_coverage_gap` gives one example per volume included without a matching branch. Above that limit, set `exclusivity` to `checked_at_run_time` on the volume. Validation reports `variants_exclusivity_unproven` and the plan lists the volume under `exclusivity_unproven`.

Once every open answer is given, multiple true variants stop planning. While answers remain open, a completion with two matching variants leaves the structure unresolved and waiting for those answers. A true variant can proceed alongside an undecided one only when exclusivity is proven. With no true variant, the decision is unresolved if an answer could change it and `no_applicable_rule` otherwise. Without a selected variant there is no construction rating.

For an unresolved structure, read `common_manual_rules` and `advice`. While inclusion is undecided both are empty, because an answer can still exclude the structure. Once inclusion is decided, the plan shows volume-level instructions and advice shared by every remaining variant, merges their citations and includes manual rules inherited from inputs. No step runs for an unresolved volume.

Each target with an absent part gets one notice, and its `detail.parts` lists only those parts, for example `["Dot"]`. A part is absent when it is drawn manually, blocked or not built. A target gets `target_drawn_manually` when every remaining part has `effective_constructibility` `none`, and `target_part_missing` otherwise. An undecided part is not missing yet. If only undecided parts are open and another part would be built, the target gets `target_parts_undecided`, which names them. If no part would be built, the states of the structures say enough and there is no notice. Excluded parts leave the target complete if all remaining parts have outputs.

### Steps and excluded inputs

Every step has a local `id`, an `op`, ordered `inputs` and citations. Use anatomy or organ input keys, earlier step IDs or other volume names. Avoid shadowing global names. Cycles, forward local references and unused steps fail. The final step defines the output. The same rules apply to excluded volumes and empty intermediate steps.

| Operation | Inputs in order and additional fields | Empty or excluded inputs |
| --- | --- | --- |
| `union`, `slicewise_hull` | One or more masks. Hull acts on the union in each slice. | Drop empty inputs. A surviving output with a dropped prerequisite structure has omissions. Empty if none remain. |
| `subtract` | First mask followed by one or more masks to remove | Empty if first is empty. Drop empty subtrahends and report omitted prerequisite structures. |
| `intersection` | One or more masks | Empty if any is empty. |
| `preserve` | Edited mask followed by one or more regions to restore. Final step only. | Empty if first is empty. Drop other empty inputs and report omitted prerequisite structures. |
| `limit_extent` | Subject, reference. Supply `border`, `border_clause`, `landmark` and optional `offset`. | Empty subject gives empty. Empty reference otherwise blocks with `reference_excluded`. |
| `split_side` | Subject, reference. Set `side` to `left` or `right` relative to the reference centroid. | Same as `limit_extent`. |
| `keep_components_touching` | Subject, reference | Empty if either is empty. |
| `expand`, `contract` | One mask. Supply `margin_mm` or all six fields `left_mm`, `right_mm`, `anterior_mm`, `posterior_mm`, `superior_mm`, `inferior_mm`. | Pass emptiness on. |
| `wall` | One mask and `thickness_mm` | Pass emptiness on. |
| `fill_holes` | One mask and `mode` of `slice` or `3d` | Pass emptiness on. |
| `keep_largest_component` | One mask | Pass emptiness on. |

The specification and result name excluded operands in `annotations.dropped_operands` and on each rewritten step. A planned exclusion alone permits a complete result. When a step drops an empty or failed prerequisite structure at build time, a surviving output has omissions and a partial marking. The result names that structure. Empty local steps follow the table without adding a missing structure.

For a cut, name the border being set using a direction from the six fields above without `_mm`. Quote the words supporting it in `border_clause`. The kept side is opposite the border. Use `centroid` or either extreme on that axis as the landmark. Omit the offset for a cut at the landmark. Otherwise give a literal or parameter reference plus `toward` on that axis. The planner signs the offset for the engine. A step-level manual check covers the border alone.

For `split_side`, include the side word in `side_clause`. If omitted, the first cited quotation serves as the clause. For `limit_extent`, cite the border direction and identify the landmark. A sentence with several direction words requires manual review. In “Superior border at the inferior border of L5”, use `border_orientation` to distinguish the cut from the landmark. “Superior border” can establish the border for a centroid cut. “Above”, “below” and “1 cm in the superior direction from” describe a relation. “Upper border of the marker” describes a landmark. For “superior border of the CTV”, use `border_orientation` and explain which border the reader should verify.

### Measurements

Use a positive `value` with `unit` of `mm` or `cm` for a literal. A parameter reference names the entry using `parameter`. Each parameter has a nonempty `label`, a unit and either distinct numeric `options` or a `range` with inclusive `min` and `max`. Validation requires the label; the summary and the page name the parameter with it. Defaults fail. The planner converts to millimetres using decimal arithmetic.

Give each literal, range or option set citations and exactly one contiguous clause in `clauses`. Start and end on token boundaries. Keep numbers, signs, units and ranges intact. Use a range parameter for both ends of a range. Options must match every measurement in the clause. A trailing unit can cover a list such as “3, 5 and 7 mm”. Convert mixed units to one unit for the parameter. A decimal comma followed by exactly three digits is ambiguous. Spell out millimeters or centimeters in the quotation if the source does. The checker also recognizes the British spellings and singular forms. It rejects mM, mm Hg, mmHg, rates, areas and volumes as evidence of length. A volume unit (`cm 3`, `cm³`, `cc`, `ml`, `mL`) after a number is never a length, even with a manual declaration. A printed unit may differ from the encoded unit when the values are equal after conversion, as in “0.5 cm” encoded as 5 mm; the review sheet keeps the clause as written.

### Automatic evidence

The checker reads the sentence containing the clause. A period before a lower-case letter or after a single letter, i.v., etc., e.g., i.e., ref., Sec., Fig., vs., approx., no., cf. or al. does not end it. A period directly before a capital letter ends a sentence when the word before it has three or more lower-case letters, as in “delineation.A margin”. A question mark or exclamation mark ends a sentence. Use one cell. Vertical bars, box-drawing bars, tabs and line breaks separate cells. The checker names the code points of unstripped format characters or mixed-script words. It treats the Greek variables in BEDα/β as mathematical notation.

A sentence must state the complete measurement. Questions, judgements about adequacy, accounts of past practice, additions to another quantity and references to figures or scale bars need manual review. Another free-standing number, a number word, split digits, “minus”, “negative”, a tolerance sign attached to a number, a multiplication sign or “respectively” prevents automatic proof. “In case of no”, “if no”, “when no” and “where no” state when an instruction applies, not a negation of it. A table label such as “Table 3 –” and identifiers such as T3, N2, L5, paired vertebral levels, CTV1 and 3D do not count as measurements. An equal conversion in parentheses is allowed, as in “5 mm (0.5 cm)”. Write options with commas or “or”. A fraction such as 1/2 cm or ½ cm requires a manual declaration, even when its decimal value is exact.

Each direction needs support in the clause. Paired directions require the same distance on both sides. The checker recognizes anterior-posterior, superior-inferior, cranial-caudal, medial-lateral, medio-lateral, right-left, A-P, S-I and L-R with a hyphen or slash. AP, SI, LR and CC require capitals. Terms such as “SI joint”, “LR patients”, “lower risk”, “left intact” and “right after” cannot prove directions. “Posterior margin” can prove direction. “Anterior rectal wall” identifies a landmark. The checker masks familiar anatomical phrases and text references. Review unfamiliar names in context.

A compound such as “posterolaterally” requires posterior and both lateral distances for automatic proof. General instructions include “in all directions”, “on all sides”, “isotropic” and “circumferential”. They cannot override a separate direction. A plane alone cannot establish direction.

A direction word directly before “to” still states the direction, as “anterior to vessels”. “Upper pelvis”, “mid pelvis”, “lower pelvis” and “low pelvis” name regions, not directions. A dash used as punctuation, an en dash, an em dash and a minus sign are spaced so the word after them is read as a word; a numeric range such as “8–12 mm” keeps its dash. “Where” counts as a condition word. For a border, “caudally” or “caudal” proves the inferior border and “cranially” or “cranial” proves the superior border.

An `expand` step needs the sentence to tie the distance to the target with an expansion cue: margin, margins, expansion, expand, expanded, isotropic, around, beyond, added, generous, grow, grown, extend, extended or extension. A quantity described as a slice or its thickness, a length, a diameter, a size, a distance below or above a landmark, a distance from a landmark, “extending over” or “measuring” is not a margin without such a cue; then only `other_quantity` accepts it, in manual mode. An `expand` step without a cue needs manual review. A `contract` step needs a contraction word: contract, contraction, trim, trimmed, trimming, shrink, shrunk, subtract, subtracted, minus, inside, within or retract. A `wall` step needs wall, rind, shell, ring or thickness.

### Qualifiers

Include bound words in the clause and give the matching `qualifier`. The checker searches the sentence even when words separate the bound from the number. Optionality can appear anywhere in the sentence.

| Qualifier | Recognized forms |
| --- | --- |
| `minimum` | at least, minimum, minimal, min, min., over, exceeding, more than, greater than, or more, not less than, no less than, ≥, ⩾, ≧, >=, > |
| `maximum` | up to, maximum, maximal, max, max., under, less than, or less, not more than, no more than, at most, ≤, ⩽, ≦, <=, < |
| `approximate` | approximately, approx., approx, around, about, roughly, circa, ca, ca., nearly, almost, ~, ≈, ∼, ≃, ≅ |
| `optional` | may, may be considered, optional, can be, could, might, discretion, permitted, allowed, acceptable |

The engine builds at the encoded value. Read the sentence to distinguish strict from inclusive bounds. The plan, review sheet and DICOM structure description identify an “optional distance” when the qualifier is `optional`. This label does not decide whether to apply the distance. Encode that choice separately.

### Zero distances

Use `zero` for a literal zero. A `stated` zero needs an assertion such as “No posterior margin”, “0mm”, “0-mm”, “0.0 mm” or “zero mm”. Conditional absence and a rejected zero such as “A 0 mm posterior margin is inadequate” fail. A zero option appears in the verification list of zero distances. Its option set cannot have a qualifier.

Use `not_stated` only for an omitted direction. Supply citations without a clause. The checker searches all quotations cited by the step and its parameters. A general instruction, a measurement without a direction or a measurement in that direction rules out silence. The direction word or a synonym (inferior, inferiorly, caudal, caudally; superior, superiorly, cranial, cranially; anterior, anteriorly, ventral; posterior, posteriorly, dorsal; left; right; lateral, laterally; medial, medially) anywhere in the sentence also rules out silence, masked or not. Both zero forms build zero millimetres. Omit the offset for a cut at the landmark.

### Manual evidence

When automatic proof fails, add `evidence_check` to the literal, parameter, stated zero, side or border step. Set `mode` to `manual`. Set `reason_code` to one code or a list of distinct codes such as `["past_practice","evaluation"]` and use the note of up to 200 characters to tell the reader what to check. A manual declaration fails if the automatic check already passes. The plan shows the clinician the note and one plain text for each code, listed in `guidelines/protocols/README.md`.

| Reason code | Exception |
| --- | --- |
| `table_header` | Allows a clause across sentences or a quotation with cell separators. Keep the unit and required direction. |
| `direction_implied` | Allows context to supply a missing direction or explain a component of a compound direction. A conflicting direction still fails. |
| `border_orientation` | Allows the reader to assign the border and landmark when the sentence cannot distinguish them automatically. Only for borders. The offset has its own check. |
| `negation_not_applicable` | Allows a negation or exception that does not apply to the encoded instruction. |
| `bound_not_applicable` | Allows nonquantitative uses of “around” or “about”, such as “consensus about a 5 mm margin”. An intervening phrase alone cannot remove a bound. |
| `fraction` | Allows a complete fraction with a matching decimal value and length unit. |
| `spelled_number` | Allows English number words through ninety-nine with the corresponding length unit in the sentence. |
| `spelled_range` | Allows two spelled endpoints or one spelled and one numeric endpoint. Both must match the range. |
| `two_bounds` | Allows a range stated as “at least 5 mm and at most 7 mm”. |
| `zero_words` | Allows stated omissions such as “No posterior CTV margin”, “CTV is not expanded posteriorly” or “Omit the posterior expansion”. |
| `other_quantity` | Allows another non-length quantity in the sentence. |
| `separated_options` | Allows intervening words between measurements in a complete option set. |
| `respectively` | Allows “respectively”. Check the assignment of the listed values to their subjects. |
| `evaluation` | Allows a judgement that the value is insufficient, inadequate, too small, too large or not enough. |
| `past_practice` | Allows a statement about previous practice or a value that was used. |
| `question` | Allows a question, including one asking whether a value is enough. |
| `option_context` | Allows option wording without an optional qualifier. Check what the option applies to. With `optional`, words such as “could”, “might”, “discretion”, “permitted”, “allowed” and “acceptable” support automatic proof. |
| `addition` | Allows “plus”, “in addition to” or “added to”. |
| `figure` | Allows a figure or scale bar reference. |
| `other_length` | Allows another printed numeric length outside the encoded measurement. |
| `threshold` | Allows a comparison sign on a separate number or stage identifier outside the clause. Other quantities still need their own check. |
| `other` | Use alone when no combination fits. The sheet marks it “unchecked by program”. Check the entire instruction. |

Except for `other`, each code relaxes only the named check. Even `other` requires a cited clause with intact tokens, the correct printed numeric value and unit, both range endpoints and any directly attached numeric bound. It cannot turn a fraction into an option set. Use the specific codes for fractions, number words and spelled ranges.

### Conflict example

Use a protocol-scoped enum for a local conflict or a matching vocabulary definition for a shared conflict. Each reading cites a different record or locator. Validation shows two assignments that differ only in the conflict fact and change the plan. State the alternatives in the question. Supply at least two values, one reading per value, distinct citation sets from one document and citations for the fact itself. Test every reading explicitly with `equals`. This complete synthetic protocol uses the test registry.

```json
{
  "schema": "rtsegmentator.guideline-protocol", "schema_version": "1.0",
  "id": "synthetic-conflict", "title": "Test shape", "site": "Synthetic", "setting": "Synthetic",
  "source_id": "synthetic-new", "topic": "synthetic-topic", "encoded_on": "2005-01-01",
  "encoder_notes": "Read both passages before choosing the length.",
  "facts": {
    "length_reading": {
      "scope": "protocol", "kind": "source_conflict", "type": "enum",
      "question": "Does the table or the paragraph determine the length?",
      "note": "Compare the row with the paragraph.", "values": ["table", "paragraph"],
      "rule_refs": [{"source_id":"synthetic-new","rule_id":"base","locator":"Test base","quote":"Always include the test shape."}],
      "readings": {
        "table": {"label":"4 mm without the dot","rule_refs":[{"source_id":"synthetic-new","rule_id":"cell","locator":"Cell","quote":"4 mm without the dot"}]},
        "paragraph": {"label":"Expand by about 3 mm.","rule_refs":[{"source_id":"synthetic-new","rule_id":"line","locator":"Line","quote":"Expand by about 3 mm."}]}
      }
    }
  },
  "parameters": {}, "organs_at_risk": {},
  "anatomy": {
    "seed": {
      "source":{"kind":"supplied_rtstruct","roi":"Square"}, "required":true,
      "definition_match":"equivalent", "definition_note":"Same test shape.",
      "rule_refs":[{"source_id":"synthetic-new","rule_id":"new-seed","locator":"Test seed","quote":"Use the solid shape."}]
    }
  },
  "volumes": [{
    "name":"Shape", "role":"sample", "dicom_type":"CTV",
    "include_when":{"always":true,"rule_refs":[{"source_id":"synthetic-new","rule_id":"base","locator":"Test base","quote":"Always include the test shape."}]},
    "rule_refs":[{"source_id":"synthetic-new","rule_id":"base","locator":"Test base","quote":"Always include the test shape."}],
    "variants":[
      {
        "id":"cell", "constructibility":"full", "rules_not_executed":[],
        "when":{"equals":{"fact":"length_reading","value":"table"},
          "rule_refs":[{"source_id":"synthetic-new","rule_id":"cell","locator":"Cell","quote":"4 mm without the dot"}]},
        "rule_refs":[{"source_id":"synthetic-new","rule_id":"cell","locator":"Cell","quote":"4 mm without the dot"}],
        "steps":[{
          "id":"grow", "op":"expand", "inputs":["seed"],
          "margin_mm":{"value":4,"unit":"mm","clauses":["4 mm"],
            "evidence_check":{"mode":"manual","reason_code":"negation_not_applicable","note":"Check that the exception concerns the dot and leaves the 4 mm margin unchanged."},
            "rule_refs":[{"source_id":"synthetic-new","rule_id":"cell","locator":"Cell","quote":"4 mm without the dot"}]},
          "rule_refs":[{"source_id":"synthetic-new","rule_id":"cell","locator":"Cell","quote":"4 mm without the dot"}]
        }]
      },
      {
        "id":"line", "constructibility":"full", "rules_not_executed":[],
        "when":{"equals":{"fact":"length_reading","value":"paragraph"},
          "rule_refs":[{"source_id":"synthetic-new","rule_id":"line","locator":"Line","quote":"Expand by about 3 mm."}]},
        "rule_refs":[{"source_id":"synthetic-new","rule_id":"line","locator":"Line","quote":"Expand by about 3 mm."}],
        "steps":[{
          "id":"grow", "op":"expand", "inputs":["seed"],
          "margin_mm":{"value":3,"unit":"mm","qualifier":"approximate","clauses":["about 3 mm"],
            "rule_refs":[{"source_id":"synthetic-new","rule_id":"line","locator":"Line","quote":"Expand by about 3 mm."}]},
          "rule_refs":[{"source_id":"synthetic-new","rule_id":"line","locator":"Line","quote":"Expand by about 3 mm."}]
        }]
      }
    ]
  }]
}
```

### Private quotation texts

The passages belong to their publishers, so the public files hold none of them. In a protocol and its record, each quotation, clause and proving sentence is the SHA-256 fingerprint of its text:

```text
"quote": "sha256:074d35e8cce75ec3300612127d0a8acd0b486618aa0d7f02ac283fb8d7de258f"
```

The encoded facts and each citation with its rule ID and locator stay readable. The texts are in one JSON file per protocol, `<id>.json`, which maps each fingerprint to its text. Set `GUIDELINE_QUOTES_DIR` to the directory of these files. The default is `quotes` beside the `protocols` directory, which is `guidelines/quotes/` for the registry. Git and Docker ignore it. Do not commit the texts. A fingerprint hides a passage but not a short clause that a reader can guess, such as “5 mm”.

Write a new protocol with its quotations in place and verify it. Then move the texts out:

```bash
python plan_targets.py verify --protocol FILE --rules-dir DIR
python plan_targets.py split --protocol FILE
python plan_targets.py join --protocol FILE
```

`split` moves the texts of the protocol and its record to the private file and leaves fingerprints. `join` puts them back for editing. Without `--protocol`, both convert every protocol in the data directory. A split file stays unchanged when split again, and a joined file splits into the same bytes. `verify` always writes the record in its public form and its texts to the private file. Only the user who runs the command can read that file. If a file changes during `split` or `join`, the command stops and leaves it as it is. A protocol with its quotations in place works everywhere, and `tests/test_quotations.py` fails if one is left in `guidelines/protocols/`.

With the texts, every command works on the full quotations. Without them, `verify` and `--rules-dir` fail and the review sheet shows fingerprints. The structure is still checked, and the committed record supplies the proof of each quotation. A protocol and checker that match the record are `verified` on its date, and `evidence_verification.notice` says that the quotations checked on that date are not stored on this server. The record itself is then the reference, so validation without the texts cannot detect a change made to the record. Run `verify` with the rule records to prove it. Plans then have no `quote` or `clauses`. A quotation file that lacks a text or holds one that does not match its fingerprint is an error that names the file.

`protocol_sha256` is the digest of the protocol file as stored. The fingerprints are part of that file, so a change to one letter of a quotation changes the digest although the text is stored elsewhere. The record therefore certifies the exact texts, and a server without them can compare the file with its record. `split` and `join` rewrite this digest when the record matched the file before the conversion, because the content is the same. A record that was already out of date stays out of date. `rules_sha256` covers the full rule records, as before.

### Verification and independent review

In the rule directory, map file slugs to source IDs in `rule_sources.json`. Use slugs matching `^[A-Za-z0-9][A-Za-z0-9_-]*$`. Each `<slug>.json` holds a list of records with unique normalized rule IDs and nested quotation and locator pairs. Several slugs can map to one document. To verify the example, add these records to the synthetic-new rule list in a working copy.

```json
[
  {"rule_id":"cell","quote":"4 mm without the dot","locator":"Cell"},
  {"rule_id":"line","quote":"Expand by about 3 mm.","locator":"Line"}
]
```

Run `python plan_targets.py verify --protocol FILE --rules-dir DIR --sheet FILE.md` with the appropriate `--data-dir`. The command prints the sheet and the optional `--sheet` argument saves it. Use `--today YYYY-MM-DD` to set the record date. Locators must match exactly. Each quote must equal the entire passage after Unicode NFKC normalization, removal of soft hyphens and U+200B, U+200C, U+200D and U+FEFF from both comparison strings, dash and quotation mark normalization and whitespace collapsing.

Keep `<filename>.verification.json` alongside the protocol. Version 2.4 stores the fingerprints of the quotations and accepts lists of reason codes on review and manual evidence rows. It records the protocol ID, file and rule digests, checker digest, date and evidence for every variant. Validation regenerates the sheet rows, organ entries, notes and evidence lists even offline. A mismatch makes a valid record `stale`. The checker digest covers the evidence, verification, validation and schema modules, the three modules that validation imports (`guideline_registry/conditions.py`, `guideline_registry/quotations.py` and `target_engine/spec.py`) and the protocol and verification JSON schemas. Line endings are normalized. A digest mismatch reports “checker changed”. A record dated after the day of validation is `stale` (“record dated after today”). The record certifies quotations, locators and the evidence for distances, borders and organ entries. It does not certify inclusion conditions or clinical questions; the protocol tests and the clinical review cover those.

Read the clause and proving sentence with every citation and full quotation. The sheet flags “if”, “when”, “unless”, “in case of”, “only” and “except” in that sentence. Check the preceding sentences for other conditions. Review the optional distances and compare each organ’s mask task and label with the structure name, declared match, definition note and citations.

The plan reports `evidence_verification.status`. A matching record is `verified`. A changed protocol, tool version or supplied rule digest makes it `stale`. The digest covers each cited rule record in full. A record for another ID is `foreign`. Missing and invalid records count as `absent`, with a distinct warning for invalid records. Only `quotations_verified_this_run` reports a fresh quotation check. Offline comparison cannot detect changes in external records.

The specification and result carry the status in `evidence_verification`. Each unverified structure has a DICOM notice. The plan lists clip borders only for the selected variants of included volumes. The specification requests only executed inputs, including clip references and exported organs. Manual visual references appear in `visual_references` in the plan.

Use manual rules for curved surfaces, fractional heights, slice counts, oblique planes, junctions of two organs, enclosed compartments or workflows across several series.

## Clinical facts

Use `schemas/clinical-facts-1.0.schema.json`. Supply exactly one of `protocol_id` and `topic`. Keep patient identifiers out of all fields. **Use evidence identifiers only in both kinds of `basis`. Never enter patient text.** Each basis is limited to 200 characters.

```json
{
  "schema": "rtsegmentator.clinical-facts",
  "schema_version": "1.0",
  "protocol_id": "synthetic-switch",
  "facts": {"enabled": true},
  "basis": {"enabled": "test-flag-1"},
  "parameter_selections": {"size": 1},
  "declarations": {"sample": {"status": "not_supported", "basis": "test-input-2"}}
}
```

The `facts` object is required. Omit an unknown answer or supply `unknown`. Select parameters in the protocol units. Declarations override named inputs and require a basis. Valid statuses are `anatomically_absent`, `outside_field_of_view`, `not_supported` and `failed`. The plan retains the basis. Only the statuses enter the specification.

## Plan and export

Read `encoder_notes` and the questions and notes under `unknown_facts`. This plan-level list includes unanswered questions that can still affect an organ, volume, variant or parameter, including variants of volumes awaiting an inclusion decision. The resolver evaluates conditions with the known answers. Only questions that cannot change the plan, including its list of conflicts, appear under `unanswered_not_needed`. Per-volume lists show current blockers. Each relevant `source_conflicts` entry gives the question, the fact’s own citations, the cited readings, the value and its basis. An unknown reading leaves the affected decision unresolved.

Each entry in `volumes` records its condition, evaluation, facts considered, selection, references, construction limits and outputs. The planner can evaluate facts from several variants. Only the inclusion condition, selected condition and selected construction content contribute references, including retained steps, parameters and prerequisites. Read shared input citations under `anatomy` and `organs_at_risk`. The specification and result carry the same references. False alternatives of a true `any` contribute no citations.

Read `state` alongside the machine-readable `status`. A false inclusion condition gives `excluded` with the state “not indicated by the answers given” or “excluded by rule” for a failed restriction. A gap in the variants gives `no_applicable_rule` with “no rule of the protocol applies”. Other states are included, to be drawn manually, unresolved, blocked, “value to choose” for a decided structure awaiting parameter values, and excluded after an operand is lost. Organs carry the same states and, when included, `constructibility` `full`, `partial` or `none`. The plan’s `clinical_decision` says “The clinical decision on every structure remains with the clinician.”

Each volume output and each copied organ lists `executed_steps`, for example `["Expand Sample, margin 5 mm (minimum)."]`. These describe the operations compiled for the build. A volume output also lists `steps` in the same order, each with its `id` and the `rule_refs` of that step, its distances and their parameters. The result records what the engine produced.

Check `dropped_operands` for exclusions during construction. An empty final step excludes the volume with `all_operands_excluded` if all its external operands were excluded and `empty_after_exclusions` otherwise. An included manual prerequisite, a blocked volume or a volume with no applicable rule blocks its consumer. Check `blocked_by`. A dependency awaiting information leaves its consumer unresolved unless another dependency blocks it.

Check `unknown_facts` and `unresolved_parameters` on each affected volume. For a range marked `minimum`, values above the printed range are permitted and values below it fail. For `maximum`, values below the range are permitted and values above it fail. Other ranges include both endpoints and reject outside values. Read `qualified_distances[].notice` in the plan and structure annotations for selections beyond a printed range. The DICOM description also marks the selection and the bound that permits it. Unselected ranges require a selection. Unselected options generate up to four combinations per volume in sorted parameter order and documented option order. Change the limit with `--max-combinations`. Above the limit the plan lists every pending option parameter. Each alternative records its values and `alternative_of`.

Read `inputs_used` for direct and inherited definition notes. The lowest rating of the volume and retained dependencies determines `effective_constructibility`. A volume using an organ with outstanding rules becomes partial. Inherited manual rules retain `organ`, `volume` and `anatomy` where applicable in the plan, specification and result. Check the result’s `annotations`, `omissions` and `truncated_inputs` for the causes. Partial structures, copied organ approximations, organs with unexecuted rules, structures built with omissions and structures using masks cut at the scan edge receive the DICOM ROI description `Partial: manual editing required`.

Check `part_of_target.companions` for each part’s status, effective constructibility and planned outputs. A blocked or included but unbuilt part raises `target_part_missing` in the plan. In the specification and the result an undecided part raises it too, because the export then lacks that part. The result also flags a companion that failed during construction. Derived volumes inherit incomplete target notices, omissions and truncation. The built part’s description then starts with `Partial: manual editing required; <name> incomplete`.

### Source currency

The planner validates the finished plan against `schemas/target-plan-1.0.schema.json` before writing either output. An invalid plan stops the command with the schema name and the failing field. Warnings allow construction.

The plan records the main `source` and topic `currency`, plus `additional_sources` and `additional_topics`. Each source record carries the index `title` when the index has one. Each warning gives a code, message and detail.

- `source_superseded` lists the immediate replacements in `superseded_by` and the current editions reached through those links in `current_replacements`.
- `source_has_corrections` and each cited source carry `type`, `pmid`, `citation`, `reviewed`, `reviewed_on` and `review_note` for every notice. Check the note even when a review is complete.
- `newer_current_source` compares known publication years on the same topic. Each `newer_sources` entry gives the document `id`, `year` and, when the index has one, `title`. An undated cited or current source retains a null year and triggers `source_year_unknown`. It takes no part in year comparisons.

Each topic carries the [registry](guideline-registry.md) fields `attention`, `detail` and `up_to_date`. Review overdue or missing checks, a planning date before the last check, unscreened candidates and screening gaps. `unreviewed_corrections`, `document_check_stale`, `document_changed` and `replacement_withdrawn` identify affected records. `index_pages_changed` lists URLs and `strategies_changed` lists search names. An unrecognised code appears in `topic_attention`.

A supplied report with a different digest from the latest ingested check triggers `report_not_ingested`. Incomplete coverage adds `report_incomplete` to topic attention and `last_check_incomplete` to plan warnings. Either prevents an up-to-date result.

Compare `spec_sha256` with the engine result to identify the same specification. Keep the plan with it.

## Python interface

Read a protocol with `guideline_registry.quotations.read_protocol(path)`, which adds the private quotation texts when they are stored. Call `guideline_registry.validate_protocol(protocol, sources, topics, vocabulary, rules_dir)` with the result and an optional rules directory. Omitted index and vocabulary arguments use the installed registry. Validation returns the dependency `order`, evidence lists, notes and verification status. Pass `protocol_path=` to either API for a file outside the installed registry. Malformed registry or currency records raise `ValueError`. The planner sorts newer sources by ID.

Call `guideline_registry.resolve(protocol, facts, sources, currency)` with a validated protocol, clinical facts, the source list and output of `currency_state`. `currency_state` reads a report only when one is passed. Resolution returns `(spec, plan)` with `None` for an empty build. Pass `vocabulary=` to recheck membership as the CLI does. Otherwise the resolver uses embedded definitions. Set `rules_dir=` to check extracted rules and `max_combinations=` to change the alternative limit.
