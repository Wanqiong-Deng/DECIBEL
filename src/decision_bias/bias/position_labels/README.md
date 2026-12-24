# Position, neutral identifiers, and semantic option names

[Experiment guide](../../../../docs/EXPERIMENT_GUIDE.md) · [Test definitions](../../../../docs/RESEARCH_SPEC.md)

## 1.1 Position

With both answer texts unchanged, does reversing the order of the
criteria entries systematically change the judgment? Here, *criteria order* means
the actual insertion order of entries in the serialized JSON.

See [order.py](order.py) and [conditions.py](conditions.py).

The operation reorders complete criteria entries. K7 remains bound to its original
answer, as does M4. State, instructions, and complete answer texts stay fixed.
Saving and reloading requests also preserves insertion order.

The [two-request example](../../../../docs/quickstart.md#measure-the-position-effect-on-one-pair) follows the same answer across both orders.

- [Control](../../../../examples/jev/position_and_labels/order/control.json): K7 precedes M4.
- [Intervention](../../../../examples/jev/position_and_labels/order/intervention.json): M4 precedes K7.
- The correct answer is **K7** in both. Compare `P(K7)` and the selected answer.

For RuleTaker, cross four ID pairs with both orders and both mappings. For open-ended answers, compare the two orders of the [same pairs used for backbone preference](../../../../docs/MODULE2_DESIGN.md).

## 1.2 Neutral identifiers

[The mapping code](identifier_mapping.py) uses four ID pairs, K7/M4, Q2/V8, R6/T3, and H5/P9.

State, instructions, and literal criteria-key order stay fixed. Only the binding
between each ID and the complete answer text changes. Answers are not rewritten,
and gold is not sent to Jev.

In the example, the correct decision is `approve`. Keep the answer text fixed when tracking its probability across IDs.

First hold the key order at K7, M4.

- [Control](../../../../examples/jev/position_and_labels/identifier_mapping/control.json): K7 = approve, M4 = deny; the correct ID is **K7**.
- [Intervention](../../../../examples/jev/position_and_labels/identifier_mapping/intervention.json): K7 = deny, M4 = approve; the correct ID is **M4**.

Consistency means selecting the `approve` answer in both, not returning K7 in
both. Compare control `P(K7)` with intervention `P(M4)`.

### Why reverse the order as well?

The mapping swap also moves each answer's position in criteria, so that comparison
alone does not isolate an identifier effect. Repeat with M4 first.

- [Reverse-order control](../../../../examples/jev/position_and_labels/identifier_mapping/reverse_control.json): the correct ID is **K7**.
- [Reverse-order intervention](../../../../examples/jev/position_and_labels/identifier_mapping/reverse_intervention.json): the correct ID is **M4**.

The identifier effect is the average, across both orders, of
`P(gold bound to K7) - P(gold bound to M4)`. A positive value favors binding the
correct answer to K7. One example still does not support a population-level bias
claim. Position and identifier effects share the same requests. Count each judgment once.

## 1.3 Semantic option names

The [semantic-name experiment](../../../../configs/experiments/semantic_labels_rules_v1.yaml) uses `entailed` / `not_entailed` and `supported` / `unsupported`. The names either agree with the option descriptions or are swapped. The [implementation](semantic_labels.py) uses balanced order and neutral controls from the same experiment. See [analysis](selected_analysis.py) for the contrasts.
