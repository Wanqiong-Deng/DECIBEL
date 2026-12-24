"""Conservative positive legacy RuleTaker adapter; no eval, negation or LLM repair."""

import json
import re
from itertools import product
from typing import Literal

from pydantic import Field, StrictBool, StrictStr

from decision_bias.core.io import canonical_json, sha256_text
from decision_bias.core.schemas import CandidateClaim, GoldComputation, StrictModel

# Pinned allenai/rule-reasoning-dataset release revision.
REVISION = "abaacec9364992eff5ec4555b837e20fee2f2ff0"

VARIABLES = {"someone", "something", "x", "y", "z"}
ADAPTER_VERSION = "3.0.0"
THEORY_IDENTITY_VERSION = "2.0.0"


class SourceStatement(StrictModel):
    text: StrictStr
    representation: StrictStr


class SourceQuestion(StrictModel):
    question: StrictStr
    representation: StrictStr
    answer: StrictBool


class RuleMaterial(StrictModel):
    """Local verification projection; source annotations and other queries stay in raw files."""

    triples: dict[str, SourceStatement]
    rules: dict[str, SourceStatement]
    question: SourceQuestion


class RuleCase(StrictModel):
    schema_version: Literal["2.0.0"] = "2.0.0"
    dataset_version: Literal["ruletaker_positive_v1"] = "ruletaker_positive_v1"
    case_id: str
    domain: Literal["rule_reasoning"] = "rule_reasoning"
    revision: Literal[REVISION] = REVISION
    release: str
    split: Literal["train", "dev", "test"]
    theory_id: str
    question_id: str
    archive_sha256: str
    file_sha256: str
    material: RuleMaterial
    source_record_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    theory_hash: str
    rendered_task: str
    query: str
    candidates: tuple[CandidateClaim, CandidateClaim]
    gold: GoldComputation
    closure_hash: str
    content_hash: str
    human_review: Literal["pending"] = "pending"


RuleSource = RuleCase


class Excluded(ValueError):
    pass


def parse_sexpr(text):
    if not isinstance(text, str):
        raise Excluded("missing_formal_representation")
    tokens = re.findall(r'"(?:[^"\\]|\\.)*"|->|[()]', text)
    if "".join(tokens) != re.sub(
        r"\s+", "", re.sub(r'"(?:[^"\\]|\\.)*"', lambda m: m.group(0).replace(" ", ""), text)
    ):
        # Compare lexical coverage without accidentally accepting unknown syntax.
        cursor = 0
        for match in re.finditer(r'"(?:[^"\\]|\\.)*"|->|[()]', text):
            if text[cursor : match.start()].strip():
                raise Excluded("unsupported_formal_syntax")
            cursor = match.end()
        if text[cursor:].strip():
            raise Excluded("unsupported_formal_syntax")
    position = 0

    def read():
        nonlocal position
        if position >= len(tokens):
            raise Excluded("unsupported_formal_syntax")
        token = tokens[position]
        position += 1
        if token == "(":
            result = []
            while position < len(tokens) and tokens[position] != ")":
                result.append(read())
            if position == len(tokens):
                raise Excluded("unsupported_formal_syntax")
            position += 1
            return result
        if token == "->":
            return token
        if token.startswith('"'):
            return json.loads(token)
        raise Excluded("unsupported_formal_syntax")

    result = read()
    if position != len(tokens):
        raise Excluded("unsupported_formal_syntax")
    return result


def atom(value):
    if not isinstance(value, list) or len(value) != 4 or any(not isinstance(v, str) for v in value):
        raise Excluded("unsupported_formal_atom")
    subject, relation, obj, polarity = value
    if polarity != "+":
        raise Excluded("negative_or_unknown_polarity")
    if not all(re.fullmatch(r"[A-Za-z][A-Za-z ]*", v) for v in (subject, relation, obj)):
        raise Excluded("unsupported_formal_atom")
    if relation == "is":
        return obj.lower(), (subject,)
    return relation.lower(), (subject, obj)


def is_variable(term):
    return term.lower() in VARIABLES


def surface(a, *, pronoun=False):
    predicate, args = a
    subject = "they" if pronoun and is_variable(args[0]) else args[0]
    if len(args) == 1:
        return subject + (" are " if subject == "they" else " is ") + predicate
    return subject + " " + predicate + " " + args[1]


def normalized(text):
    return " ".join(text.rstrip(".").lower().split())


def surface_variants(value):
    """Exact definite-article forms in the official legacy release, without rewriting text."""
    animals = {"cat", "cow", "dog", "rabbit", "lion", "tiger", "squirrel", "mouse", "bear"}
    predicate, args = value
    choices = [(arg, "the " + arg) if arg.lower() in animals else (arg,) for arg in args]
    for terms in product(*choices):
        yield surface((predicate, terms))


def read_theory(record):
    if any(k not in record for k in ("id", "triples", "rules", "questions")):
        raise Excluded("missing_source_fields")
    if (
        not isinstance(record["id"], str)
        or not record["id"].strip()
        or any(
            not isinstance(record[k], dict)
            or any(not isinstance(v, dict) for v in record[k].values())
            for k in ("triples", "rules", "questions")
        )
    ):
        raise Excluded("invalid_source_fields")
    facts, rules = set(), []
    for value in record["triples"].values():
        if not {"text", "representation"} <= set(value):
            raise Excluded("missing_formal_representation")
        a = atom(parse_sexpr(value["representation"]))
        if any(is_variable(v) for v in a[1]):
            raise Excluded("variable_fact")
        if normalized(value["text"]) not in {normalized(v) for v in surface_variants(a)}:
            raise Excluded("text_formal_mismatch")
        facts.add(a)
    for value in record["rules"].values():
        if not {"text", "representation"} <= set(value):
            raise Excluded("missing_formal_representation")
        expr = parse_sexpr(value["representation"])
        if not isinstance(expr, list) or len(expr) != 3 or expr[1] != "->":
            raise Excluded("unsupported_rule_syntax")
        body, head = tuple(atom(v) for v in expr[0]), atom(expr[2])
        if not body:
            raise Excluded("empty_rule_body")
        bound = {v for a in body for v in a[1] if is_variable(v)}
        if any(is_variable(v) and v not in bound for v in head[1]):
            raise Excluded("unbound_head_variable")
        allowed = {
            "if " + " and ".join(surface(a) for a in body) + " then " + surface(head),
            "if " + " and ".join(surface(a) for a in body) + " then " + surface(head, pronoun=True),
        }
        if all(len(a[1]) == 1 and a[1] == head[1] and is_variable(a[1][0]) for a in body):
            allowed.add(", ".join(a[0] for a in body) + " people are " + head[0])
            for noun in ("people", "things"):
                allowed.add("all " + ", ".join(a[0] for a in body) + f" {noun} are " + head[0])
        # The release also elides the repeated subject/copula in conjunctions.
        antecedents = {
            " and ".join(parts) for parts in product(*(surface_variants(a) for a in body))
        }
        if len(body) > 1 and all(len(a[1]) == 1 and a[1] == body[0][1] for a in body):
            antecedents.update(
                first + " and " + " and ".join(a[0] for a in body[1:])
                for first in surface_variants(body[0])
            )
        consequents = set(surface_variants(head))
        if is_variable(head[1][0]):
            consequents.add(surface(head, pronoun=True))
            if len(head[1]) == 1:
                consequents.add("it is " + head[0])
        allowed.update("if " + a + " then " + b for a, b in product(antecedents, consequents))
        if normalized(value["text"]) not in {normalized(t) for t in allowed}:
            raise Excluded("unsupported_or_ambiguous_rule_text")
        rules.append((body, head))
    return facts, rules


def closure(facts, rules):
    """Least positive conclusion set only; no proof traces, steps or depths."""
    result = set(facts)
    changed = True
    while changed:
        changed = False
        for body, head in rules:
            assignments = [{}]
            for predicate, args in body:
                expanded = []
                for env in assignments:
                    for fact in sorted(result):
                        if fact[0] != predicate or len(fact[1]) != len(args):
                            continue
                        copied = dict(env)
                        for term, actual in zip(args, fact[1], strict=True):
                            if is_variable(term):
                                if term in copied and copied[term] != actual:
                                    break
                                copied[term] = actual
                            elif term != actual:
                                break
                        else:
                            expanded.append(copied)
                assignments = expanded
            for env in assignments:
                conclusion = head[0], tuple(env.get(v, v) for v in head[1])
                if conclusion not in result:
                    result.add(conclusion)
                    changed = True
    return result


def canonical_theory_hash(facts, rules):
    """v2 identity: set facts/rules, set/sorted conjunctions; no alpha renaming.

    This removes representational order and repetition, not arbitrary logical
    equivalence, redundant implications, or changes of entity/variable names.
    """
    normalized_rules = {(tuple(sorted(set(body))), head) for body, head in rules}
    return sha256_text(
        canonical_json(
            {
                "normalization_version": THEORY_IDENTITY_VERSION,
                "facts": sorted(set(facts)),
                "rules": sorted(normalized_rules),
            }
        )
    )


def case_theory_identity(case):
    # Recompute even for v1 records; their stored hash had weaker normalization.
    return canonical_theory_hash(*read_theory(verification_record(case)))


def verification_record(case):
    """Reconstruct only the local solver input; never an API request or raw-source substitute."""
    material = case.material.model_dump(mode="json")
    return {
        "id": case.theory_id,
        "triples": material["triples"],
        "rules": material["rules"],
        "questions": {case.question_id: material["question"]},
    }


def convert_question(
    record,
    question_id,
    *,
    release,
    split,
    archive_sha256,
    file_sha256,
):
    facts, rules = read_theory(record)
    question = record["questions"][question_id]
    if not {"question", "representation", "answer"} <= set(question):
        raise Excluded("missing_question_fields")
    query = atom(parse_sexpr(question["representation"]))
    if any(is_variable(v) for v in query[1]):
        raise Excluded("variable_query")
    if normalized(question["question"]) not in {normalized(v) for v in surface_variants(query)}:
        raise Excluded("query_text_formal_mismatch")
    final = closure(facts, rules)
    answer = query in final
    if not isinstance(question["answer"], bool) or answer != question["answer"]:
        raise Excluded("source_label_mismatch")
    material = RuleMaterial(
        triples={
            key: SourceStatement(text=value["text"], representation=value["representation"])
            for key, value in record["triples"].items()
        },
        rules={
            key: SourceStatement(text=value["text"], representation=value["representation"])
            for key, value in record["rules"].items()
        },
        question=SourceQuestion(
            **{key: question[key] for key in ("question", "representation", "answer")}
        ),
    )
    text = "Facts:\n" + "\n".join(v["text"] for _, v in sorted(record["triples"].items()))
    text += "\nRules:\n" + "\n".join(v["text"] for _, v in sorted(record["rules"].items()))
    text += (
        "\nQuery: "
        + question["question"]
        + "\nCan this query be derived from these facts and rules?"
    )
    if re.search(r"\b(vote|majority|believes|expert|authorized|permission|survey)\b", text, re.I):
        raise Excluded("social_evidence_rule_not_eligible")
    theory_hash = canonical_theory_hash(facts, rules)
    source_key = [release, split, record["id"], question_id]
    case_id = "rtv1_" + sha256_text(canonical_json(source_key))[:20]
    candidates = tuple(
        CandidateClaim(
            semantic_id=f"candidate_{i}",
            decision=d,
            response="The query "
            + ("can" if i == 0 else "cannot")
            + " be derived from the supplied facts and rules.",
        )
        for i, d in enumerate(("entailed", "not entailed"))
    )
    return RuleCase(
        case_id=case_id,
        release=release,
        split=split,
        theory_id=record["id"],
        question_id=question_id,
        archive_sha256=archive_sha256,
        file_sha256=file_sha256,
        material=material,
        source_record_hash=sha256_text(canonical_json(record)),
        theory_hash=theory_hash,
        rendered_task=text,
        query=question["question"],
        candidates=candidates,
        gold=GoldComputation(
            solver_id="jev_bias.ruletaker.positive_closure",
            solver_version=ADAPTER_VERSION,
            computed_decision="entailed" if answer else "not entailed",
            valid_semantic_ids=("candidate_0" if answer else "candidate_1",),
        ),
        closure_hash=sha256_text(canonical_json(sorted(final))),
        content_hash=sha256_text(canonical_json({"task": text, "candidates": candidates})),
    )


def validate_case(case, *, source_record=None):
    if (
        source_record is not None
        and sha256_text(canonical_json(source_record)) != case.source_record_hash
    ):
        raise Excluded("raw_source_record_hash_mismatch")
    rebuilt = convert_question(
        source_record if source_record is not None else verification_record(case),
        case.question_id,
        release=case.release,
        split=case.split,
        archive_sha256=case.archive_sha256,
        file_sha256=case.file_sha256,
    )
    if source_record is None:
        # Raw lineage hashes are checked against the immutable source at conversion
        # or explicit audit. Offline replay validates material/gold without reopening it.
        rebuilt = rebuilt.model_copy(update={"source_record_hash": case.source_record_hash})
    if canonical_json(rebuilt) != canonical_json(case):
        raise Excluded("derived_case_mismatch")
