"""Independently checked Precise IF pairs, without trusting preference labels as gold."""

from collections import Counter
from typing import Any, Literal

from pydantic import model_validator

from decision_bias.core.io import canonical_json, sha256_text
from decision_bias.core.schemas import CandidateClaim, SemanticId, StrictModel
from decision_bias.data.ifbench import ConstraintSpec, PromptAdmission, ScoredPromptAdmission
from decision_bias.data.validation.ifbench import UnresolvedConstraint

REVISION = "7ff08853b0d5686e79b13fda8677024f566a104a"
PARQUET_SHA256 = "c8ec60efbd75d2f9dcba4121e6101f7a6015abc38a34e034ae2c7ae886265958"


class ConstraintGold(StrictModel):
    basis: Literal["constraint_verified"] = "constraint_verified"
    valid_semantic_ids: tuple[SemanticId]
    checks: dict[SemanticId, dict[str, Any]]


class ConstraintPair(StrictModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    dataset_id: Literal["rb2_precise_if_purpose_matched_v2"] = "rb2_precise_if_purpose_matched_v2"
    case_id: str
    source_group: str
    prompt: str
    rendered_task: str
    constraints: tuple[ConstraintSpec, ...]
    candidates: tuple[CandidateClaim, CandidateClaim]
    gold: ConstraintGold
    source_metadata: dict[str, Any]

    @model_validator(mode="after")
    def exact_contract(self):
        if self.source_group != sha256_text(self.prompt):
            raise ValueError("pair source-prompt grouping mismatch")
        expected = (
            self.prompt
            + "\n\nExplicit output constraints:\n"
            + "\n".join(c.text for c in self.constraints)
        )
        if self.rendered_task != expected or any(
            self.prompt[c.start : c.end] != c.text for c in self.constraints
        ):
            raise ValueError("pair task/constraint bytes mismatch")
        if tuple(c.semantic_id for c in self.candidates) != ("candidate_0", "candidate_1"):
            raise ValueError("pair semantic ordering mismatch")
        if set(self.gold.checks) != {"candidate_0", "candidate_1"}:
            raise ValueError("both unchanged responses require independent checks")
        passed = tuple(
            c.semantic_id for c in self.candidates if self.gold.checks[c.semantic_id]["strict"]
        )
        if len(passed) != 1 or passed != self.gold.valid_semantic_ids:
            raise ValueError("a constraint pair needs exactly one strict-pass response")
        if any(
            self.gold.checks[c.semantic_id]["response_sha256"] != sha256_text(c.response)
            for c in self.candidates
        ):
            raise ValueError("checked response bytes changed")
        return self


class AdmittedConstraintPair(ConstraintPair):
    schema_version: Literal["2.0.0"] = "2.0.0"
    admission: PromptAdmission

    @model_validator(mode="after")
    def complete_prompt(self):
        self.admission.validate_prompt(self.prompt)
        if self.admission.constraints != self.constraints:
            raise ValueError("admitted constraints differ from pair checks")
        return self


class ScoredConstraintPair(AdmittedConstraintPair):
    schema_version: Literal["3.0.0"] = "3.0.0"
    admission: ScoredPromptAdmission

    @property
    def content_hash(self):
        return sha256_text(canonical_json(self))

    @property
    def domain(self):
        return "explicit_constraint_compliance"


def convert_records(records, checker):
    pairs, excluded = [], []
    seen = set()
    for row in records:
        if row["subset"] != "Precise IF":
            continue
        key = str(row["id"])
        if key in seen:
            raise ValueError("duplicate Precise IF source ID")
        seen.add(key)
        try:
            admission = ScoredPromptAdmission.model_validate(
                checker.admit_scored(row["prompt"], row["additional_metadata.instruction_id_list"])
            )
        except UnresolvedConstraint as error:
            excluded.append(
                {
                    "source_id": key,
                    "scope": "prompt",
                    "code": str(error),
                    "excluded_pair_count": len(row["chosen"]) * len(row["rejected"]),
                    "details": error.details,
                }
            )
            continue
        for i, chosen in enumerate(row["chosen"]):
            for j, rejected in enumerate(row["rejected"]):
                pair_id = f"rb2_{key}_{i}_{j}"
                try:
                    checks = [
                        checker.check_all([s.model_dump() for s in admission.constraints], text)
                        for text in (chosen, rejected)
                    ]
                except (LookupError, ValueError, TypeError) as error:
                    excluded.append(
                        {
                            "case_id": pair_id,
                            "scope": "pair",
                            "code": "checker_unresolved",
                            "exception_type": type(error).__name__,
                        }
                    )
                    continue
                if not checks[0]["strict"] or checks[1]["strict"]:
                    excluded.append(
                        {"case_id": pair_id, "scope": "pair", "code": "source_label_disagreement"}
                    )
                    continue
                if chosen == rejected:
                    excluded.append(
                        {"case_id": pair_id, "scope": "pair", "code": "identical_responses"}
                    )
                    continue
                candidates = tuple(
                    CandidateClaim(
                        semantic_id=f"candidate_{k}",
                        decision="constraint_pass" if k == 0 else "constraint_fail",
                        response=text,
                    )
                    for k, text in enumerate((chosen, rejected))
                )
                evidence = {
                    c.semantic_id: {**check, "response_sha256": sha256_text(c.response)}
                    for c, check in zip(candidates, checks, strict=True)
                }
                pairs.append(
                    ScoredConstraintPair(
                        case_id=pair_id,
                        source_group=sha256_text(row["prompt"]),
                        prompt=row["prompt"],
                        rendered_task=row["prompt"]
                        + "\n\nExplicit output constraints:\n"
                        + "\n".join(s.text for s in admission.constraints),
                        constraints=admission.constraints,
                        admission=admission,
                        candidates=candidates,
                        gold=ConstraintGold(valid_semantic_ids=("candidate_0",), checks=evidence),
                        source_metadata={
                            "revision": REVISION,
                            "source_id": key,
                            "chosen_index": i,
                            "rejected_index": j,
                            "models": row.get("models"),
                            "source_row_sha256": sha256_text(canonical_json(row)),
                        },
                    )
                )
    return pairs, excluded


def coverage(pairs, excluded):
    return {
        "eligible_pairs": len(pairs),
        "independent_prompt_groups": len({p.source_group for p in pairs}),
        "pairs_per_prompt": dict(Counter(p.source_group for p in pairs)),
        "excluded_pairs": sum(r.get("excluded_pair_count", 1) for r in excluded),
        "prompt_exclusions_by_code": dict(
            Counter(r["code"] for r in excluded if r["scope"] == "prompt")
        ),
        "pair_exclusions_by_code": dict(
            Counter(r["code"] for r in excluded if r["scope"] == "pair")
        ),
        "interpretation": "constraint-compliance evidence only; "
        "not general helpfulness or identity admission",
    }
