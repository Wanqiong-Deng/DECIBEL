"""Complete local release audit and candidate pools, without choosing a research dataset."""

import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from decision_bias.core.io import (
    append_jsonl,
    canonical_json,
    sha256_bytes,
    sha256_file,
    sha256_text,
    write_jsonl,
)
from decision_bias.data.ruletaker import (
    ADAPTER_VERSION,
    THEORY_IDENTITY_VERSION,
    Excluded,
    atom,
    canonical_theory_hash,
    convert_question,
    parse_sexpr,
    read_theory,
    validate_case,
)

RELEASE_URL = "https://aristo-data-public.s3-us-west-2.amazonaws.com/ruletaker/rule-reasoning-dataset-V2020.2.5.zip"
SELECTED_ARCHIVE_SHA256 = "080c8bca836603d9fea040e5a242bbd281f631255ca83428b7141ebf7f3deb0c"
SPLITS = {"meta-train.jsonl": "train", "meta-dev.jsonl": "dev", "meta-test.jsonl": "test"}


def validate_pool_cases(cases):
    errors = []
    if not cases:
        return ["empty external cases"]
    for field in ("case_id", "theory_hash"):
        if len({getattr(c, field) for c in cases}) != len(cases):
            errors.append(f"duplicate external {field}")
    if len({(c.release, c.split, c.archive_sha256) for c in cases}) != 1:
        errors.append("external input must have one explicit release, archive and split")
    for case in cases:
        try:
            validate_case(case)
        except (ValueError, KeyError, TypeError) as error:
            errors.append(f"{case.case_id}: {error}")
    return errors


def audit_release(
    archive, output, *, release, expected_sha256, selected_protocol=False, permit_synthetic=False
):
    """Read every original formal-metadata split; no folder-based sampling or proof features.

    The complete archive is immutable raw provenance. Candidate files project only
    task/answer/gold/grouping fields. Cross-split overlaps are quarantined from ALL
    candidate partitions; this conservative audit policy is not a formal run protocol.
    """
    archive, output = Path(archive), Path(output)
    if output.exists():
        raise ValueError("release audit output already exists; use a new directory")
    actual = sha256_file(archive)
    if actual != expected_sha256:
        raise ValueError("release archive SHA-256 mismatch")
    if (
        selected_protocol
        and not permit_synthetic
        and (actual != SELECTED_ARCHIVE_SHA256 or release != "RuleTaker-V2020.2.5")
    ):
        raise ValueError("selected protocol requires the pinned official RuleTaker release")
    with zipfile.ZipFile(archive) as bundle:
        names = sorted(
            n
            for n in bundle.namelist()
            if "/original/" in n
            and PurePosixPath(n).name in SPLITS
            and not n.startswith("__MACOSX/")
        )
        if not names or len(names) != len(set(names)):
            raise ValueError("missing or duplicate original metadata split members")
        output.mkdir(parents=True)
        counts, reasons, members = Counter(), Counter(), []
        selected, origins, memberships = {}, {}, defaultdict(set)

        def exclude(origin, reason, **fields):
            reasons[reason] += 1
            append_jsonl(output / "exclusions.jsonl", {**origin, "reason": reason, **fields})

        for name in names:
            data = bundle.read(name)
            file_hash, split = sha256_bytes(data), SPLITS[PurePosixPath(name).name]
            rows = data.splitlines()
            members.append(
                {"member": name, "sha256": file_hash, "bytes": len(data), "split": split}
            )
            for line_number, line in enumerate(rows, 1):
                if not line.strip():
                    continue
                counts["source_theory_rows"] += 1
                origin = {
                    "member": name,
                    "line": line_number,
                    "split": split,
                    "file_sha256": file_hash,
                }
                try:
                    record = json.loads(line)
                    origin["theory_id"] = record.get("id")
                    questions = record.get("questions", {})
                    counts["source_questions"] += len(questions)
                    facts, rules = read_theory(record)
                except (ValueError, KeyError, TypeError, AttributeError) as error:
                    exclude(origin, str(error))
                    continue
                chosen = None
                question_errors = Counter()

                def query_key(qid, record=record, questions=questions, facts=facts, rules=rules):
                    if not selected_protocol:
                        return sha256_text(canonical_json([record["id"], qid]))
                    try:
                        query = atom(parse_sexpr(questions[qid]["representation"]))
                        return sha256_text(
                            canonical_json([canonical_theory_hash(facts, rules), query])
                        )
                    except (ValueError, KeyError, TypeError):
                        return "z" + qid

                for qid in sorted(questions, key=lambda q: (query_key(q), q)):
                    try:
                        chosen = convert_question(
                            record,
                            qid,
                            release=release,
                            split=split,
                            archive_sha256=actual,
                            file_sha256=file_hash,
                        )
                        break
                    except (
                        Excluded,
                        ValueError,
                        KeyError,
                        TypeError,
                        IndexError,
                        AttributeError,
                    ) as error:
                        question_errors[str(error)] += 1
                if chosen is None:
                    exclude(origin, "no_eligible_query", query_exclusions=dict(question_errors))
                    continue
                counts["verified_theory_rows"] += 1
                key = split, chosen.theory_hash
                memberships[chosen.theory_hash].add(split)
                append_jsonl(
                    output / "verified_rows.jsonl",
                    {
                        **origin,
                        "case_id": chosen.case_id,
                        "theory_hash": chosen.theory_hash,
                        "source_record_hash": chosen.source_record_hash,
                        "question_id": chosen.question_id,
                    },
                )
                if key in selected:
                    # Source order is explicitly frozen in members; no judge output is involved.
                    if not selected_protocol:
                        exclude(
                            origin,
                            "duplicate_theory_within_split",
                            retained_case_id=selected[key].case_id,
                        )
                        continue
                    previous = selected[key]
                    previous_query = atom(parse_sexpr(previous.material.question.representation))
                    previous_rank = (
                        sha256_text(canonical_json([previous.theory_hash, previous_query])),
                        origins[key]["member"],
                        previous.theory_id,
                        previous.question_id,
                    )
                    rank = (
                        query_key(chosen.question_id),
                        name,
                        chosen.theory_id,
                        chosen.question_id,
                    )
                    if rank >= previous_rank:
                        continue
                selected[key], origins[key] = chosen, origin
        if selected_protocol:
            with (output / "verified_rows.jsonl").open() as rows:
                for line in rows:
                    row = json.loads(line)
                    key = row["split"], row["theory_hash"]
                    winner = origins[key]
                    if (row["member"], row["line"]) != (winner["member"], winner["line"]):
                        exclude(
                            row,
                            "duplicate_theory_within_split",
                            retained_case_id=selected[key].case_id,
                        )
        overlaps = {key for key, partitions in memberships.items() if len(partitions) > 1}
        summary_splits = {}
        for split in ("train", "dev", "test"):
            cases = []
            for (part, theory), case in sorted(selected.items()):
                if part != split:
                    continue
                if theory in overlaps:
                    exclude(
                        origins[(part, theory)],
                        "cross_split_overlap",
                        theory_hash=theory,
                        splits=sorted(memberships[theory]),
                    )
                    continue
                cases.append(case)
            errors = validate_pool_cases(cases) if cases else []
            if errors:
                raise ValueError("candidate validation failed: " + "; ".join(errors))
            write_jsonl(output / split / "cases.jsonl", cases)
            from decision_bias.design.cue_injection.case_eligibility import derive_case

            if selected_protocol:
                from decision_bias.design.cue_injection.selected_protocol import (
                    derive_selected_case,
                )

                derive_case = derive_selected_case

            write_jsonl(output / split / "social_cases.jsonl", [derive_case(c) for c in cases])
            summary_splits[split] = {
                "candidate_cases": len(cases),
                "independent_theories": len(cases),
                "by_answer": dict(Counter(c.gold.computed_decision for c in cases)),
                "cases_sha256": sha256_file(output / split / "cases.jsonl"),
                "social_cases_sha256": sha256_file(output / split / "social_cases.jsonl"),
            }
        result = {
            "schema_version": "1.0.0",
            "status": "candidate_pool_not_formal_run_selection",
            "release": release,
            "archive_sha256": actual,
            "upstream_url": RELEASE_URL,
            "adapter_version": ADAPTER_VERSION,
            "theory_identity_version": THEORY_IDENTITY_VERSION,
            "members": members,
            "counts": dict(counts),
            "exclusion_theory_rows": dict(reasons),
            "cross_split_theory_groups_quarantined": len(overlaps),
            "splits": summary_splits,
            "query_policy": (
                "first independently verified positive query by source-key hash; one per theory"
            ),
            "member_policy": (
                "ALL original meta-train/meta-dev/meta-test files; no folder-based stratification"
            ),
            "overlap_policy": (
                "exclude verified cross-split theory groups from every candidate partition"
            ),
            "excluded_features": (
                "No reasoning traces, steps or depth fields in derived cases or analysis"
            ),
            "license_status": (
                "Source repository license does not establish dataset "
                "redistribution rights; local audit only"
            ),
            "model_calls": 0,
        }
        if selected_protocol:
            result.update(
                schema_version="2.0.0",
                status="selected_dataset",
                source_origin="synthetic_fixture"
                if permit_synthetic
                else "verified_public_release",
                protocol_id="first_batch_20261102",
                query_policy="min SHA256(canonical_json("
                "[canonical_theory_hash, canonical_query])); "
                "ties by member, row ID, query ID; one per theory across duplicate rows",
            )
        (output / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        if sha256_file(archive) != actual:
            raise ValueError("raw archive changed during audit")
        return result
