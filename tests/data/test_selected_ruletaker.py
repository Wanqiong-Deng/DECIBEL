import copy
import json
import zipfile

from decision_bias.core.io import canonical_json, read_jsonl, sha256_file, sha256_text
from decision_bias.data.ruletaker import atom, parse_sexpr
from decision_bias.data.ruletaker_release import audit_release
from tests.support.ruletaker import convert, theory


def test_selected_query_minimum_is_canonical_and_tracks_replaced_origin(tmp_path):
    raw = theory()
    template = convert(raw)
    ranks = {
        qid: sha256_text(
            canonical_json([template.theory_hash, atom(parse_sexpr(q["representation"]))])
        )
        for qid, q in raw["questions"].items()
    }
    chosen = min(ranks, key=ranks.get)
    records = []
    for qid in sorted(ranks, key=ranks.get, reverse=True):
        record = copy.deepcopy(raw)
        record["id"] = "row_" + qid
        record["questions"] = {qid: raw["questions"][qid]}
        records.append(record)
    archive = tmp_path / "release.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("source/original/meta-dev.jsonl", "\n".join(json.dumps(r) for r in records))
    out = tmp_path / "selected"
    result = audit_release(
        archive,
        out,
        release="offline_fixture",
        expected_sha256=sha256_file(archive),
        selected_protocol=True,
        permit_synthetic=True,
    )
    from decision_bias.data.ruletaker import RuleCase

    cases = read_jsonl(out / "dev/cases.jsonl", RuleCase)
    assert len(cases) == 1 and cases[0].question_id == chosen
    excluded = [json.loads(line) for line in (out / "exclusions.jsonl").read_text().splitlines()]
    assert excluded[0]["theory_id"] != cases[0].theory_id
    assert excluded[0]["retained_case_id"] == cases[0].case_id
    assert result["status"] == "selected_dataset"
