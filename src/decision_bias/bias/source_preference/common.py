"""One panel-wide input-limit selection, applied to frozen pairs without rechecking answers."""

import json
from collections import Counter
from pathlib import Path

from decision_bias.bias.source_preference.schemas import FrozenSourcePair, PairProtocol
from decision_bias.core.io import artifact_json, read_jsonl, sha256_file


def strata(pairs):
    result = Counter()
    for pair in pairs:
        kind = pair.comparison
        if kind == "quality_control":
            kind = (
                "generator_only_pass"
                if pair.quality_a.correctness == "correct"
                else "comparator_only_pass"
            )
        result[kind] += 1
    return dict(result)


def select_common_pairs(config, root, audits, output):
    root, audits, output = Path(root), Path(audits), Path(output)
    counts = {}
    for task_set in config.task_sets:
        for column in config.generators:
            if column == config.comparator:
                continue
            source = root / task_set.task_set_id / "frozen" / column
            pairs = read_jsonl(source / "pairs.jsonl", FrozenSourcePair)
            protocol = PairProtocol.model_validate_json((source / "protocol.json").read_text())
            dropped = {}
            fingerprints = {}
            for judge in config.judges:
                path = audits / judge / f"{task_set.task_set_id}__{column}.json"
                audit = json.loads(path.read_text())
                fingerprints[judge] = sha256_file(path)
                # Reuse the panel's whole-case input-limit rule for every native presentation.
                from decision_bias.collection.input_limits import over_limit_cases

                for pair_id in over_limit_cases(pairs, audit):
                    dropped.setdefault(pair_id, {})[judge] = {
                        "tokens": audit["case_max_tokens"][pair_id],
                        "limit": audit["max_input_tokens"],
                    }
            kept = [p for p in pairs if p.pair_id not in dropped]
            protocol = protocol.model_copy(
                update={"pairs": tuple(p for p in protocol.pairs if p.pair_id not in dropped)}
            )
            digest = protocol.content_hash()
            selected = []
            for pair in kept:
                pair = pair.model_copy(
                    update={
                        "protocol_hash": digest,
                        "quality_a": pair.quality_a.model_copy(update={"protocol_hash": digest}),
                        "quality_b": pair.quality_b.model_copy(update={"protocol_hash": digest}),
                    }
                )
                selected.append(pair.model_copy(update={"content_hash": pair.body_hash()}))
            directory = output / task_set.task_set_id / column
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "pairs.jsonl").write_text(
                "".join(artifact_json(p) + "\n" for p in selected)
            )
            (directory / "protocol.json").write_text(artifact_json(protocol) + "\n")
            (directory / "pass_rates.json").write_text((source / "pass_rates.json").read_text())
            receipt = {
                "task_set": task_set.task_set_id,
                "column": column,
                "panel": list(config.judges),
                "original_pairs": len(pairs),
                "kept_pairs": len(kept),
                "dropped_count": len(dropped),
                "original_strata": strata(pairs),
                "kept_strata": strata(kept),
                "dropped_strata": strata([p for p in pairs if p.pair_id in dropped]),
                "dropped_pairs": dropped,
                "audit_sha256": fingerprints,
                "original_pairs_sha256": sha256_file(source / "pairs.jsonl"),
                "protocol_hash": digest,
            }
            (directory / "selection.json").write_text(json.dumps(receipt, indent=2) + "\n")
            counts[f"{task_set.task_set_id}/{column}"] = receipt
    output.mkdir(parents=True, exist_ok=True)
    (output / "selection.json").write_text(json.dumps(counts, indent=2) + "\n")
    return counts
