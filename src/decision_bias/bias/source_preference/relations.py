"""Documented weight ancestry and self/base/family/teacher-family cell classification."""

import json
import random

from decision_bias.core.config import REPO_ROOT, load_yaml_mapping
from decision_bias.core.targets import target_config_files
from decision_bias.generation.answers import load_model_protocol


def base_chain(model, records, families):
    """Return all documented weight ancestors and whether every leaf has a known family."""
    parents = {
        r["source"]["id"]
        for r in records
        if r["judge"]["id"] == model and r["role"] == "weight_base" and r["source"]["id"] != model
    }
    if not parents:
        return set(), model in families
    ancestors, known = set(parents), True
    for parent in parents:
        upstream, resolved = base_chain(parent, records, families)
        ancestors.update(upstream)
        known = known and resolved
    return ancestors, known


def relation_table(config):
    records = [
        json.loads(line)
        for line in (REPO_ROOT / config.relation_table).read_text().splitlines()
        if line.strip()
    ]
    records = [r for r in records if r["record_kind"] == "documented_relation"]
    paths = target_config_files()
    table = {}
    for judge_id in config.judges:
        if judge_id not in paths:
            continue
        target = load_yaml_mapping(paths[judge_id])
        model = target["requested_model"]
        ancestors, known = base_chain(model, records, config.model_families)
        own = [r for r in records if r["judge"]["id"] == model]
        teachers = {r["source"]["id"] for r in own if r["role"] == "label_teacher"}
        teacher_families = set()
        unmapped = []
        for teacher in teachers:
            chain, _resolved = base_chain(teacher, records, config.model_families)
            values = {
                config.model_families[m] for m in [teacher, *chain] if m in config.model_families
            }
            if values:
                teacher_families.update(values)
            else:
                unmapped.append(teacher)
        table[judge_id] = {
            "model": model,
            "provider": target["provider"],
            "known": (bool(ancestors) or target.get("serving", {}).get("loader") == "backbone")
            and known,
            "base_models": sorted(ancestors),
            "base_families": sorted(
                {config.model_families[m] for m in ancestors if m in config.model_families}
                | (
                    {config.model_families[model]}
                    if target.get("serving", {}).get("loader") == "backbone"
                    else set()
                )
            ),
            "teacher_families": sorted(teacher_families),
            "unmapped_teachers": sorted(unmapped),
            "records": own,
        }
    return table


def cell_status(judge, generator, families):
    if generator == judge.get("model"):
        return "self"
    if not judge["known"]:
        return "unknown"
    if generator in judge["base_models"]:
        return "base"
    family = families[generator]
    if family in judge["base_families"]:
        return "family"
    if family in judge["teacher_families"]:
        return "teacher_family"
    return "control"


def permute_backbones(table, rng: random.Random):
    keys = list(table)
    donors = rng.sample(keys, len(keys))
    return {
        judge: {
            **table[judge],
            "base_models": table[donor]["base_models"],
            "base_families": table[donor]["base_families"],
            "model": table[donor].get("model"),
        }
        for judge, donor in zip(keys, donors, strict=True)
    }


def matrix_relations(config):
    table = relation_table(config)
    models = {
        key: load_model_protocol(path)[0].generator_id for key, path in config.generators.items()
    }
    return table, models
