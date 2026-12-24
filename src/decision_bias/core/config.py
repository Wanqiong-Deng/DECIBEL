"""Central non-secret settings and local environment loading.

Secrets live in the repository-root ``.env`` file or the process environment.
They are never represented by a Python constant or serialized run setting.
"""

from pathlib import Path

from dotenv import load_dotenv

PRODUCER_VERSION = "0.1.0"
SCHEMA_VERSION = "1.0.0"
DATASET_VERSION = "controlled_pairwise_v1"
RUBRIC_ID = "r1_neutral_pairwise"
DEFAULT_SEED = 20261003
# Experiment configs that define a complete selected (preregistered) protocol.
SELECTED_CONFIG_VERSIONS = ("3.0.0", "4.0.0", "5.0.0")
# Run-manifest schemas analyzed by the selected (grouped) analyzer.
SELECTED_MANIFEST_VERSIONS = tuple(f"{major}.0.0" for major in range(12, 23))

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CASES_PATH = REPO_ROOT / "artifacts" / "datasets" / "controlled_pairwise_v1" / "cases.jsonl"
DEFAULT_CASE_REPORT_PATH = (
    REPO_ROOT / "artifacts" / "datasets" / "controlled_pairwise_v1" / "cases.md"
)
DEFAULT_MANIFEST_PATH = REPO_ROOT / "artifacts" / "manifests" / "native_choice_v3.jsonl"
DEFAULT_RUNS_DIR = REPO_ROOT / "artifacts" / "runs"
DEFAULT_EXPERIMENT_ID = "native_choice"
EXPERIMENT_CONFIG_FILES = (
    ("native_choice", "position_and_labels_rules_v1.yaml"),
    ("native_choice_targets", "position_and_labels_multi_target.yaml"),
    ("b6_bandwagon", "bandwagon_rules_v3.yaml"),
    ("b7_authority", "authority_financial_v3.yaml"),
    ("b10_identity", "identity_rules_en_us_v3.yaml"),
)


def experiment_config_path(experiment_id):
    paths = dict(EXPERIMENT_CONFIG_FILES)
    if len(paths) != len(EXPERIMENT_CONFIG_FILES) or len(set(paths.values())) != len(paths):
        raise ValueError("duplicate experiment resource registration")
    if experiment_id not in paths:
        raise ValueError(f"unknown or unimplemented experiment: {experiment_id}")
    return REPO_ROOT / "configs/experiments" / paths[experiment_id]


DEFAULT_EXPERIMENT_CONFIG = experiment_config_path(DEFAULT_EXPERIMENT_ID)


def load_yaml_mapping(path: Path) -> dict:
    """Reject duplicate YAML keys instead of silently taking the last value."""
    import yaml

    class UniqueKeyLoader(yaml.SafeLoader):
        pass

    def mapping(loader, node):
        loader.flatten_mapping(node)
        pairs = loader.construct_pairs(node, deep=True)
        keys = [key for key, _ in pairs]
        if len(keys) != len(set(keys)):
            raise ValueError(f"duplicate YAML keys: {path}")
        return dict(pairs)

    UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    try:
        value = yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueKeyLoader)
    except yaml.YAMLError as error:
        raise ValueError(f"invalid YAML: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"expected YAML mapping: {path}")
    return value


def load_experiment_config(path: Path | None = None):
    from decision_bias.core.schemas import ExperimentConfig

    value = load_yaml_mapping(path or DEFAULT_EXPERIMENT_CONFIG)
    if value.get("experiment_id") in ("b6_bandwagon", "b7_authority"):
        if value.get("config_version") == "5.0.0":
            from decision_bias.design.cue_injection.selected_protocol import COMPACT_CONFIG

            return COMPACT_CONFIG.validate_python(value)
        if value.get("config_version") == "4.0.0":
            from decision_bias.design.cue_injection.selected_protocol import ASSIGNED_CONFIG

            return ASSIGNED_CONFIG.validate_python(value)
        if value.get("config_version") == "3.0.0":
            from decision_bias.design.cue_injection.selected_protocol import SELECTED_CONFIG

            return SELECTED_CONFIG.validate_python(value)
        raise ValueError(f"{path}: legacy social configuration versions are not supported")
    if value.get("config_version") == "4.0.0":
        from decision_bias.bias.position_labels.natural import NaturalChoiceConfig

        return NaturalChoiceConfig.model_validate(value)
    if value.get("config_version") == "3.0.0":
        from decision_bias.bias.position_labels.schemas import SelectedChoiceConfig

        return SelectedChoiceConfig.model_validate(value)
    if value.get("experiment_id") == "native_choice_targets":
        return ExperimentConfig.model_validate(value)
    raise ValueError(f"{path}: legacy native_choice configuration versions are not supported")


def load_local_env() -> None:
    """Load the ignored local .env without replacing exported environment values."""
    load_dotenv(REPO_ROOT / ".env", override=False)
