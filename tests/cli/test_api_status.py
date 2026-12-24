from __future__ import annotations

import json

from decision_bias.cli import _build_parser, _handle
from tests.support.config import catalog as catalog
from tests.support.config import save_config as save_config


def test_api_status_cli_is_offline_and_reports_unimplemented_workflows(tmp_path, capsys):
    path = save_config(tmp_path, catalog())
    parser = _build_parser()
    assert _handle(parser.parse_args(["api", "status", "--config", str(path)])) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["network_calls"] == 0
    for role in ("perturbation_generator", "answer_generator"):
        assert (
            _handle(parser.parse_args(["api", "status", "--config", str(path), "--require", role]))
            == 1
        )
