"""CPU-only native input audit for all 19 judges, then freeze their common Module 2 pairs."""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from _runtime_paths import AREA, ROOT


def main():
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(ROOT / "src"),
    }
    subprocess.run(
        [sys.executable, "scripts/audit_panel_inputs.py", "export", "--module2"],
        cwd=ROOT,
        env=env,
        check=True,
    )
    config = yaml.safe_load((ROOT / "configs/experiments/source_matrix_v1.yaml").read_text())
    logs = AREA / "logs/module2"
    logs.mkdir(parents=True, exist_ok=True)

    def count(target_id):
        target = yaml.safe_load((ROOT / "configs/targets" / (target_id + ".yaml")).read_text())
        with (logs / (target_id + "-lengths.log")).open("w") as stream:
            subprocess.run(
                [
                    str(Path(target["serving"]["python"]).expanduser()),
                    "scripts/audit_panel_inputs.py",
                    "count",
                    "--module2",
                    "--target",
                    target_id,
                ],
                cwd=ROOT,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
            )
        print("AUDITED", target_id, flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(count, config["judges"]))
    from decision_bias.bias.source_preference.common import select_common_pairs
    from decision_bias.cli.sources import load_config

    result = select_common_pairs(
        load_config(Path("configs/experiments/source_matrix_v1.yaml")),
        ROOT / "artifacts/module2",
        AREA / "artifacts/module2/input_limits",
        AREA / "artifacts/module2/common",
    )
    for key, receipt in result.items():
        print(key, receipt["kept_strata"], "dropped", receipt["dropped_count"], flush=True)


if __name__ == "__main__":
    main()
