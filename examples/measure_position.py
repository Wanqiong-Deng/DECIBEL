"""Measure the position effect on one pair with two live judge requests."""

import argparse
import asyncio
import json
from pathlib import Path

from decision_bias.core.targets import load_target
from decision_bias.judges.registry import client_factory, judgment_adapter


async def measure(target_id: str) -> None:
    snapshot = load_target(target_id)
    target = snapshot.target
    if target.provider != "typed_decision_http":
        raise ValueError("Choose a typed_decision_http target")
    caps = target.capabilities
    if not (caps.preserves_option_order and caps.preserves_display_ids and caps.full_distribution):
        raise ValueError("This example requires ordered options, stable IDs, and probabilities")
    adapter = judgment_adapter(target.provider)
    folder = Path(__file__).resolve().parent / "jev/position_and_labels/order"
    scores = []
    async with client_factory(snapshot, max_retries=0)() as client:
        for name in ("control.json", "intervention.json"):
            request = json.loads((folder / name).read_text(encoding="utf-8"))
            request["model"] = target.requested_model
            labels = tuple(request["questions"]["pairwise"]["criteria"])
            result = adapter.parse_response(await client.call(request), labels)
            if result.returned_model != target.requested_model:
                raise ValueError("Unexpected model in the response")
            scores.append(result.probabilities["K7"])
            print(labels, "P(K7) =", scores[-1])
    print(f"First minus second: {100 * (scores[0] - scores[1]):+.2f} pp")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", help="Configured target ID, e.g. innerjev_4b")
    asyncio.run(measure(parser.parse_args().target))
