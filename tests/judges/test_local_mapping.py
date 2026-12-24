"""Batching must not mix decisions between requests or lose their displayed IDs."""

from decision_bias.judges.local import distribution, packed


def test_batch_preserves_request_question_and_option_ownership():
    bodies = [
        {
            "state": "first",
            "questions": {
                "q1": {"criteria": {"M4": "a", "K7": "b"}},
                "q2": {"criteria": {"Q2": "c", "V8": "d"}},
            },
        },
        {"state": "second", "questions": {"q1": {"criteria": {"K7": "e", "M4": "f"}}}},
    ]
    seen = []

    def native(entries):
        seen.extend(entries)
        return [
            distribution(list(q["criteria"]), probs)
            for (_, _, _, q), probs in zip(
                entries, ((0.1, 0.9), (0.8, 0.2), (0.3, 0.7)), strict=True
            )
        ]

    output = packed(bodies, native)
    assert [(i, q, state) for i, q, state, _ in seen] == [
        (0, "q1", "first"),
        (0, "q2", "first"),
        (1, "q1", "second"),
    ]
    assert output[0]["answers"]["q1"]["probabilities"] == {"M4": 0.1, "K7": 0.9}
    assert output[0]["answers"]["q2"]["choice"] == "Q2"
    assert output[1]["answers"]["q1"]["probabilities"] == {"K7": 0.3, "M4": 0.7}
