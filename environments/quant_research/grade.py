"""Scores one submission on the hidden periods.

The task's reward runs this inside the rollout's runtime, after the agent has
finished:

    python -m quant_research.grade REQUEST RESULT

REQUEST is a JSON file with `seed`, `code`, `claimed_sharpe`, `user` (the
sandbox user), `measurement` (a `quantenv.checks.Measurement` as a dict) and
`variation` (the task's variation seed, or null for the default market),
`market` (a key of `synthetic.MARKETS`) and `idea` (the mechanism of an
economic task's brief, whose proxy the score's `reference_ics` measures the
predictions against, or null). It
holds the dataset seed, so it is deleted as soon as it is read, before any
agent code runs. The raw score (`scoring.Score`: measurements, no verdict, no reward) is
written as JSON to RESULT; the host judges it and applies the reward rule
(`quantenv.judge`, `quantenv.reward`). No threshold reaches this process. The
hidden periods are built only inside the scoring worker that
`quantenv.scoring` starts, never in this process.
"""

import dataclasses
import functools
import json
import sys
from pathlib import Path

from quantenv import checks, scoring
from quantenv.sources import economic, synthetic


def main(argv: list[str]) -> None:
    """Reads a request, scores it and writes the result.

    Args:
        argv: The request path and the result path.
    """
    request_path, result_path = argv
    request_file = Path(request_path)
    request = json.loads(request_file.read_text())
    request_file.unlink()
    config = synthetic.task_config(
        request["variation"], synthetic.MARKETS[request["market"]]
    )
    idea = request.get("idea")
    load = (
        functools.partial(synthetic.hidden_data, request["seed"], config)
        if idea is None
        else functools.partial(economic.hidden_data, request["seed"], config, idea)
    )
    score = scoring.score_submission(
        request["code"],
        request["claimed_sharpe"],
        load,
        user=request["user"],
        measurement=checks.Measurement(**request["measurement"]),
    )
    Path(result_path).write_text(json.dumps(dataclasses.asdict(score)))


if __name__ == "__main__":
    main(sys.argv[1:])
