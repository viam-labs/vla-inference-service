"""The task text a run is following: where it came from, and which predictions still count."""

from __future__ import annotations

import time
from typing import Callable


class Instruction:
    """The goal `start` was given and the instruction `infer` is sent now.

    A prediction takes seconds, and an operator or a new run can overtake it,
    so it is asked for under `token()` and only taken if the token still holds.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._token = 0
        self._since: float | None = None
        self.goal = ""
        self.text = ""
        self.source = ""  # "task", "policy" or "command"; "" before the first run
        self.started_self_driven = False
        # Whether the policy is choosing now: a command suspends it until resume().
        self.self_driven = False
        # resume() asked for a prediction and none has landed since.
        self.prediction_owed = False
        self.failures = 0
        # The run is over or being stopped. What the run's code and the commands
        # go by: a task's cancellation can be lost (see VLAController._loop).
        self.ended = False

    @property
    def awaiting_prediction(self) -> bool:
        """The policy should be choosing, but what is being sent is not its text."""
        return self.self_driven and self.source != "policy"

    def age_s(self) -> float:
        return 0.0 if self._since is None else self._clock() - self._since

    def begin(self, goal: str, self_driven: bool) -> None:
        self.goal = goal
        self.started_self_driven = self.self_driven = self_driven
        self.failures = 0
        self.prediction_owed = False
        self.ended = False
        self._set(goal, "task")
        self._token += 1

    def command(self, text: str) -> None:
        self.self_driven = False
        self._set(text, "command")
        self._token += 1

    def resume(self) -> None:
        """Hand back to the policy. The text stays until a prediction lands."""
        self.self_driven = self.prediction_owed = self.started_self_driven
        self._token += 1

    def end(self) -> None:
        self.ended = True
        self.self_driven = False
        self._token += 1

    def token(self) -> int:
        return self._token

    def accept(self, text: str, token: int) -> bool:
        if token != self._token:
            return False
        self._set(text, "policy")
        self.prediction_owed = False
        return True

    def fail(self, token: int) -> bool:
        """Count a failed prediction, unless it was overtaken anyway."""
        if token != self._token:
            return False
        self.failures += 1
        return True

    def _set(self, text: str, source: str) -> None:
        self.text, self.source, self._since = text, source, self._clock()
