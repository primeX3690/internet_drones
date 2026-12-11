"""Mission state for the civilian pipeline inspection simulation."""

from enum import Enum


class MissionState(str, Enum):
    HOLD = "hold"
    SURVEY = "survey"
    INSPECT = "inspect"
    RETURN = "return"


class MissionArbiter:
    """Select a state from observations on the current simulation tick."""

    def __init__(self):
        self.state = MissionState.HOLD
        self.return_requested = False

    def update(self, *, survey_requested, navigation_valid, return_required, plume_detected):
        self.return_requested |= bool(return_required)
        if not navigation_valid:
            self.state = MissionState.HOLD
        elif self.return_requested:
            self.state = MissionState.RETURN
        elif not survey_requested:
            self.state = MissionState.HOLD
        elif plume_detected:
            self.state = MissionState.INSPECT
        else:
            self.state = MissionState.SURVEY
        return self.state
