"""RL ajanının uçuştaki pilot adaptörü: ağın seçtiği manevra, itki ve ateş kararını uygular."""
from bvr_pilots.maneuvers import DONE, SATISFIED, ManeuverRunner
from bvr_pilots.pilots import (
    Pilot,
    PilotDecision,
    can_fire,
    cooldown_remaining_s,
    has_launch_accepted,
    launch_record,
)
from otopilot_agent.env.actions import FIRE_INDEX, THROTTLE_COUNT, THROTTLE_NAMES, THROTTLE_VALUES


class AgentPilot(Pilot):
    """Ortamın seçtiği eylemi uçar: bir manevra, bir itki ve bir ateş kararı (atma / at).
    Ardışık onay: füze, ajan art arda fire_confirm_steps karar 'at' deyince çıkar (2: bu adım ve bir önceki).
    Arada bir 'atma' sayacı sıfırlar; tetik kilitliyken 'at' maskeli olduğu için kilitli adım da sıfırlar."""

    def __init__(self, actions, fire_cooldown_s=0.0, fire_confirm_steps=1, throttle_values=None):
        self.actions = actions
        self.fire_cooldown_s = fire_cooldown_s
        self.fire_confirm_steps = fire_confirm_steps
        self.throttle_values = tuple(THROTTLE_VALUES if throttle_values is None else throttle_values)
        self.action = 0
        self.throttle_index = THROTTLE_COUNT - 1
        self.fire_request_streak = 0
        self.is_fire_requested = False
        self.last_launch_time_s = None
        self.launches = []
        self._pending_launch = None
        self.insight = None
        self.runner = ManeuverRunner()

    def select(self, action, throttle_choice, fire_choice):
        self.action = int(action)
        self.throttle_index = int(throttle_choice)
        _, maneuver = self.actions[self.action]
        if getattr(maneuver, "REENTER_ON_SELECT", False):
            self.runner.active = None
        if int(fire_choice) == FIRE_INDEX:
            self.fire_request_streak += 1
        else:
            self.fire_request_streak = 0
        self.is_fire_requested = self.fire_request_streak >= self.fire_confirm_steps

    def cooldown_remaining_s(self, time_s):
        return cooldown_remaining_s(time_s, self.last_launch_time_s, self.fire_cooldown_s)

    def can_fire_now(self, picture):
        return can_fire(picture) and self.cooldown_remaining_s(picture.time_s) <= 0.0

    def decide(self, picture):
        action_name, maneuver = self.actions[self.action]
        throttle_name = THROTTLE_NAMES[self.throttle_index]
        throttle_value = self.throttle_values[self.throttle_index]
        command = self.runner.fly(maneuver, picture)
        command.set_throttle(throttle_value)
        decision_text = f"{action_name} · {throttle_name}"
        pilot_decision = PilotDecision(
            command,
            state="AGENT",
            phase=maneuver.phase,
            decision=decision_text,
            insight=self.insight,
        )
        if self.is_fire_requested and self.can_fire_now(picture):
            self._pending_launch = (picture.time_s, launch_record(picture))
            pilot_decision.fire_target_id = picture.enemy_id
            pilot_decision.decision = f"{decision_text} + FIRE ({picture.range_3d_nm:.1f} NM)"
        self.is_fire_requested = False
        return pilot_decision

    def on_step(self, picture):
        if self._pending_launch is not None:
            launch_time_s, launch = self._pending_launch
            if has_launch_accepted(picture):
                self.launches.append(launch)
                self.last_launch_time_s = launch_time_s
                self.fire_request_streak = 0
            self._pending_launch = None

    def is_maneuver_satisfied(self, picture):
        _, maneuver = self.actions[self.action]
        return maneuver.status(picture) in (SATISFIED, DONE)
