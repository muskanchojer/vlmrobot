import threading
from dataclasses import dataclass, field
from typing import Optional

MOVING_STRAIGHT = "MOVING_STRAIGHT"
APPROACHING_WAYPOINT = "APPROACHING_WAYPOINT"
WAYPOINT_REACHED = "WAYPOINT_REACHED"
ARRIVED = "ARRIVED"
UNCERTAIN = "UNCERTAIN"


@dataclass
class SharedNavigationState:
    angle: Optional[float] = 0.0
    state: str = MOVING_STRAIGHT
    obstacle: Optional[str] = None
    lookahead_hint: str = ""
    current_waypoint_index: int = 0
    current_waypoint_name: str = ""
    finished: bool = False


class HistoryLog:
    def __init__(self, max_entries: int = 10) -> None:
        self._entries: list[str] = []
        self._max = max_entries

    def append(self, line: str) -> None:
        self._entries.append(line)
        if len(self._entries) > self._max:
            self._entries.pop(0)

    def clear(self) -> None:
        self._entries.clear()

    def as_text(self) -> str:
        return "\n".join(self._entries) if self._entries else "(no history yet)"


class WaypointStateMachine:
    _CONFIRM_THRESHOLD = 3      # consecutive WAYPOINT_REACHED calls to advance
    _MISS_RESET_THRESHOLD = 2   # consecutive non-REACHED calls to reset counter

    def __init__(
        self,
        waypoints: list,
        history: HistoryLog,
        shared_state: SharedNavigationState,
        lock: threading.Lock,
    ) -> None:
        self._waypoints = waypoints
        self._history = history
        self._shared = shared_state
        self._lock = lock
        self._confirm_count = 0
        self._miss_count = 0
        if waypoints:
            with lock:
                self._shared.current_waypoint_name = waypoints[0]["landmark"]

    def reset(self) -> None:
        self._confirm_count = 0
        self._miss_count = 0

    def on_vlm_response(self, response: dict) -> None:
        vlm_state: str = response.get("state", UNCERTAIN)
        angle: Optional[float] = response.get("angle")
        obstacle: Optional[str] = response.get("obstacle") or None
        lookahead_hint: str = response.get("lookahead_hint", "")

        with self._lock:
            idx = self._shared.current_waypoint_index

        # --- Debounce: accumulate consecutive WAYPOINT_REACHED confirmations ---
        if vlm_state == WAYPOINT_REACHED:
            self._confirm_count += 1
            self._miss_count = 0
        elif vlm_state == ARRIVED:
            pass  # handled immediately below
        else:
            self._miss_count += 1
            if self._miss_count >= self._MISS_RESET_THRESHOLD:
                self._confirm_count = 0
                self._miss_count = 0

        # --- Advance waypoint once confirmed ---
        if self._confirm_count >= self._CONFIRM_THRESHOLD:
            self._confirm_count = 0
            self._miss_count = 0
            if idx < len(self._waypoints):
                wp = self._waypoints[idx]
                self._history.append(
                    f"[WP{idx + 1} PASSED] Reached '{wp['landmark']}', "
                    f"executing: {wp['action']}."
                )
            idx += 1
            vlm_state = MOVING_STRAIGHT  # reset state for new waypoint

        # --- Check arrival ---
        if vlm_state == ARRIVED or idx >= len(self._waypoints):
            self._history.append("[MISSION COMPLETE] Arrived at destination.")
            with self._lock:
                self._shared.state = ARRIVED
                self._shared.angle = angle
                self._shared.obstacle = obstacle
                self._shared.lookahead_hint = lookahead_hint
                self._shared.current_waypoint_index = idx
                self._shared.current_waypoint_name = "ARRIVED"
                self._shared.finished = True
            return

        # --- Normal state update ---
        next_name = self._waypoints[idx]["landmark"] if idx < len(self._waypoints) else ""
        with self._lock:
            self._shared.state = vlm_state
            self._shared.angle = angle
            self._shared.obstacle = obstacle
            self._shared.lookahead_hint = lookahead_hint
            self._shared.current_waypoint_index = idx
            self._shared.current_waypoint_name = next_name
