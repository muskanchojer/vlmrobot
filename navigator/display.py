import math
from typing import Optional

import cv2
import numpy as np

# BGR colors
_GREEN = (50, 200, 50)
_YELLOW = (0, 180, 255)   # orange-yellow in BGR
_RED = (50, 50, 210)
_GREY = (155, 155, 155)

_STATE_COLORS: dict[str, tuple[int, int, int]] = {
    "MOVING_STRAIGHT": _GREEN,
    "APPROACHING_WAYPOINT": _GREEN,
    "WAYPOINT_REACHED": _GREEN,
    "ARRIVED": _GREEN,
    "UNCERTAIN": _RED,
}

# Maps waypoint action strings → heading angle (degrees)
ACTION_ANGLES: dict[str, float] = {
    "turn_right": 90.0,
    "turn_left": 270.0,
    "go_straight": 0.0,
    "stop": 0.0,
    "turn_back": 180.0,
}


def lerp_angle(current: float, target: float, alpha: float) -> float:
    """Smooth interpolation between two angles, taking the shortest arc."""
    diff = ((target - current + 180.0) % 360.0) - 180.0
    return (current + alpha * diff) % 360.0


def _trapezoid(
    cx: int,
    bottom_y: int,
    top_y: int,
    near_hw: int,
    far_hw: int,
    x_shift: float,
) -> np.ndarray:
    """
    Build a perspective-correct trapezoid (4 vertices, clockwise).
    cx       : horizontal center at the base
    bottom_y : y of the near (wide) edge
    top_y    : y of the far (narrow) edge
    near_hw  : half-width at the near edge
    far_hw   : half-width at the far edge
    x_shift  : lateral shift of the far edge (positive = right)
    """
    return np.array(
        [
            [cx - near_hw, bottom_y],                        # near-left
            [cx + near_hw, bottom_y],                        # near-right
            [int(cx + x_shift + far_hw), top_y],             # far-right
            [int(cx + x_shift - far_hw), top_y],             # far-left
        ],
        dtype=np.int32,
    )


def draw_path_trajectory(
    frame: np.ndarray,
    display_angle: Optional[float],
    state: str,
    obstacle: Optional[str],
    lookahead_action: Optional[str],
) -> np.ndarray:
    """
    Overlay a lane-guidance path band on the frame.

    Segment 1 (solid)   — immediate path from bottom to mid-frame, colored by state.
    Segment 2 (dashed)  — lookahead extension from mid-frame to upper frame,
                          blended toward the next waypoint's action angle.
    """
    h, w = frame.shape[:2]
    cx = w // 2

    # --- Choose color ---
    if state == "UNCERTAIN" or display_angle is None:
        color = _RED
        draw_angle = 0.0   # straight red STOP band
    elif obstacle:
        color = _YELLOW
        draw_angle = display_angle
    else:
        color = _STATE_COLORS.get(state, _GREEN)
        draw_angle = display_angle

    angle_rad = math.radians(draw_angle)

    # --- Segment 1: solid near corridor ---
    # Covers from bottom of frame to ~45% height
    mid_y = int(h * 0.45)
    # sin(0)=0 straight, sin(90)=+1 right, sin(270)=-1 left
    x_shift_mid = math.sin(angle_rad) * cx * 0.55
    seg1 = _trapezoid(cx, bottom_y=h, top_y=mid_y, near_hw=72, far_hw=26, x_shift=x_shift_mid)

    # --- Segment 2: lookahead extension ---
    show_lookahead = (
        lookahead_action is not None
        and state not in ("ARRIVED", "UNCERTAIN")
        and display_angle is not None
    )
    seg2: Optional[np.ndarray] = None
    if show_lookahead:
        lookahead_angle = ACTION_ANGLES.get(lookahead_action, 0.0)  # type: ignore[arg-type]
        # Blend: near end continues in draw_angle, far end bends toward lookahead
        blended_angle = draw_angle * 0.25 + lookahead_angle * 0.75
        blended_rad = math.radians(blended_angle)
        top_y = int(h * 0.12)
        x_shift_top = math.sin(blended_rad) * cx * 0.80
        seg2 = _trapezoid(cx, bottom_y=mid_y, top_y=top_y, near_hw=26, far_hw=10, x_shift=x_shift_top)

    # --- Composite with transparency ---
    overlay = frame.copy()
    cv2.fillPoly(overlay, [seg1], color)
    if seg2 is not None:
        cv2.fillPoly(overlay, [seg2], _GREY)
    frame = cv2.addWeighted(overlay, 0.42, frame, 0.58, 0)

    # Crisp outline on the solid segment
    cv2.polylines(frame, [seg1], isClosed=True, color=color, thickness=2)

    return frame


def draw_status_overlay(
    frame: np.ndarray,
    state: str,
    waypoint_name: str,
    waypoint_index: int,
    total_waypoints: int,
    obstacle: Optional[str],
    lookahead_hint: str,
) -> np.ndarray:
    """Render a semi-transparent status bar at the bottom of the frame."""
    h, w = frame.shape[:2]
    bar_h = 88

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.58, frame, 0.42, 0)

    state_color = {
        "MOVING_STRAIGHT": (80, 220, 80),
        "APPROACHING_WAYPOINT": (80, 220, 80),
        "WAYPOINT_REACHED": (80, 220, 80),
        "ARRIVED": (80, 220, 80),
        "UNCERTAIN": (60, 60, 210),
    }.get(state, (200, 200, 200))

    y0 = h - bar_h + 22
    cv2.putText(frame, f"STATE: {state}", (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.60, state_color, 2)

    if waypoint_name and waypoint_name != "ARRIVED":
        wp_text = f"WP {waypoint_index + 1}/{total_waypoints}: seeking '{waypoint_name}'"
    else:
        wp_text = "ARRIVED — destination reached"
    cv2.putText(frame, wp_text, (10, y0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1)

    bottom_text = ""
    bottom_color: tuple[int, int, int] = (200, 200, 200)
    if obstacle:
        bottom_text = f"OBSTACLE: {obstacle[:65]}"
        bottom_color = (50, 165, 255)
    elif lookahead_hint:
        bottom_text = f"NEXT: {lookahead_hint[:70]}"

    if bottom_text:
        cv2.putText(
            frame, bottom_text, (10, y0 + 52),
            cv2.FONT_HERSHEY_SIMPLEX, 0.46, bottom_color, 1,
        )

    return frame
