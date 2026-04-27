import os
import sys
import time
import threading

import cv2
import yaml
from dotenv import load_dotenv

from navigator.camera import CameraCapture
from navigator.state_machine import (
    WaypointStateMachine,
    HistoryLog,
    SharedNavigationState,
    MOVING_STRAIGHT,
    UNCERTAIN,
)
from navigator.vlm_client import load_client_from_env, VLMClient
from navigator.display import (
    draw_path_trajectory,
    draw_status_overlay,
    lerp_angle,
    ACTION_ANGLES,
)

FRAME_INTERVAL = 2.0  # seconds between VLM API calls


def on_decision(angle: float | None, state: str, obstacle: str | None) -> None:
    """
    Robot callback stub — called after every VLM decision.
    Replace this body with your motor controller logic when moving to the robot.

    Args:
        angle:    Heading in degrees (0=forward, 90=right, 270=left), or None = STOP.
        state:    Navigation state string (e.g. 'MOVING_STRAIGHT', 'ARRIVED').
        obstacle: Short description of detected obstacle, or None if clear.
    """
    pass  # no-op for laptop prototype


def _vlm_worker(
    camera: CameraCapture,
    client: VLMClient,
    state_machine: WaypointStateMachine,
    shared: SharedNavigationState,
    lock: threading.Lock,
    waypoints: list,
    destination: str,
    history: HistoryLog,
    stop_event: threading.Event,
) -> None:
    """Background thread: captures a frame every FRAME_INTERVAL seconds and queries the VLM."""
    while not stop_event.is_set():
        t_start = time.monotonic()

        frame = camera.read_frame()
        if frame is None:
            time.sleep(0.1)
            continue

        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            continue

        with lock:
            current_idx = shared.current_waypoint_index
            is_finished = shared.finished

        if is_finished:
            stop_event.wait(timeout=FRAME_INTERVAL)
            continue

        try:
            response = client.query(
                frame_bytes=buf.tobytes(),
                waypoints=waypoints,
                history_text=history.as_text(),
                current_wp_index=current_idx,
                destination=destination,
            )
        except Exception as exc:
            print(f"[VLM ERROR] {exc}", file=sys.stderr)
            response = {
                "angle": None,
                "state": "UNCERTAIN",
                "obstacle": None,
                "lookahead_hint": "",
            }

        state_machine.on_vlm_response(response)

        # Fire robot callback with the latest state
        with lock:
            on_decision(shared.angle, shared.state, shared.obstacle)

        elapsed = time.monotonic() - t_start
        stop_event.wait(timeout=max(0.0, FRAME_INTERVAL - elapsed))


def main() -> None:
    load_dotenv()

    # --- Load config ---
    config_path = os.path.join(os.path.dirname(__file__), "config.yaml")
    if not os.path.exists(config_path):
        print("[ERROR] config.yaml not found next to main.py")
        sys.exit(1)
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    destination: str = config["destination"]
    waypoints: list = config["waypoints"]
    camera_index: int = config.get("camera_index", 0)

    # --- Init VLM client ---
    try:
        client = load_client_from_env()
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        sys.exit(1)

    # --- Init camera ---
    try:
        camera = CameraCapture(index=camera_index)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}")
        sys.exit(1)

    # --- Init state ---
    lock = threading.Lock()
    history = HistoryLog(max_entries=10)
    shared = SharedNavigationState()
    state_machine = WaypointStateMachine(
        waypoints=waypoints,
        history=history,
        shared_state=shared,
        lock=lock,
    )

    # --- Start background VLM worker ---
    stop_event = threading.Event()
    worker = threading.Thread(
        target=_vlm_worker,
        args=(
            camera, client, state_machine, shared, lock,
            waypoints, destination, history, stop_event,
        ),
        daemon=True,
    )
    worker.start()

    print(f"[Navigator] Goal      : {destination}")
    print(f"[Navigator] Waypoints : {' → '.join(wp['landmark'] for wp in waypoints)}")
    print("[Navigator] Controls  : 'q' quit | 'r' reset mission")

    display_angle = 0.0   # smoothly rendered angle (lerped every frame)

    while True:
        frame = camera.read_frame()
        if frame is None:
            time.sleep(0.01)
            continue

        # Read shared state atomically
        with lock:
            target_angle = shared.angle        # float | None from VLM
            state = shared.state
            obstacle = shared.obstacle
            lookahead_hint = shared.lookahead_hint
            wp_index = shared.current_waypoint_index
            wp_name = shared.current_waypoint_name

        # Lerp display angle toward VLM target; hold last value if VLM says None
        if target_angle is not None:
            display_angle = lerp_angle(display_angle, target_angle, alpha=0.15)

        # Pass None to display when UNCERTAIN with no safe angle → draws red STOP band
        draw_angle = (
            None
            if state == UNCERTAIN and target_angle is None
            else display_angle
        )

        # Lookahead: action of the *next* waypoint after the current one
        next_idx = wp_index + 1
        lookahead_action = (
            waypoints[next_idx]["action"] if next_idx < len(waypoints) else None
        )

        # --- Render ---
        frame = draw_path_trajectory(
            frame=frame,
            display_angle=draw_angle,
            state=state,
            obstacle=obstacle,
            lookahead_action=lookahead_action,
        )
        frame = draw_status_overlay(
            frame=frame,
            state=state,
            waypoint_name=wp_name,
            waypoint_index=wp_index,
            total_waypoints=len(waypoints),
            obstacle=obstacle,
            lookahead_hint=lookahead_hint,
        )

        cv2.imshow("VLM Navigator", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("r"):
            with lock:
                shared.current_waypoint_index = 0
                shared.current_waypoint_name = waypoints[0]["landmark"] if waypoints else ""
                shared.state = MOVING_STRAIGHT
                shared.obstacle = None
                shared.lookahead_hint = ""
                shared.angle = 0.0
                shared.finished = False
            history.clear()
            state_machine.reset()
            display_angle = 0.0
            print("[Navigator] Mission reset.")

    stop_event.set()
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
