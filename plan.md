# Plan: VLM Robot Navigator — Laptop Prototype (vlmrobotv1)

## TL;DR
Python laptop layer: USB webcam → background VLM API call every 2s → smooth rotating direction arrow overlaid on live camera feed. Waypoints loaded from YAML config. VLM owns state machine transitions. Swappable VLM abstraction. Robot callback stub (`on_decision`) for later integration.

---

## Decisions (all locked from interview)

### Input
- Camera: USB webcam, OpenCV default resolution
- Config: `config.yaml` — `destination` string + `waypoints: [{landmark, action}]` (linear, no branching)
- API key: `.env` via `python-dotenv`
- VLM: swappable abstraction (default: Gemini 2.0 Flash)

### VLM Call Contract
- Fired every 2s from background thread
- Payload: JPEG frame + full waypoint list (all, so VLM can lookahead) + rolling history log (1-line/call, cap 10)
- Response: JSON `{ "angle": 0-360, "state": STATE, "obstacle": null | "description", "lookahead_hint": "string" }`
- States: MOVING_STRAIGHT | APPROACHING_WAYPOINT | WAYPOINT_REACHED | ARRIVED | UNCERTAIN

### Waypoint Confirmation (Debounce)
- VLM must return `WAYPOINT_REACHED` on **3 consecutive calls** to advance the waypoint index
- Counter tolerates **1 miss**: only resets if 2 consecutive non-REACHED calls appear
- This prevents false positives from a single glance at a similar-looking object
- ARRIVED → stop loop, path band turns solid green briefly then clears
- UNCERTAIN → VLM uses history + visible free space to suggest direction or output angle=null (STOP)

### History
- 1-line summary appended after every VLM call: `[WP1 PASSED] Saw printer, turned right. Now heading to wall.`
- Capped at 10 entries (oldest dropped)

### Display
- Single OpenCV window: camera feed + overlays
- **Path trajectory** (replaces arrow): filled perspective trapezoid band, like lane guidance
  - Segment 1 (solid, green/yellow/red): immediate path synthesized from current angle
  - Segment 2 (dashed, dimmer): lookahead segment that bends toward next waypoint's action
  - Color: green=clear, yellow=obstacle warning, red=blocked/STOP
  - Angle-driven synthesis: VLM outputs angle (0–360°), display computes curve geometry — VLMs don't output pixel coords reliably
  - Path smoothly lerps between angle updates
- Status text: current waypoint name, current state
- Obstacle warning text (does NOT override path color logic beyond yellow/red)

### Threading
- Main thread: camera capture + display loop (always live, full FPS)
- Background thread: API call every 2s, writes to shared state (threading.Lock)

### Robot Interface
- `on_decision(angle: float, state: str, obstacle: str | None)` callback stub
- Caller passes their own function; default is a no-op
- No actual robot code in this prototype

---

## File Structure
```
vlmrobotv1/
  main.py              # entry point, wires everything, starts threads
  config.yaml          # destination + waypoints
  .env                 # VLM_API_KEY (not committed)
  requirements.txt
  navigator/
    __init__.py
    state_machine.py   # WaypointStateMachine, HistoryLog, SharedNavigationState
    vlm_client.py      # abstract VLMClient + GeminiClient impl
    display.py         # OpenCV rendering: arrow lerp, overlays
    camera.py          # OpenCV VideoCapture wrapper
```

---

## Steps

### Phase 1 — Scaffold
1. `requirements.txt`: `opencv-python`, `google-generativeai`, `python-dotenv`, `PyYAML`
2. `.env.template` with `VLM_API_KEY=your_key_here`
3. `config.yaml` schema with example pantry mission

### Phase 2 — Camera + Display (no VLM)
4. `camera.py`: `CameraCapture` class, yields BGR frames via `.read_frame()`
5. `display.py`: renders frame, draws arrow at static 0°, writes placeholder status text
6. **Verify**: window opens, camera feed live, static arrow visible

### Phase 3 — VLM Client
7. `vlm_client.py`: `VLMClient` abstract base + `GeminiClient` implementing `.query(frame_bytes, waypoints, history) -> dict`
8. Prompt engineering: system role, full waypoint list, history, JSON output schema
9. Response parser: extract and validate JSON fields

### Phase 4 — State Machine
10. `state_machine.py`: `WaypointStateMachine` tracks index + history log (cap 10)
11. `on_vlm_response(response_dict)` → advance index on WAYPOINT_REACHED, stop on ARRIVED, hold on UNCERTAIN
12. `SharedNavigationState` dataclass: `angle`, `state`, `obstacle`, `lookahead_hint`, `current_waypoint`

### Phase 5 — Integration
13. `main.py`: start `CameraCapture`, start background API thread, display loop reads `SharedNavigationState`
14. Arrow smooth lerp in `display.py`: `current_angle = lerp(current_angle, target_angle, alpha=0.2)` each frame
15. Wire `on_decision` stub callback into main loop

### Phase 6 — Verification walkthrough
16. Walk test scenario: printer mock label → wall → destination area
17. Check: arrow updates every ~2s, smooth rotation, state text transitions
18. Check: obstacle warning text appears, arrow unchanged
19. Check: missing API key → clean error, no crash
20. Check: UNCERTAIN state → arrow holds last direction (or shows STOP if null)

---

## Verification Commands
1. `pip install -r requirements.txt`
2. `python main.py` → window opens, arrow visible
3. Point at printed "PRINTER" sign → APPROACHING_WAYPOINT → WAYPOINT_REACHED
4. Cover lens → UNCERTAIN state shown
5. Remove `VLM_API_KEY` from `.env` → graceful error message

---

## Scope
**In**: laptop prototype, USB webcam, YAML config, VLM abstraction, smooth arrow overlay, robot callback stub
**Out**: robot control, ROS2, WebRTC, branching paths, obstacle arrow override, multi-camera
