import abc
import json
import os
import re
from typing import Optional

SYSTEM_PROMPT = """You are a robot navigation assistant. You analyze live camera frames and guide a robot through a sequence of waypoints to reach a destination.

INPUT you receive each call:
- A camera frame (JPEG image)
- Destination name
- Full ordered waypoint list (each with a landmark name, description, and action)
- Which waypoint is currently being sought (CURRENT)
- Navigation history log (what the robot has seen and done)

OUTPUT — strict JSON only, no other text, no markdown fences:
{
  "angle": <number 0-359 or null>,
  "state": "<STATE>",
  "obstacle": "<short description or null>",
  "lookahead_hint": "<one sentence about what to prepare for next>"
}

ANGLE CONVENTION (degrees, clockwise from straight ahead):
  0   = straight ahead (forward)
  45  = forward-right diagonal
  90  = turn right
  135 = sharp right-back
  180 = reverse / turn around
  225 = sharp left-back
  270 = turn left
  315 = forward-left diagonal
  null = no safe direction — STOP

STATES:
  MOVING_STRAIGHT      — heading toward current landmark; landmark not yet clearly visible
  APPROACHING_WAYPOINT — current landmark is visible and the robot is getting closer
  WAYPOINT_REACHED     — landmark is clearly, prominently visible and the robot should act now
  ARRIVED              — final destination reached after all waypoints are confirmed
  UNCERTAIN            — cannot determine safe direction; use history to reason about free space

RULES:
- Be conservative with WAYPOINT_REACHED: only return it if you are ≥90% confident the correct landmark is clearly in frame and close. False positives waste turns.
- WAYPOINT_REACHED must be returned 3 times in a row before the system advances — do not be stingy, but be accurate.
- Watch for obstacles: glass walls/doors (look for reflections, door frames, meeting room signs), office chairs, desk legs, benches, people.
- If an obstacle is detected, describe it in the obstacle field. Adjust angle away from the obstacle even if the target landmark is in that direction.
- UNCERTAIN: use history to infer where free space is. Only use angle=null if truly no path is visible.
- lookahead_hint: describe what to look for AFTER the current waypoint (the next landmark or the destination).
- Output ONLY the JSON object. No extra explanation."""


class VLMClient(abc.ABC):
    @abc.abstractmethod
    def query(
        self,
        frame_bytes: bytes,
        waypoints: list,
        history_text: str,
        current_wp_index: int,
        destination: str,
    ) -> dict:
        ...


class GeminiClient(VLMClient):
    def __init__(self, api_key: str, model_name: str = "gemini-2.0-flash") -> None:
        from google import genai
        self._client = genai.Client(api_key=api_key)
        self._model = model_name

    def query(
        self,
        frame_bytes: bytes,
        waypoints: list,
        history_text: str,
        current_wp_index: int,
        destination: str,
    ) -> dict:
        from google import genai
        from google.genai import types

        user_text = _build_user_prompt(
            waypoints=waypoints,
            current_wp_index=current_wp_index,
            destination=destination,
            history_text=history_text,
        )

        response = self._client.models.generate_content(
            model=self._model,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.1,
            ),
            contents=[
                types.Part.from_text(user_text),
                types.Part.from_bytes(data=frame_bytes, mime_type="image/jpeg"),
            ],
        )
        return _parse_response(response.text)


def _build_user_prompt(
    waypoints: list,
    current_wp_index: int,
    destination: str,
    history_text: str,
) -> str:
    lines: list[str] = []
    for i, wp in enumerate(waypoints):
        if i < current_wp_index:
            tag = "[DONE]      "
        elif i == current_wp_index:
            tag = "[CURRENT >>>]"
        else:
            tag = "[PENDING]   "
        desc = wp.get("description", "")
        desc_suffix = f" — {desc}" if desc else ""
        lines.append(
            f"  {tag} WP{i + 1}: landmark='{wp['landmark']}'"
            f"{desc_suffix}, then: {wp['action']}"
        )

    next_idx = current_wp_index + 1
    if next_idx < len(waypoints):
        nxt = waypoints[next_idx]
        lookahead = (
            f"LOOKAHEAD: After current waypoint, look for "
            f"'{nxt['landmark']}' and execute '{nxt['action']}'."
        )
    else:
        lookahead = (
            f"LOOKAHEAD: After current waypoint, the destination "
            f"'{destination}' should be reachable."
        )

    return (
        f"DESTINATION: {destination}\n\n"
        f"WAYPOINTS:\n{chr(10).join(lines)}\n\n"
        f"{lookahead}\n\n"
        f"HISTORY (oldest first):\n{history_text}\n\n"
        f"Analyze the camera frame attached and respond with JSON only."
    )


def _parse_response(text: str) -> dict:
    text = text.strip()
    # Strip markdown code fences if the model ignores the instruction
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s*```\s*$", "", text, flags=re.MULTILINE)
    text = text.strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*?\}", text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
            except json.JSONDecodeError:
                return _fallback()
        else:
            return _fallback()

    valid_states = {
        "MOVING_STRAIGHT",
        "APPROACHING_WAYPOINT",
        "WAYPOINT_REACHED",
        "ARRIVED",
        "UNCERTAIN",
    }
    state = data.get("state", "UNCERTAIN")
    if state not in valid_states:
        state = "UNCERTAIN"

    angle: Optional[float] = data.get("angle")
    if angle is not None:
        try:
            angle = float(angle) % 360.0
        except (TypeError, ValueError):
            angle = None

    return {
        "angle": angle,
        "state": state,
        "obstacle": data.get("obstacle") or None,
        "lookahead_hint": str(data.get("lookahead_hint", "")),
    }


def _fallback() -> dict:
    return {"angle": None, "state": "UNCERTAIN", "obstacle": None, "lookahead_hint": ""}


def load_client_from_env() -> VLMClient:
    api_key = os.getenv("VLM_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "VLM_API_KEY not found. Copy .env.template to .env and fill in your key."
        )
    model = os.getenv("VLM_MODEL", "gemini-2.0-flash")
    return GeminiClient(api_key=api_key, model_name=model)
