"""1-layer Direct Vision + native AX computer-use brain with async streaming command dispatch."""
from __future__ import annotations

import queue
import re
import subprocess
import sys
import threading
import time

from . import llm, policy
from .config import Config
from .tools import killswitch, native_ax, screen_watcher, ui_controller

_DIRECT_SYSTEM_PROMPT = """You are Jarvis, a fast macOS computer-use agent. You see the attached screenshot AND a list of Accessibility elements (#N).
Reply with command lines ONLY: one command per line, no prose, no numbering, no markdown, no code fences.

Coordinates X Y are on a 0-1000 normalized grid over the screenshot (0 0 = top-left, 1000 1000 = bottom-right).

Commands:
open "App or URL"              (open/focus any Mac app or URL, e.g. open "Brave Browser", open "Spotify")
press #N                       (instant pointer-independent click on AX element #N — prefer when in list!)
type #N "text"                 (focus AX element #N and type text)
move X Y  |  move #N           (hover mouse over X Y or #N to reveal hover-only buttons/menus)
click X Y [left|right]         (click pixel X Y)
double X Y  |  double #N       (double-click to open/play a track, file, or row)
drag X1 Y1 X2 Y2               (drag from X1 Y1 to X2 Y2 — resize/tile windows, sliders, drawing)
scroll X Y DY                  (DY > 0 scrolls down, DY < 0 scrolls up)
type "text"                    (type into currently focused field)
press KEY[+KEY]                (e.g. press cmd+t, press cmd+l, press return, press cmd+shift+/)
wait MS                        (max 3000)
say "short reply"              (brief status or answer to user)
done "short summary"           (task is complete)

How to handle ANY macOS task without special tools:
- Start with the single most useful command immediately; emit 1-4 confident lines, then stop for a fresh frame.
- Use macOS menus via keyboard: press cmd+shift+/ to open the Help menu search, type the menu item name (e.g. "Tile Window to Left of Screen", "Tile Window to Right of Screen", "New Private Window"), then press down and press return!
- For Split View / side-by-side windows: open App 1, use cmd+shift+/ -> "Tile Window to Left of Screen" (or hover the green window button at top-left), then open App 2 and tile right!
- For hover-only buttons (e.g. Spotify song play triangle): either `double X Y` on the song title row OR `move X Y` to hover first so the play button appears on the next frame.
- Never send messages, delete files, or buy/pay unless explicitly requested.
- End with `done "summary"` as soon as the screenshot confirms the task is finished.
"""

_LINE_PREFIX = re.compile(r"^[\s\-*•>\d.)`]+")
_QUOTED = re.compile(r'"((?:[^"\\]|\\.)*)"|\'((?:[^\'\\]|\\.)*)\'')


def _unquote(s: str) -> str:
    s = (s or "").strip()
    m = _QUOTED.search(s)
    if m:
        val = m.group(1) if m.group(1) is not None else m.group(2)
        return val.replace('\\"', '"').replace("\\n", "\n")
    return s.strip('"\' ')


def _scale(val: float, max_dim: int) -> int:
    return max(0, min(max_dim, round((val / 1000.0) * max_dim)))


def parse_universal_line(
    line: str,
    ax_map: dict[int, dict],
    sw: int,
    sh: int,
) -> tuple[str, dict | str | None]:
    """Parse one Freefall-style universal command line into ('cmd'|'done'|'say'|'blocked'|'noop', payload)."""
    raw = _LINE_PREFIX.sub("", (line or "").strip()).rstrip("`").strip()
    if not raw or raw.startswith("#"):
        return "noop", None
    # Accept function-call style like `click(250, 400)` or `type("hello")`
    m_fn = re.match(r"^([a-z_]+)\s*\((.*)\)\s*$", raw, re.I)
    if m_fn:
        raw = f"{m_fn.group(1)} {m_fn.group(2).replace(',', ' ')}"
    parts = raw.split(None, 1)
    verb = parts[0].lower().rstrip(":")
    rest = parts[1].strip() if len(parts) > 1 else ""

    aliases = {
        "hover": "move", "mouse_move": "move", "dblclick": "double", "double_click": "double",
        "hotkey": "press", "key": "press", "write": "type", "sleep": "wait", "finish": "done",
    }
    verb = aliases.get(verb, verb)

    if verb == "done":
        return "done", _unquote(rest) or "Done."
    if verb == "say":
        return "say", _unquote(rest)
    if verb == "open" and rest:
        return "cmd", {"op": "open", "target": _unquote(rest)}
    if verb == "wait" and rest:
        nums = re.findall(r"\d+(?:\.\d+)?", rest)
        ms = min(3000.0, float(nums[0])) if nums else 500.0
        return "cmd", {"op": "wait", "sec": ms / 1000.0 if ms > 10 else ms}

    # Element-ID commands: press #N, click #N, double #N, move #N, type #N "text"
    m_el = re.match(r"^#(\d+)\b(.*)$", rest)
    if m_el and verb in ("press", "click", "double", "move", "type"):
        eid = int(m_el.group(1))
        tail = m_el.group(2).strip()
        el = ax_map.get(eid)
        if not el:
            return "noop", None
        lbl = str(el.get("label") or "")
        if verb in ("press", "click", "double"):
            blocked = policy.is_sensitive_ui_action("click", lbl)
            if blocked:
                return "blocked", blocked
            return "cmd", {
                "op": "double" if verb == "double" else "click",
                "x": int(el["x"]),
                "y": int(el["y"]),
                "ax_id": el.get("ax_id"),
                "label": lbl,
            }
        if verb == "move":
            return "cmd", {"op": "move", "x": int(el["x"]), "y": int(el["y"]), "label": lbl}
        if verb == "type":
            txt = _unquote(tail)
            if not txt:
                return "noop", None
            return "cmd", {
                "op": "type_at",
                "x": int(el["x"]),
                "y": int(el["y"]),
                "ax_id": el.get("ax_id"),
                "text": txt,
            }

    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", rest)]

    if verb == "move" and len(nums) >= 2:
        return "cmd", {"op": "move", "x": _scale(nums[0], sw), "y": _scale(nums[1], sh)}

    if verb in ("click", "double") and len(nums) >= 2:
        is_right = "right" in rest.lower()
        px, py = _scale(nums[0], sw), _scale(nums[1], sh)
        # Coordinate-proximity safety check against nearby AX elements (within 28px)
        for el in ax_map.values():
            try:
                if abs(int(el.get("x", -999)) - px) <= 28 and abs(int(el.get("y", -999)) - py) <= 28:
                    blocked = policy.is_sensitive_ui_action("click", str(el.get("label") or ""))
                    if blocked:
                        return "blocked", blocked
            except Exception:
                pass
        return "cmd", {
            "op": "double" if verb == "double" else "click",
            "x": px,
            "y": py,
            "right": is_right,
        }

    if verb == "drag" and len(nums) >= 4:
        return "cmd", {
            "op": "drag",
            "x1": _scale(nums[0], sw), "y1": _scale(nums[1], sh),
            "x2": _scale(nums[2], sw), "y2": _scale(nums[3], sh),
        }

    if verb == "scroll" and len(nums) >= 3:
        dy = int(nums[3] if len(nums) >= 4 else nums[2])
        return "cmd", {"op": "scroll", "x": _scale(nums[0], sw), "y": _scale(nums[1], sh), "dy": dy}

    if verb == "type" and rest:
        txt = _unquote(rest)
        if txt:
            return "cmd", {"op": "type", "text": txt}

    if verb == "press" and rest:
        key_map = {"cmd": "command", "ctrl": "ctrl", "control": "ctrl", "opt": "option", "alt": "option", "return": "enter", "esc": "esc"}
        keys = [key_map.get(k.strip().lower(), k.strip().lower()) for k in re.split(r"[+,\s]+", rest) if k.strip()]
        if keys:
            return "cmd", {"op": "press", "keys": keys}

    return "noop", None


def _execute_cmd(cmd: dict) -> str:
    """Execute one universal primitive via native Quartz/AX APIs (marking synthetic events for takeover guard)."""
    import pyautogui

    op = cmd["op"]
    if Config.UI_DRY_RUN:
        print(f"[direct-dry] {cmd}", file=sys.stderr)
        return f"[dry-run] {op}"

    killswitch.mark_synthetic_event()
    if op == "open":
        target = str(cmd["target"])
        if target.startswith(("http://", "https://")):
            front = ui_controller.front_app()
            if ui_controller._is_browser_app(front):
                from .tools.system import resolve_app
                res_b = resolve_app(front)
                b_app = res_b[0] if res_b else front
                subprocess.Popen(["open", "-a", b_app, target], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                subprocess.Popen(["open", target], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(0.45)
        elif target.startswith(("mailto:", "spotify:")):
            subprocess.Popen(["open", target], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(0.45)
        else:
            from .tools.system import open_app, resolve_app
            resolved = resolve_app(target)
            open_app(target)
            if resolved:
                want = resolved[0].lower().replace(".app", "").strip()
                deadline = time.monotonic() + 1.5
                while want and time.monotonic() < deadline and want not in ui_controller.front_app():
                    time.sleep(0.08)
            else:
                time.sleep(0.5)
            time.sleep(0.15)
        screen_watcher.invalidate()
        return f"Opened {target}"

    if op == "move":
        x, y = int(cmd["x"]), int(cmd["y"])
        ui_controller._show_virtual_cursor(x, y, f"Hover {cmd.get('label', '')}".strip())
        try:
            import Quartz
            ev = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventMouseMoved, (float(x), float(y)), Quartz.kCGMouseButtonLeft)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
        except Exception:
            pyautogui.moveTo(x, y)
        time.sleep(0.12)  # let hover-only buttons appear
        return f"Hovered ({x},{y})"

    if op in ("click", "double"):
        x, y = int(cmd["x"]), int(cmd["y"])
        is_double = op == "double"
        is_right = bool(cmd.get("right"))
        ui_controller._show_virtual_cursor(x, y, "Double-click" if is_double else "Right-click" if is_right else "Click")
        ax_id = cmd.get("ax_id")
        if Config.UI_BACKGROUND_MODE and ax_id and not is_double and not is_right and native_ax.ax_press(int(ax_id)):
            screen_watcher.invalidate()
            return f"Clicked #{ax_id} [bg]"
        native_ax.fast_click(x, y, double=is_double, right=is_right)
        screen_watcher.invalidate()
        return f"{'Double-clicked' if is_double else 'Clicked'} ({x},{y})"

    if op == "drag":
        x1, y1, x2, y2 = int(cmd["x1"]), int(cmd["y1"]), int(cmd["x2"]), int(cmd["y2"])
        ui_controller._show_virtual_cursor(x2, y2, "Drag")
        pyautogui.moveTo(x1, y1)
        pyautogui.dragTo(x2, y2, duration=0.25, button="left")
        screen_watcher.invalidate()
        return f"Dragged ({x1},{y1})->({x2},{y2})"

    if op == "scroll":
        x, y, dy = int(cmd["x"]), int(cmd["y"]), int(cmd["dy"])
        pyautogui.moveTo(x, y)
        pyautogui.scroll(-max(1, abs(dy) // 25) if dy > 0 else max(1, abs(dy) // 25))
        screen_watcher.invalidate()
        return f"Scrolled {dy}"

    if op == "type_at":
        x, y, txt = int(cmd["x"]), int(cmd["y"]), str(cmd["text"])
        ui_controller._show_virtual_cursor(x, y, f"Type: {txt[:20]}")
        ax_id = cmd.get("ax_id")
        if Config.UI_BACKGROUND_MODE and ax_id and native_ax.ax_set_value(int(ax_id), txt):
            screen_watcher.invalidate()
            return f"Typed into #{ax_id}"
        native_ax.fast_click(x, y)
        time.sleep(0.05)
        native_ax.fast_paste(txt)
        screen_watcher.invalidate()
        return f"Typed '{txt[:24]}'"

    if op == "type":
        txt = str(cmd["text"])
        native_ax.fast_paste(txt)
        screen_watcher.invalidate()
        return f"Typed '{txt[:24]}'"

    if op == "press":
        keys = cmd["keys"]
        if not native_ax.fast_hotkey(keys):
            if len(keys) == 1:
                pyautogui.press(ui_controller.KEYS.get(keys[0], keys[0]))
            else:
                pyautogui.hotkey(*keys, interval=0.03)
        screen_watcher.invalidate()
        return f"Pressed {'+'.join(keys)}"

    if op == "wait":
        ui_controller._interruptible_sleep(float(cmd.get("sec", 0.4)))
        return "Waited"

    return "ok"


def run_direct(goal: str, max_turns: int = 6, cancel_event: threading.Event | None = None) -> str:
    """Execute ANY desktop/OS task directly in 1 layer using Vision + AX + async streaming dispatch."""
    cancel = cancel_event or ui_controller._ui_cancel
    history: list[str] = []
    spoken: list[str] = []

    killswitch.set_agent_acting(True)
    try:
        for turn in range(1, max_turns + 1):
            if cancel.is_set() or ui_controller.is_ui_cancelled():
                return "Stopped."

            # 1. Capture downscaled screenshot + 11ms native AX elements in parallel
            shot = ui_controller.capture_screen_jpeg(quality=65, max_width=1024)
            if shot is None:
                return "Permission required: Screen Recording is needed for Direct Vision mode."
            jpg, _iw, _ih, sw, sh = shot
            front = ui_controller.front_app()
            win_title, ax_els = native_ax.get_front_ax_elements(max_elements=45, timeout_sec=0.25)
            ax_map: dict[int, dict] = {}
            ax_lines: list[str] = []
            for idx, el in enumerate(ax_els[:40], start=1):
                ax_map[idx] = el
                role = str(el.get("role", "")).replace("AX", "").lower()
                lbl = str(el.get("label") or "")[:40]
                ax_lines.append(f"#{idx} {role} {lbl!r}")

            user_prompt = (
                f"Task: {goal}\n"
                f"Turn: {turn}/{max_turns} | Front app: {front} | Window: {win_title[:50]}\n"
                + ("Previous turns:\n" + "\n".join(history[-3:]) + "\n" if history else "")
                + ("Accessibility elements:\n" + "\n".join(ax_lines) if ax_lines else "Accessibility elements: (none — use screenshot X Y)")
            )

            # 2. Async dispatch queue: execute line 1 WHILE line 2 is still streaming!
            cmd_q: queue.Queue = queue.Queue()
            turn_results: list[str] = []
            turn_done = ""
            turn_blocked = ""
            before_hash = native_ax.capture_frame_hash()

            def _dispatcher() -> None:
                while True:
                    item = cmd_q.get()
                    if item is None:
                        cmd_q.task_done()
                        return
                    if cancel.is_set() or ui_controller.is_ui_cancelled():
                        cmd_q.task_done()
                        continue
                    try:
                        res = _execute_cmd(item)
                        turn_results.append(res)
                        print(f"[direct] turn={turn}/{max_turns} -> {res}", file=sys.stderr)
                    except Exception as e:
                        turn_results.append(f"error: {e}")
                    finally:
                        cmd_q.task_done()

            disp_t = threading.Thread(target=_dispatcher, daemon=True)
            disp_t.start()

            emitted = 0
            for line in llm.chat_vision_stream_lines(
                jpg, _DIRECT_SYSTEM_PROMPT, user_prompt, mime="image/jpeg", cancel_event=cancel
            ):
                if cancel.is_set() or ui_controller.is_ui_cancelled():
                    break
                kind, payload = parse_universal_line(line, ax_map, sw, sh)
                if kind == "done":
                    turn_done = str(payload or goal)
                    break
                if kind == "say" and payload:
                    spoken.append(str(payload))
                elif kind == "blocked":
                    turn_blocked = str(payload)
                    break
                elif kind == "cmd" and isinstance(payload, dict):
                    cmd_q.put(payload)
                    emitted += 1
                    if emitted >= 5:
                        break

            cmd_q.put(None)
            disp_t.join(timeout=8.0)

            if cancel.is_set() or ui_controller.is_ui_cancelled():
                return "Stopped."
            if turn_blocked:
                return f"Safety pause: {turn_blocked}. Please confirm if you want me to proceed."
            if turn_done:
                return turn_done
            if turn_results:
                history.append(f"Turn {turn}: " + "; ".join(turn_results))
                # Smart frame-delta settle
                deadline = time.monotonic() + 0.75
                while time.monotonic() < deadline:
                    if cancel.is_set() or ui_controller.is_ui_cancelled():
                        return "Stopped."
                    time.sleep(0.1)
                    cur_h = native_ax.capture_frame_hash()
                    if cur_h is not None and native_ax.frames_differ(before_hash, cur_h):
                        time.sleep(0.12)
                        break
            else:
                history.append(f"Turn {turn}: no valid command emitted")

        return spoken[-1] if spoken else (history[-1] if history else "Finished.")
    finally:
        killswitch.set_agent_acting(False)
