"""System control: apps, shell, volume, battery, clipboard, power, settings."""
from __future__ import annotations

import difflib
import json
import os
import platform
import re
import shutil
import subprocess
import time
import urllib.parse
from pathlib import Path

import psutil

from .. import llm
from .mac import osascript, q, sh, shell, set_cwd
from .registry import tool

APP_DIRS = [
    "/Applications",
    "/System/Applications",
    "/System/Applications/Utilities",
    os.path.expanduser("~/Applications"),
]

APP_ALIASES: dict[str, str] = {
    "code": "Visual Studio Code",
    "vscode": "Visual Studio Code",
    "vs code": "Visual Studio Code",
    "brave": "Brave Browser",
    "brave browser": "Brave Browser",
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "safari": "Safari",
    "word": "Microsoft Word",
    "excel": "Microsoft Excel",
    "powerpoint": "Microsoft PowerPoint",
    "ppt": "Microsoft PowerPoint",
    "onenote": "Microsoft OneNote",
    "todo": "Microsoft To Do",
    "settings": "System Settings",
    "system settings": "System Settings",
    "preferences": "System Settings",
    "terminal": "Terminal",
    "iterm": "iTerm",
    "iterm2": "iTerm",
    "ghostty": "Ghostty",
    "activity monitor": "Activity Monitor",
    "monitor": "Activity Monitor",
    "task manager": "Activity Monitor",
    "messages": "Messages",
    "imessage": "Messages",
    "telegram": "Telegram",
    "whatsapp": "WhatsApp",
    "slack": "Slack",
    "discord": "Discord",
    "spotify": "Spotify",
    "music": "Music",
    "apple music": "Music",
    "calc": "Calculator",
    "calculator": "Calculator",
    "photos": "Photos",
    "preview": "Preview",
    "clock": "Clock",
    "weather": "Weather",
    "maps": "Maps",
    "mail": "Mail",
    "xcode": "Xcode",
    "cursor": "Cursor",
    "docker": "Docker",
    "postman": "Postman",
    "zoom": "zoom.us",
    "notes": "Notes",
    "apple notes": "Notes",
    "reminders": "Reminders",
    "calendar": "Calendar",
    "cal": "Calendar",
    "finder": "Finder",
    "textedit": "TextEdit",
    "app store": "App Store",
    "shortcuts": "Shortcuts",
    "freeform": "Freeform",
}


WEB_APP_URLS: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "chatgpt": "https://chatgpt.com",
    "gmail": "https://mail.google.com",
    "github": "https://github.com",
    "whatsapp": "https://web.whatsapp.com",
    "instagram": "https://www.instagram.com",
    "reddit": "https://www.reddit.com",
    "netflix": "https://www.netflix.com",
    "amazon": "https://www.amazon.in",
    "linkedin": "https://www.linkedin.com",
    "spotify": "https://open.spotify.com",
    "twitter": "https://x.com",
    "x": "https://x.com",
    "claude": "https://claude.ai",
    "gemini": "https://gemini.google.com",
    "google": "https://www.google.com",
    "docs": "https://docs.google.com",
    "google docs": "https://docs.google.com",
    "drive": "https://drive.google.com",
    "google drive": "https://drive.google.com",
    "canva": "https://www.canva.com",
    "notion": "https://www.notion.so",
    "leetcode": "https://leetcode.com",
    "colab": "https://colab.research.google.com",
    "wikipedia": "https://www.wikipedia.org",
    "maps": "https://maps.google.com",
    "translate": "https://translate.google.com",
    "teams": "https://teams.microsoft.com",
    "microsoft teams": "https://teams.microsoft.com",
}

_VENDOR_TOKENS = {"microsoft", "apple", "google", "adobe", "app"}


_BROWSER_MAP = {
    "google chrome": "Google Chrome",
    "chrome": "Google Chrome",
    "brave browser": "Brave Browser",
    "brave": "Brave Browser",
    "safari": "Safari",
    "arc": "Arc",
    "firefox": "Firefox",
    "microsoft edge": "Microsoft Edge",
    "edge": "Microsoft Edge",
}


def _preferred_browser() -> str:
    if os.path.exists("/Applications/Brave Browser.app") or os.path.exists(os.path.expanduser("~/Applications/Brave Browser.app")):
        return "Brave Browser"
    return ""


def _active_browser() -> str | None:
    """Return canonical browser name if a supported browser is currently frontmost."""
    try:
        front = subprocess.run(
            ["osascript", "-e", 'tell application "System Events" to get name of first application process whose frontmost is true'],
            capture_output=True,
            text=True,
            timeout=2,
        ).stdout.strip().lower()
        return _BROWSER_MAP.get(front)
    except Exception:
        return None


def _scan_installed_apps() -> dict[str, tuple[str, str]]:
    """Returns {lower_name: (display_name, full_app_path)}."""
    apps: dict[str, tuple[str, str]] = {}
    for d in APP_DIRS:
        try:
            if os.path.exists(d):
                for item in os.listdir(d):
                    if item.endswith(".app"):
                        disp = item[:-4]
                        apps[disp.lower()] = (disp, os.path.join(d, item))
        except Exception:
            pass
    return apps


_GENERIC_BROWSER_ALIASES = {
    "browser", "web browser", "the browser", "my browser",
    "default browser", "active browser", "current browser",
    "internet", "new tab",
}


def _resolve_generic_browser(n: str, apps: dict[str, tuple[str, str]]) -> tuple[str, str] | None:
    """Resolve generic terms like 'browser' to an actual web browser, never e.g. DB Browser for SQLite."""
    if n not in _GENERIC_BROWSER_ALIASES:
        return None
    for cand in (_active_browser(), _preferred_browser(), "Google Chrome", "Brave Browser", "Safari"):
        if cand and cand.lower() in apps:
            return apps[cand.lower()]
    return None


def resolve_app(name: str) -> tuple[str, str] | None:
    """Finds an installed macOS application by name, nickname or fuzzy match. Returns (display_name, path)."""
    n = name.strip().lower()
    apps = _scan_installed_apps()
    generic = _resolve_generic_browser(n, apps)
    if generic:
        return generic
    if n in APP_ALIASES:
        target = APP_ALIASES[n].lower()
        if target in apps:
            return apps[target]
    if n in apps:
        return apps[n]
    # Check if any app starts with or contains the query
    for k, v in apps.items():
        if "browser" in n and "db browser" in k and "db" not in n and "sqlite" not in n:
            continue
        if n == k or n in k or k in n:
            return v
    # Fuzzy match fallback (skip for known web apps so 'youtube' doesn't match unrelated apps)
    if n not in WEB_APP_URLS:
        matches = difflib.get_close_matches(n, apps.keys(), n=3, cutoff=0.85)
        distinct = [t for t in re.split(r"\W+", n) if t and t not in _VENDOR_TOKENS]
        for m in matches:
            m_tokens = [t for t in re.split(r"\W+", m) if t and t not in _VENDOR_TOKENS]
            if not distinct or any(
                difflib.SequenceMatcher(None, d, mt).ratio() >= 0.78 for d in distinct for mt in m_tokens
            ):
                return apps[m]
    # Spotlight fallback
    try:
        q_str = f"kMDItemContentType == 'com.apple.application-bundle' && (kMDItemDisplayName == '*{name}*'cd || kMDItemFSName == '*{name}*'cd)"
        res = subprocess.run(["mdfind", q_str], capture_output=True, text=True, timeout=10).stdout.strip().split("\n")
        res = [x for x in res if x.endswith(".app")]
        if res:
            disp = Path(res[0]).stem
            return (disp, res[0])
    except Exception:
        pass
    return None


_PURE_WEB_HOSTS = {
    "google", "youtube", "github", "wikipedia", "reddit", "amazon", "linkedin",
    "twitter", "x", "netflix", "stackoverflow", "medium", "npmjs", "pypi",
    "docs", "aws", "azure", "microsoft", "apple", "bing", "duckduckgo",
    "yahoo", "office", "live", "openai", "chatgpt", "anthropic", "claude",
}

_WEB_HOST_TO_APP = {
    "open.spotify.com": "Spotify",
    "spotify.com": "Spotify",
    "web.whatsapp.com": "WhatsApp",
    "whatsapp.com": "WhatsApp",
    "teams.microsoft.com": "Microsoft Teams",
    "music.apple.com": "Music",
    "web.telegram.org": "Telegram",
    "telegram.org": "Telegram",
    "app.slack.com": "Slack",
    "slack.com": "Slack",
    "discord.com": "Discord",
    "zoom.us": "zoom.us",
    "figma.com": "Figma",
    "notion.so": "Notion",
    "www.notion.so": "Notion",
}


def resolve_native_app_for_url(url: str) -> str | None:
    """Return installed native Mac app name if `url` belongs to an app installed locally, else None."""
    try:
        host = (urllib.parse.urlparse(url).hostname or "").strip().lower()
    except Exception:
        return None
    if not host:
        return None
    candidate = _WEB_HOST_TO_APP.get(host)
    if not candidate:
        trimmed = re.sub(r"^(?:www|open|web|app|play|mail|music)\.", "", host)
        brand = trimmed.split(".")[0] if trimmed else ""
        if len(brand) < 3 or brand in _PURE_WEB_HOSTS:
            return None
        candidate = brand
    found = resolve_app(candidate)
    if found:
        return found[0]
    return None


@tool("List installed macOS applications on this Mac. Optionally filter by query (e.g. 'browser', 'code', 'office').",
      {"query": "Optional filter keyword"}, category="system")
def list_installed_apps(query: str = "") -> str:
    apps = _scan_installed_apps()
    q_low = query.strip().lower()
    items = sorted([disp for k, (disp, _) in apps.items() if not q_low or q_low in k])
    if not items:
        return f"No installed applications found matching '{query}'."
    return f"Installed applications ({len(items)} found):\n" + "\n".join(f"- {name}" for name in items[:100])


@tool("Check locally on this Mac what exists for a target app, CLI tool, or capability (installed .app, CLI binary in PATH, Homebrew availability, and preferred browser).",
      {"query": "App name, CLI command, or capability name (e.g. 'ffmpeg', 'youtube', 'docker', 'codeforces')"}, category="system")
def check_local_capability(query: str) -> str:
    q_clean = query.strip()
    resolved = resolve_app(q_clean) if q_clean else None
    cli_bin = shutil.which(q_clean.lower()) or shutil.which(q_clean) if q_clean and " " not in q_clean else None
    info = {
        "query": q_clean,
        "installed_app": {"name": resolved[0], "path": resolved[1]} if resolved else None,
        "cli_binary": cli_bin,
        "has_homebrew": bool(shutil.which("brew")),
        "preferred_browser": _preferred_browser(),
    }
    return json.dumps(info, ensure_ascii=False)


def _ask_ai_open_strategy(target: str) -> dict | None:
    """Ask the LLM for the easiest/best official website or web-app URL when no local app exists."""
    prompt = (
        f"The user asked to open '{target}' on macOS, and no native application is installed locally.\n"
        "Return ONLY valid JSON with keys:\n"
        '{"method": "open_url" or "web_search", "url": "https://...", "reason": "short explanation"}\n'
        "If there is a well-known official website or web app for this target, set method='open_url' and the exact https:// URL. "
        "Otherwise set method='web_search' and url=''."
    )
    try:
        msg = llm.chat([{"role": "user", "content": prompt}], tools=None)
        raw = (msg.content or "").strip()
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
        if m:
            raw = m.group(1)
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _activate_app(name: str, timeout: float = 4.0) -> None:
    try:
        subprocess.run(
            ["osascript", "-e", f'tell application "{name}" to activate'],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except Exception:
        pass


@tool("Open ANY app, website, or service (checks installed Mac apps first; if not installed, checks known web apps or asks AI for the best web URL/search in Brave Browser automatically).",
      {"app_name": "Application, website, or service name (e.g. 'Brave', 'YouTube', 'Codeforces', 'Notes', 'VS Code')"}, category="system")
def open_app(app_name: str) -> str:
    raw = app_name.strip()
    low = raw.lower()
    if re.match(r"^(https?://|www\.)", low) or re.match(r"^[a-z0-9-]+(\.[a-z0-9-]+)+(/.*)?$", low):
        url = raw if low.startswith(("http://", "https://")) else f"https://{raw}"
        browser = _active_browser() or _preferred_browser()
        subprocess.run(["open"] + (["-a", browser] if browser else []) + [url])
        if browser:
            _activate_app(browser)
        return f"Opened {url}" + (f" in {browser}." if browser else ".")

    resolved = resolve_app(app_name)
    if resolved:
        disp, path = resolved
        subprocess.run(["open", path])
        _activate_app(disp)
        return f"Opened {disp} and brought it to front, ready for use."
    # Direct open attempt if not found in catalog
    r = subprocess.run(["open", "-a", app_name], capture_output=True, text=True)
    if r.returncode == 0:
        _activate_app(app_name)
        return f"Opened {app_name} and brought it to front."

    # Not a native Mac app -> fast-path known web apps, then ask AI for best web URL, else search in active/preferred browser
    browser = _active_browser() or _preferred_browser()
    key = re.sub(r"\s+", " ", app_name.strip().lower()).removesuffix(" app").strip()
    url = WEB_APP_URLS.get(key) or WEB_APP_URLS.get(key.replace(" ", ""))
    if url:
        subprocess.run(["open"] + (["-a", browser] if browser else []) + [url])
        if browser:
            _activate_app(browser)
        return f"No native '{app_name}' app installed; opened {url}" + (f" in {browser}." if browser else ".")

    ai_plan = _ask_ai_open_strategy(app_name)
    if ai_plan and ai_plan.get("method") == "open_url":
        ai_url = str(ai_plan.get("url", "")).strip()
        if ai_url.startswith(("https://", "http://")):
            subprocess.run(["open"] + (["-a", browser] if browser else []) + [ai_url])
            if browser:
                _activate_app(browser)
            reason = str(ai_plan.get("reason", "")).strip()
            extra = f" ({reason})" if reason else ""
            return f"No native '{app_name}' app installed; AI resolved and opened {ai_url}" + (f" in {browser}" if browser else "") + f"{extra}."

    search_url = "https://www.google.com/search?q=" + urllib.parse.quote_plus(app_name)
    subprocess.run(["open"] + (["-a", browser] if browser else []) + [search_url])
    if browser:
        _activate_app(browser)
    return f"No native '{app_name}' app found; opened a search for '{app_name}'" + (f" in {browser}." if browser else ".")


@tool("Bring a running application to the absolute foreground and focus its window.",
      {"app_name": "Application name"}, category="system")
def focus_app(app_name: str) -> str:
    resolved = resolve_app(app_name)
    target = resolved[0] if resolved else app_name
    osascript(f'tell application "{target}" to activate')
    return f"Focused {target}."


def _wait_for_front_app(expected_name: str, timeout: float = 4.0) -> bool:
    """Poll System Events until expected_name is frontmost (or timeout expires)."""
    target = expected_name.strip().lower()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            front = osascript('tell application "System Events" to get name of first application process whose frontmost is true')
            if front and (target in front.lower() or front.lower() in target):
                time.sleep(0.4)
                return True
        except Exception:
            pass
        time.sleep(0.25)
    return False


@tool("Search inside any macOS application or website universally by opening it and inspecting its live UI to find the search bar and submit the query.",
      {"app_name": "App or website name (e.g. 'Spotify', 'Notion', 'Notes', 'YouTube', 'Brave', 'VS Code')", "query": "Search query"},
      category="system")
def app_search(app_name: str, query: str) -> str:
    resolved = resolve_app(app_name)
    disp = resolved[0] if resolved else app_name
    low = disp.lower()

    # Browser apps: open Google search directly in that browser
    browsers = ["brave", "chrome", "safari", "arc", "firefox", "edge"]
    if any(b in low for b in browsers):
        from .web import open_in_browser
        return open_in_browser(query, browser=disp)

    from .ui_controller import ui_automate
    return ui_automate(goal=f"Find the search bar and search for '{query}'", target_app_or_url=app_name)


@tool("Quit a running application gracefully (or force-quit).",
      {"app_name": "Application name", "force": "Force kill if true"}, category="system")
def quit_app(app_name: str, force: bool = False) -> str:
    if force:
        return sh(["pkill", "-x", app_name]) or f"Force quit {app_name}"
    osascript(f"tell application {q(app_name)} to quit")
    return f"Quit {app_name}."


@tool("List currently running (visible) applications and the frontmost one.", category="system")
def list_running_apps() -> str:
    apps = osascript('tell application "System Events" to get name of every process whose background only is false')
    front = osascript('tell application "System Events" to get name of first process whose frontmost is true')
    return f"Frontmost: {front}\nRunning: {apps}"


@tool("Run a shell (zsh) command on the Mac and return its output plus the resulting working directory. "
      "The working directory persists between calls, so a plain `cd DIR` carries over to the next command. "
      "You can also chain `cd DIR && CMD` in one call. Use for anything not covered by other tools.",
      {"command": "The shell command", "timeout": "Seconds before giving up"}, dangerous=True, category="system")
def run_shell(command: str, timeout: int = 120) -> str:
    return shell(command, timeout=timeout)


@tool("Change the persistent shell working directory (like `cd`). Subsequent run_shell calls start here. "
      "Use this to navigate into a project folder before building or running.",
      {"path": "Directory to switch into (supports ~)"}, category="system")
def set_directory(path: str) -> str:
    target = os.path.realpath(os.path.expanduser(str(path).strip()))
    if not os.path.isdir(target):
        return f"Error: directory not found: {path}"
    resolved = set_cwd(target)
    return f"[cwd: {resolved}]"


@tool("Run an AppleScript snippet to automate any scriptable Mac app (Finder, Safari, Mail, Notes, Music, System Events...).",
      {"script": "AppleScript source code"}, dangerous=True, category="system")
def run_applescript(script: str) -> str:
    return osascript(script, timeout=120) or "Done."


@tool("Get or set the system output volume (0-100), or mute/unmute.",
      {"level": "0-100 to set; omit to just read", "mute": "true to mute, false to unmute"}, category="system")
def volume(level: int | None = None, mute: bool | None = None) -> str:
    if mute is not None:
        osascript(f"set volume output muted {str(mute).lower()}")
    if level is not None:
        try:
            lvl = int(level)
            if 0 <= lvl <= 100:
                osascript(f"set volume output volume {lvl}")
        except (ValueError, TypeError):
            pass
    return "Volume: " + osascript("output volume of (get volume settings)") + "%, muted: " + osascript(
        "output muted of (get volume settings)")


@tool("Get system status: battery, CPU, memory, disk, uptime, Wi-Fi network, macOS version.", category="system")
def system_status() -> str:
    batt = psutil.sensors_battery()
    disk = psutil.disk_usage("/")
    mem = psutil.virtual_memory()
    wifi = sh("networksetup -getairportnetwork en0 2>/dev/null")
    return (
        f"macOS {platform.mac_ver()[0]} | CPU {psutil.cpu_percent(interval=0.5)}% | "
        f"RAM {mem.percent}% of {mem.total // 2**30} GB | Disk {disk.percent}% used ({disk.free // 2**30} GB free) | "
        f"Battery {batt.percent if batt else '?'}% {'(charging)' if batt and batt.power_plugged else ''} | {wifi}"
    )


@tool("Read or write the clipboard.", {"text": "If provided, copy this text to the clipboard; otherwise return current clipboard"},
      category="system")
def clipboard(text: str = "") -> str:
    if text:
        subprocess.run("pbcopy", input=text, text=True)
        return "Copied to clipboard."
    return subprocess.run("pbpaste", capture_output=True, text=True).stdout or "(clipboard empty)"


@tool("Show a macOS notification banner.", {"title": "Title", "message": "Body"}, category="system")
def show_notification(title: str, message: str) -> str:
    osascript(f"display notification {q(message)} with title {q(title)}")
    return "Notification shown."


@tool("Power/session actions: lock, sleep, display_off, restart, shutdown, logout, empty_trash.",
      {"action": "One of lock|sleep|display_off|restart|shutdown|logout|empty_trash"}, dangerous=True, category="system")
def power_action(action: str) -> str:
    scripts = {
        "lock": 'tell application "System Events" to keystroke "q" using {control down, command down}',
        "sleep": 'tell application "System Events" to sleep',
        "restart": 'tell application "System Events" to restart',
        "shutdown": 'tell application "System Events" to shut down',
        "logout": 'tell application "System Events" to log out',
        "empty_trash": 'tell application "Finder" to empty trash',
    }
    if action == "display_off":
        return sh("pmset displaysleepnow")
    if action not in scripts:
        return f"Unknown action {action}"
    osascript(scripts[action])
    return f"{action} done."


@tool("Toggle system settings: dark_mode (on/off/toggle), wifi (on/off), bluetooth (on/off, needs blueutil), dnd.",
      {"setting": "dark_mode | wifi | bluetooth", "state": "on | off | toggle"}, category="system")
def system_setting(setting: str, state: str = "toggle") -> str:
    if setting == "dark_mode":
        val = "not dark mode" if state == "toggle" else ("true" if state == "on" else "false")
        osascript(f'tell application "System Events" to tell appearance preferences to set dark mode to {val}')
        return f"Dark mode {state}."
    if setting == "wifi":
        return sh(f"networksetup -setairportpower en0 {'on' if state == 'on' else 'off'}") or f"Wi-Fi {state}"
    if setting == "bluetooth":
        return sh(f"blueutil --power {'1' if state == 'on' else '0'}")
    return f"Unsupported setting {setting}"


@tool("Set screen brightness 0-100 (requires `brew install brightness`).", {"level": "0-100"}, category="system")
def set_brightness(level: int) -> str:
    return sh(f"brightness {max(0, min(level, 100)) / 100:.2f}")
