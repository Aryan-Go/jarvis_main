"""Live browser DOM extraction with exact macOS screen coordinates.

Queries the active tab of Chromium-based browsers or Safari via AppleScript
JavaScript execution, returning compact interactive elements with exact screen
(x, y) coordinates—skipping slow screenshots and OCR.
"""
from __future__ import annotations

import json
import subprocess

from .registry import tool

SUPPORTED_BROWSERS: dict[str, tuple[str, str]] = {
    "brave browser": ("Brave Browser", "chromium"),
    "brave": ("Brave Browser", "chromium"),
    "google chrome": ("Google Chrome", "chromium"),
    "chrome": ("Google Chrome", "chromium"),
    "arc": ("Arc", "chromium"),
    "microsoft edge": ("Microsoft Edge", "chromium"),
    "edge": ("Microsoft Edge", "chromium"),
    "safari": ("Safari", "safari"),
}

_DOM_EXTRACT_JS = r"""(() => {
  const maxEl = __MAX_ELEMENTS__;
  const vw = window.innerWidth || document.documentElement.clientWidth || 0;
  const vh = window.innerHeight || document.documentElement.clientHeight || 0;
  const sx = window.screenX || window.screenLeft || 0;
  const sy = window.screenY || window.screenTop || 0;
  const chromeTop = Math.max(0, window.outerHeight - window.innerHeight);
  const dw = window.outerWidth - window.innerWidth;
  const chromeLeft = (dw > 0 && dw <= 40) ? Math.round(dw / 2) : 0;

  const selector = [
    'a[href]',
    'button',
    'input:not([type="hidden"])',
    'textarea',
    'select',
    'summary',
    '[role="button"]',
    '[role="link"]',
    '[role="textbox"]',
    '[role="searchbox"]',
    '[role="combobox"]',
    '[role="tab"]',
    '[role="menuitem"]',
    '[role="checkbox"]',
    '[role="radio"]',
    '[role="switch"]',
    '[role="option"]',
    '[role="row"]',
    '[role="listitem"]',
    '[role="gridcell"]',
    '[data-testid*="play"]',
    '[data-testid*="track"]',
    '[contenteditable="true"]',
    '[tabindex]:not([tabindex="-1"])'
  ].join(',');

  const clean = (s) => (s || '').replace(/\s+/g, ' ').trim();

  const mapRole = (el) => {
    const role = (el.getAttribute('role') || '').toLowerCase();
    const tag = el.tagName.toLowerCase();
    const type = (el.getAttribute('type') || '').toLowerCase();
    if (role === 'searchbox' || type === 'search') return 'search';
    if (
      tag === 'input' ||
      tag === 'textarea' ||
      tag === 'select' ||
      role === 'textbox' ||
      role === 'combobox' ||
      el.isContentEditable
    ) {
      if (type === 'checkbox' || type === 'radio') return 'chk';
      if (type === 'submit' || type === 'button' || type === 'reset') return 'btn';
      return 'input';
    }
    if (role === 'checkbox' || role === 'radio' || role === 'switch') return 'chk';
    if (tag === 'button' || role === 'button' || tag === 'summary') return 'btn';
    if (tag === 'a' || role === 'link') return 'link';
    if (role === 'tab') return 'tab';
    if (role === 'menuitem' || role === 'option') return 'menu';
    return 'ui';
  };

  const getLabel = (el) => {
    let base = '';
    const aria = clean(el.getAttribute('aria-label'));
    if (aria) base = aria;
    if (!base) {
      const ph = clean(el.getAttribute('placeholder'));
      if (ph) base = ph;
    }
    if (!base) {
      const title = clean(el.getAttribute('title'));
      if (title) base = title;
    }
    if (!base) {
      const dtid = clean(el.getAttribute('data-testid'));
      if (dtid && /(?:play|pause|track|song)/i.test(dtid)) base = dtid;
    }
    if (!base) {
      const svgLbl = el.querySelector('svg[aria-label], svg title');
      if (svgLbl) {
        base = clean(svgLbl.getAttribute('aria-label') || svgLbl.textContent);
      }
    }
    const tag = el.tagName.toLowerCase();
    if (!base && (tag === 'input' || tag === 'textarea' || tag === 'select')) {
      const val = clean(el.value);
      if (val) base = val;
      if (!base && el.id) {
        const lbl = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
        if (lbl) {
          const lt = clean(lbl.innerText || lbl.textContent);
          if (lt) base = lt;
        }
      }
      if (!base) {
        const parentLbl = el.closest('label');
        if (parentLbl) {
          const lt = clean(parentLbl.innerText || parentLbl.textContent);
          if (lt) base = lt;
        }
      }
    }
    if (!base) {
      const txt = clean(el.innerText || el.textContent);
      if (txt) base = txt;
    }
    if (!base) {
      base = clean(el.getAttribute('alt') || el.getAttribute('name'));
    }
    return base;
  };

  const nodes = document.querySelectorAll(selector);
  const elements = [];
  const seen = [];

  for (let i = 0; i < nodes.length && elements.length < maxEl; i++) {
    const el = nodes[i];
    const r = el.getBoundingClientRect();
    if (!r || r.width < 4 || r.height < 4) continue;
    if (r.bottom < 0 || r.top > vh || r.right < 0 || r.left > vw) continue;

    const st = window.getComputedStyle(el);
    if (!st || st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0' || st.pointerEvents === 'none') {
      continue;
    }

    const role = mapRole(el);
    let label = getLabel(el);
    if (r.width <= 36 && r.height <= 36 && (!label || /^(?:play|pause|more|options|like)$/i.test(label))) {
      const row = el.closest('[role="row"], [role="listitem"], tr, li');
      if (row) {
        const rowTxt = clean(row.innerText || row.textContent).slice(0, 40);
        if (rowTxt) label = (label || 'Play') + ' [' + rowTxt + ']';
      }
    }
    label = label.slice(0, 65);
    if (!label && role !== 'input' && role !== 'search') continue;

    const x = Math.round(sx + chromeLeft + r.left + r.width / 2);
    const y = Math.round(sy + chromeTop + r.top + r.height / 2);

    const dup = seen.some((p) => p.label === label && Math.abs(p.x - x) <= 6 && Math.abs(p.y - y) <= 6);
    if (dup) continue;

    seen.push({ label, x, y });
    elements.push({ role, label, x, y, w: Math.round(r.width), h: Math.round(r.height) });
  }

  return JSON.stringify({
    url: location.href || '',
    title: document.title || '',
    viewport: [vw, vh],
    elements
  });
})();"""


def resolve_dom_browser(app_name: str) -> tuple[str, str] | None:
    """Resolve an application name to (canonical_browser_name, engine) if DOM extraction is supported."""
    key = (app_name or "").replace(".app", "").strip().lower()
    return SUPPORTED_BROWSERS.get(key)


def _build_dom_js(max_elements: int = 140) -> str:
    """Return the DOM extraction JavaScript with the requested element limit."""
    limit = max(1, min(int(max_elements), 220))
    return _DOM_EXTRACT_JS.replace("__MAX_ELEMENTS__", str(limit))


def extract_browser_dom(app_name: str, max_elements: int = 140, timeout: float = 1.5) -> dict:
    """Extract live interactive DOM elements with macOS screen coordinates from the active browser tab."""
    resolved = resolve_dom_browser(app_name)
    if not resolved:
        return {"ok": False, "error": f"Unsupported browser for DOM extraction: {app_name}"}

    canonical, engine = resolved
    js_code = _build_dom_js(max_elements)
    if engine == "safari":
        applescript = (
            "on run argv\n"
            '  tell application "Safari" to return do JavaScript (item 1 of argv) in current tab of front window\n'
            "end run"
        )
    else:
        applescript = (
            "on run argv\n"
            f'  tell application "{canonical}" to return execute front window\'s active tab javascript (item 1 of argv)\n'
            "end run"
        )

    try:
        res = subprocess.run(
            ["osascript", "-e", applescript, "--", js_code],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"Timed out reading DOM from {canonical}"}
    except Exception as e:
        return {"ok": False, "error": f"DOM extraction failed for {canonical}: {e}"}

    if res.returncode != 0:
        err = (res.stderr or res.stdout or "").strip()
        low = err.lower()
        if "javascript through applescript is turned off" in low or "allow javascript from apple events" in low:
            menu_path = (
                "Develop > Allow JavaScript from Apple Events"
                if engine == "safari"
                else "View > Developer > Allow JavaScript from Apple Events"
            )
            return {
                "ok": False,
                "error": "js_disabled",
                "hint": f"Enable '{menu_path}' in {canonical} to use fast DOM inspection.",
            }
        return {"ok": False, "error": err or f"osascript exited with code {res.returncode}"}

    raw = (res.stdout or "").strip()
    if not raw:
        return {"ok": False, "error": f"Empty DOM response from {canonical}"}

    try:
        parsed = json.loads(raw)
    except Exception as e:
        return {"ok": False, "error": f"Invalid DOM JSON from {canonical}: {e}"}

    elements = parsed.get("elements")
    if not isinstance(elements, list):
        return {"ok": False, "error": f"Malformed DOM payload from {canonical}"}

    return {
        "ok": True,
        "browser": canonical,
        "url": str(parsed.get("url", "")),
        "window_title": str(parsed.get("title", "")),
        "viewport": parsed.get("viewport"),
        "elements": elements,
    }


@tool(
    "Inspect the active browser tab's live DOM structure and interactive elements with exact screen (x, y) coordinates (fast, no screenshot or OCR).",
    {
        "browser": "Optional browser name; empty = currently active browser",
        "max_elements": "Max interactive elements to return (default 140)",
    },
    category="web",
)
def inspect_browser_dom(browser: str = "", max_elements: int = 140) -> str:
    from .system import _active_browser

    target = browser.strip() or (_active_browser() or "")
    if not target:
        return json.dumps({"ok": False, "error": "No supported browser is currently active."}, ensure_ascii=False)
    return json.dumps(extract_browser_dom(target, max_elements=int(max_elements)), ensure_ascii=False)
