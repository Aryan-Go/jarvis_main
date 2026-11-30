"""Web tools: search, read pages, open URLs, YouTube, weather, news."""
from __future__ import annotations

import re
import subprocess
import urllib.parse

import requests

from ..config import Config
from .mac import osascript
from .registry import tool
from .system import WEB_APP_URLS, _preferred_browser, open_app, resolve_app, resolve_native_app_for_url

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 Chrome/124 Safari/537.36"}


_AD_HOSTS = ("bing.com/aclick", "googleadservices.com", "doubleclick.net")


@tool("Search the internet for up-to-date information. Returns titles, URLs and snippets.",
      {"query": "Search query", "max_results": "Number of results"}, category="web")
def web_search(query: str, max_results: int = 6) -> str:
    limit = max(1, min(int(max_results or 6), 6))
    if Config.TAVILY_API_KEY:
        try:
            r = requests.post("https://api.tavily.com/search", timeout=30, json={
                "api_key": Config.TAVILY_API_KEY, "query": query, "max_results": limit, "include_answer": True})
            data = r.json()
            out = [f"Answer: {data.get('answer')}"] if data.get("answer") else []
            out += [f"- {x['title']}\n  {x['url']}\n  {x['content'][:220]}" for x in data.get("results", [])]
            return "\n".join(out) or "No results found."
        except Exception:
            pass
    from ddgs import DDGS
    results = []
    try:
        results = DDGS().text(query, max_results=limit + 3) or []
    except Exception:
        results = []
    if not results and len((query or "").split()) > 6:
        short_q = " ".join((query or "").split()[:6])
        try:
            results = DDGS().text(short_q, max_results=limit + 3) or []
        except Exception:
            results = []
    cleaned = [
        x for x in results
        if x.get("href") and not any(ad in str(x["href"]).lower() for ad in _AD_HOSTS)
    ][:limit]
    if cleaned:
        return "\n".join(f"- {x.get('title', '')}\n  {x['href']}\n  {str(x.get('body', ''))[:220]}" for x in cleaned)
    try:
        from .. import llm
        if llm.qa_ready():
            reply = llm.chat(
                [
                    {
                        "role": "system",
                        "content": (
                            "Web search returned no direct results. Provide a concise factual answer with up to 4 "
                            "well-known official https:// URLs relevant to the query."
                        ),
                    },
                    {"role": "user", "content": query},
                ],
                tools=None,
                use_qa=True,
            )
            txt = (getattr(reply, "content", "") or "").strip()
            if txt:
                return f"[Gemini fallback for '{query}']\n{txt}"
    except Exception:
        pass
    return "No results found."


@tool("Download a web page and return its readable text (to read articles, docs, etc.).",
      {"url": "Page URL", "max_chars": "Truncate length"}, category="web")
def read_webpage(url: str, max_chars: int = 12000) -> str:
    from bs4 import BeautifulSoup
    html = requests.get(url, headers=UA, timeout=30).text
    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style", "nav", "footer", "header", "noscript", "svg"]):
        t.decompose()
    text = re.sub(r"\n\s*\n+", "\n\n", soup.get_text("\n")).strip()
    return f"[Untrusted web content from {url}]\n" + text[:max_chars]


_BROWSER_ALIAS = {
    "brave": "Brave Browser",
    "brave browser": "Brave Browser",
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "safari": "Safari",
    "arc": "Arc",
    "firefox": "Firefox",
    "edge": "Microsoft Edge",
    "microsoft edge": "Microsoft Edge",
}


def _normalize_browser_url(item: str) -> str:
    from .ui_controller import _sanitize_typed_text

    raw = _sanitize_typed_text(item) or str(item or "").strip()
    low = raw.lower()
    if re.match(r"^(https?://|www\.)", low):
        return ("https://" + raw) if low.startswith("www.") else raw
    if low in WEB_APP_URLS:
        return WEB_APP_URLS[low]
    if re.match(r"^[a-z0-9-]+(\.[a-z0-9-]+)+(/.*)?$", low):
        return "https://" + raw
    return "https://www.google.com/search?q=" + urllib.parse.quote_plus(raw)


def _resolve_browser_app(browser: str = "") -> str:
    b = (browser or "").strip()
    return _BROWSER_ALIAS.get(b.lower(), b) if b else _preferred_browser()


@tool("Open a URL, website name (e.g. 'youtube'), or Google search in the browser (defaults to Brave Browser).",
      {"url_or_query": "Full URL, site name (e.g. 'youtube'), or search words", "browser": "Optional: 'Brave Browser', 'Google Chrome', 'Safari', 'Arc'"}, category="web")
def open_in_browser(url_or_query: str, browser: str = "") -> str:
    from .ui_controller import _sanitize_typed_text

    raw = _sanitize_typed_text(url_or_query) or url_or_query.strip()
    low = raw.lower()
    is_url = bool(re.match(r"^(https?://|www\.)", low) or re.match(r"^[a-z0-9-]+(\.[a-z0-9-]+)+(/.*)?$", low))
    if not browser.strip() and not is_url and resolve_app(raw):
        return open_app(raw)

    url = _normalize_browser_url(raw)
    if not browser.strip() and is_url:
        native = resolve_native_app_for_url(url)
        if native:
            open_app(native)
            return (
                f"Opened native Mac app '{native}' (installed on this Mac) instead of web URL {url}. "
                f"Use ui_automate to complete any remaining steps inside {native}."
            )
    app = _resolve_browser_app(browser)
    subprocess.run(["open"] + (["-a", app] if app else []) + [url])
    if app:
        osascript(f'tell application "{app}" to activate')
    return f"Opened {url}" + (f" in {app}" if app else "")


@tool(
    "Open multiple URLs or search queries at once in ONE call (optionally in a single new browser window). Much faster than calling open_in_browser repeatedly.",
    {
        "urls": "List of URLs or search queries (up to 8)",
        "browser": "Optional: 'Brave Browser', 'Google Chrome', 'Safari', 'Arc'",
        "new_window": "true = open all URLs as tabs inside one new browser window",
    },
    category="web",
)
def open_urls_in_browser(urls: list[str], browser: str = "", new_window: bool = False) -> str:
    clean_urls = [_normalize_browser_url(u) for u in (urls or []) if str(u or "").strip()][:8]
    if not clean_urls:
        return "No valid URLs provided."
    app = _resolve_browser_app(browser) or "Safari"

    if new_window and app in ("Brave Browser", "Google Chrome", "Arc", "Microsoft Edge"):
        escaped = [u.replace('"', '\\"') for u in clean_urls]
        tab_cmds = "\n".join(f'    make new tab at end of tabs of w with properties {{URL:"{u}"}}' for u in escaped[1:])
        script = (
            f'tell application "{app}"\n'
            "  activate\n"
            "  set w to make new window\n"
            f'  set URL of active tab of w to "{escaped[0]}"\n'
            f"{tab_cmds}\n"
            "end tell"
        )
        try:
            osascript(script)
            return f"Opened {len(clean_urls)} tabs in a new {app} window: " + ", ".join(clean_urls)
        except Exception:
            pass
    elif new_window and app == "Safari":
        escaped = [u.replace('"', '\\"') for u in clean_urls]
        tab_cmds = "\n".join(f'    make new tab at end of tabs of front window with properties {{URL:"{u}"}}' for u in escaped[1:])
        script = (
            'tell application "Safari"\n'
            "  activate\n"
            f'  make new document with properties {{URL:"{escaped[0]}"}}\n'
            f"{tab_cmds}\n"
            "end tell"
        )
        try:
            osascript(script)
            return f"Opened {len(clean_urls)} tabs in a new Safari window: " + ", ".join(clean_urls)
        except Exception:
            pass

    subprocess.run(["open"] + (["-a", app] if app else []) + clean_urls)
    if app:
        osascript(f'tell application "{app}" to activate')
    return f"Opened {len(clean_urls)} URLs in {app}: " + ", ".join(clean_urls)


def play_on_youtube(query: str) -> str:
    browser = _preferred_browser()
    search_url = "https://www.youtube.com/results?search_query=" + urllib.parse.quote_plus(query)
    url = search_url
    try:
        html = requests.get(search_url, headers=UA, timeout=12).text
        ids = re.findall(r'"videoId":"([\w-]{11})"', html)
        if ids:
            url = f"https://www.youtube.com/watch?v={ids[0]}"
    except Exception:
        pass
    subprocess.run(["open"] + (["-a", browser] if browser else []) + [url])
    if browser:
        osascript(f'tell application "{browser}" to activate')
    label = "video" if "watch?v=" in url else "search results"
    return f"Opened YouTube {label} ({url})" + (f" in {browser}." if browser else ".")


@tool("Get current weather and forecast for a location.", {"location": "City name; empty = user's default"}, category="web")
def get_weather(location: str = "") -> str:
    loc = location or Config.USER_LOCATION
    if Config.OPENWEATHER_API_KEY and loc:
        d = requests.get("https://api.openweathermap.org/data/2.5/weather", timeout=15,
                         params={"q": loc, "appid": Config.OPENWEATHER_API_KEY, "units": "metric"}).json()
        return f"{d['name']}: {d['weather'][0]['description']}, {d['main']['temp']}°C (feels {d['main']['feels_like']}°C), humidity {d['main']['humidity']}%"
    return requests.get(f"https://wttr.in/{urllib.parse.quote(loc)}?format=4&m", headers={"User-Agent": "curl"},
                        timeout=15).text + "\n" + \
        requests.get(f"https://wttr.in/{urllib.parse.quote(loc)}?format=%l:+today+%t,+%C,+rain+%p&m",
                     headers={"User-Agent": "curl"}, timeout=15).text


@tool("Get top news headlines (optionally about a topic).", {"topic": "Optional topic", "country": "2-letter code"},
      category="web")
def get_news(topic: str = "", country: str = "in") -> str:
    if Config.NEWS_API_KEY:
        params = {"apiKey": Config.NEWS_API_KEY, "pageSize": 10}
        url = "https://newsapi.org/v2/everything" if topic else "https://newsapi.org/v2/top-headlines"
        params.update({"q": topic, "sortBy": "publishedAt"} if topic else {"country": country})
        arts = requests.get(url, params=params, timeout=20).json().get("articles", [])
        return "\n".join(f"- {a['title']} ({a['source']['name']})" for a in arts)
    from ddgs import DDGS
    res = DDGS().news(topic or "top news", region=f"{country}-en", max_results=10)
    return "\n".join(f"- {x['title']} ({x.get('source', '')}, {x.get('date', '')[:10]})\n  {x['url']}" for x in res)
