"""Web tools: search, read pages, open URLs, YouTube, weather, news."""
from __future__ import annotations

import re
import subprocess
import urllib.parse

import requests

from ..config import Config
from .mac import osascript
from .registry import tool
from .system import WEB_APP_URLS, _preferred_browser, open_app, resolve_app

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 Chrome/124 Safari/537.36"}


@tool("Search the internet for up-to-date information. Returns titles, URLs and snippets.",
      {"query": "Search query", "max_results": "Number of results"}, category="web")
def web_search(query: str, max_results: int = 6) -> str:
    if Config.TAVILY_API_KEY:
        r = requests.post("https://api.tavily.com/search", timeout=30, json={
            "api_key": Config.TAVILY_API_KEY, "query": query, "max_results": max_results, "include_answer": True})
        data = r.json()
        out = [f"Answer: {data.get('answer')}"] if data.get("answer") else []
        out += [f"- {x['title']}\n  {x['url']}\n  {x['content'][:400]}" for x in data.get("results", [])]
        return "\n".join(out)
    from ddgs import DDGS
    results = DDGS().text(query, max_results=max_results)
    return "\n".join(f"- {x['title']}\n  {x['href']}\n  {x['body']}" for x in results) or "No results."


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


@tool("Open a URL, website name (e.g. 'youtube'), or Google search in the browser (defaults to Brave Browser).",
      {"url_or_query": "Full URL, site name (e.g. 'youtube'), or search words", "browser": "Optional: 'Brave Browser', 'Google Chrome', 'Safari', 'Arc'"}, category="web")
def open_in_browser(url_or_query: str, browser: str = "") -> str:
    raw = url_or_query.strip()
    low = raw.lower()
    is_url = bool(re.match(r"^(https?://|www\.)", low) or re.match(r"^[a-z0-9-]+(\.[a-z0-9-]+)+(/.*)?$", low))
    if not browser.strip() and not is_url and resolve_app(raw):
        return open_app(raw)

    if re.match(r"^(https?://|www\.)", low):
        url = ("https://" + raw) if low.startswith("www.") else raw
    elif low in WEB_APP_URLS:
        url = WEB_APP_URLS[low]
    elif re.match(r"^[a-z0-9-]+(\.[a-z0-9-]+)+(/.*)?$", low):
        url = "https://" + raw
    else:
        url = "https://www.google.com/search?q=" + urllib.parse.quote_plus(raw)

    b = browser.strip()
    alias = {
        "brave": "Brave Browser",
        "chrome": "Google Chrome",
        "safari": "Safari",
        "arc": "Arc",
        "firefox": "Firefox",
        "edge": "Microsoft Edge",
    }
    app = alias.get(b.lower(), b) if b else _preferred_browser()
    subprocess.run(["open"] + (["-a", app] if app else []) + [url])
    if app:
        osascript(f'tell application "{app}" to activate')
    return f"Opened {url}" + (f" in {app}" if app else "")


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
