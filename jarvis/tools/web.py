"""Web tools: search, read pages, open URLs, YouTube, weather, news."""
from __future__ import annotations

import re
import subprocess
import urllib.parse

import requests

from ..config import Config
from .registry import tool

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


@tool("Open a URL (or a Google search) in the browser.",
      {"url_or_query": "Full URL, or search words", "browser": "Optional: 'Brave Browser', 'Google Chrome', 'Safari', 'Arc'"}, category="web")
def open_in_browser(url_or_query: str, browser: str = "") -> str:
    url = url_or_query if re.match(r"^(https?://|www\.)", url_or_query) else \
        "https://www.google.com/search?q=" + urllib.parse.quote(url_or_query)
    if url.startswith("www."):
        url = "https://" + url
    b = browser.strip()
    alias = {
        "brave": "Brave Browser",
        "chrome": "Google Chrome",
        "safari": "Safari",
        "arc": "Arc",
        "firefox": "Firefox",
        "edge": "Microsoft Edge",
    }
    app = alias.get(b.lower(), b)
    subprocess.run(["open"] + (["-a", app] if app else []) + [url])
    return f"Opened {url}" + (f" in {app}" if app else "")


@tool("Play a video/song on YouTube (finds the top result and opens it).", {"query": "What to play"}, category="web")
def play_on_youtube(query: str) -> str:
    html = requests.get("https://www.youtube.com/results?search_query=" + urllib.parse.quote(query), headers=UA,
                        timeout=20).text
    ids = re.findall(r'"videoId":"([\w-]{11})"', html)
    if not ids:
        return "No video found."
    url = f"https://www.youtube.com/watch?v={ids[0]}"
    subprocess.run(["open", url])
    return f"Playing {url}"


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
