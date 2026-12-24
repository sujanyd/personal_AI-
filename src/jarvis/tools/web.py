"""Web tools: search, read a page, weather, encyclopedia lookups.

All of them use free, key-less endpoints (DuckDuckGo HTML, Open-Meteo, Wikipedia REST).
``fetch_page`` refuses private and loopback addresses so a prompt-injected page can't make
Jarvis probe the user's router or local services (SSRF).
"""

from __future__ import annotations

import asyncio
import html
import ipaddress
import re
import socket
from collections.abc import Callable
from urllib.parse import parse_qs, quote, unquote, urlparse

import httpx
from pydantic import BaseModel, Field

from jarvis.tools.base import ToolContext, ToolResult, tool

USER_AGENT = "Mozilla/5.0 (compatible; JarvisAssistant/1.0; +https://github.com/)"
ClientFactory = Callable[[], httpx.AsyncClient]


def default_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=12.0, follow_redirects=True, headers={"User-Agent": USER_AGENT}
    )


# Tests swap this for an httpx.MockTransport-backed client.
client_factory: ClientFactory = default_client


def html_to_text(raw: str, limit: int = 8000) -> str:
    raw = re.sub(r"(?is)<(script|style|noscript|svg|head|nav|footer)[^>]*>.*?</\1>", " ", raw)
    raw = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</li>|</h[1-6]>", "\n", raw)
    text = html.unescape(re.sub(r"<[^>]+>", " ", raw))
    lines = [" ".join(line.split()) for line in text.splitlines()]
    text = "\n".join(line for line in lines if len(line) > 1)
    return text[:limit]


async def assert_public_host(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("only http(s) URLs can be fetched")
    host = parsed.hostname
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise ValueError(f"can't resolve {host}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise ValueError(f"refusing to fetch private address {host} ({ip})")


def parse_ddg(raw: str, limit: int) -> list[dict[str, str]]:
    results = []
    blocks = re.findall(
        r'(?is)<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>(.*?)'
        r'(?=<a[^>]+class="result__a"|$)',
        raw,
    )
    for href, title, rest in blocks:
        if "uddg=" in href:
            href = unquote(parse_qs(urlparse(href).query).get("uddg", [href])[0])
        snippet = re.search(r'(?is)class="result__snippet"[^>]*>(.*?)</a>', rest)
        results.append(
            {
                "title": html_to_text(title, 200),
                "url": href,
                "snippet": html_to_text(snippet.group(1), 300) if snippet else "",
            }
        )
        if len(results) >= limit:
            break
    return results


class SearchArgs(BaseModel):
    query: str = Field(min_length=1, max_length=300)
    limit: int = Field(5, ge=1, le=10)


@tool("web_search", "Search the web and return titles, links and snippets", tags=("web",))
async def web_search(args: SearchArgs, ctx: ToolContext) -> ToolResult:
    async with client_factory() as client:
        resp = await client.post("https://html.duckduckgo.com/html/", data={"q": args.query})
        # DuckDuckGo answers 202 with a challenge page when it throttles automated clients;
        # Wikipedia's search API is a dependable second source for those moments.
        results = parse_ddg(resp.text, args.limit) if resp.status_code == 200 else []
        source = "web"
        if not results:
            results = await _wiki_search(client, args.query, args.limit)
            source = "Wikipedia"
    if not results:
        if resp.status_code != 200:
            return ToolResult.error(
                f"search failed with HTTP {resp.status_code} (the search engine may be "
                "rate-limiting; try again in a minute)"
            )
        return ToolResult.error(f"No results for {args.query!r}")
    text = (
        "(web search unavailable/rate-limited; showing Wikipedia encyclopedia results, "
        "which may not reflect recent news)\n"
        if source != "web"
        else ""
    )
    text += "\n".join(
        f"{i}. {r['title']} - {r['url']}\n   {r['snippet']}" for i, r in enumerate(results, 1)
    )
    return ToolResult.success(text, results=results, source=source)


async def _wiki_search(client: httpx.AsyncClient, query: str, limit: int) -> list[dict[str, str]]:
    try:
        resp = await client.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": limit,
                "format": "json",
            },
        )
        if resp.status_code != 200:
            return []
        hits = resp.json().get("query", {}).get("search", [])
    except (httpx.HTTPError, ValueError, AttributeError):
        return []
    return [
        {
            "title": h.get("title", ""),
            "url": "https://en.wikipedia.org/wiki/" + quote(h.get("title", "").replace(" ", "_")),
            # search snippets wrap matches in <span>; drop tags without adding spaces
            "snippet": html.unescape(re.sub(r"<[^>]+>", "", h.get("snippet", "")))[:300],
        }
        for h in hits[:limit]
        if isinstance(h, dict)
    ]


class FetchArgs(BaseModel):
    url: str


MAX_PAGE_BYTES = 2_000_000
MAX_REDIRECTS = 5


async def safe_get(client: httpx.AsyncClient, url: str) -> tuple[httpx.Response, bytes, str]:
    """GET that re-checks every redirect hop against the SSRF guard and caps the body size."""
    for _ in range(MAX_REDIRECTS + 1):
        await assert_public_host(url)
        async with client.stream("GET", url, follow_redirects=False) as resp:
            if resp.is_redirect and "location" in resp.headers:
                url = str(resp.url.join(resp.headers["location"]))
                continue
            body = bytearray()
            async for chunk in resp.aiter_bytes():
                body.extend(chunk)
                if len(body) > MAX_PAGE_BYTES:
                    break
            return resp, bytes(body[:MAX_PAGE_BYTES]), url
    raise ValueError(f"too many redirects (>{MAX_REDIRECTS})")


@tool("fetch_page", "Download a public web page and return its readable text", tags=("web",))
async def fetch_page(args: FetchArgs, ctx: ToolContext) -> ToolResult:
    url = args.url if re.match(r"^[a-z][a-z0-9+.-]*://", args.url, re.I) else "https://" + args.url
    try:
        async with client_factory() as client:
            resp, body, final_url = await safe_get(client, url)
    except ValueError as exc:
        return ToolResult.error(str(exc))
    except httpx.HTTPError as exc:
        return ToolResult.error(f"couldn't download {url}: {type(exc).__name__}")
    if resp.status_code >= 400:
        return ToolResult.error(f"HTTP {resp.status_code} for {final_url}")
    kind = resp.headers.get("content-type", "")
    if kind and not kind.startswith(("text/", "application/json", "application/xhtml")):
        return ToolResult.error(f"{final_url} is {kind.split(';')[0]}, not a readable page")
    text = body.decode(resp.encoding or "utf-8", errors="replace")
    text = html_to_text(text) if "html" in kind or not kind else text[:8000]
    return ToolResult.success(text or "(page has no readable text)", url=final_url)


WEATHER_CODES = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "freezing fog",
    51: "light drizzle",
    53: "drizzle",
    55: "heavy drizzle",
    61: "light rain",
    63: "rain",
    65: "heavy rain",
    71: "light snow",
    73: "snow",
    75: "heavy snow",
    80: "rain showers",
    81: "heavy showers",
    82: "violent showers",
    95: "thunderstorm",
    96: "thunderstorm with hail",
    99: "severe thunderstorm",
}


class WeatherArgs(BaseModel):
    city: str | None = Field(None, description="City name; defaults to the user's home city")


@tool("weather", "Current weather and today's forecast for a city", tags=("web",))
async def weather(args: WeatherArgs, ctx: ToolContext) -> ToolResult:
    city = (args.city or ctx.settings.city).strip()
    async with client_factory() as client:
        geo = await client.get(
            "https://geocoding-api.open-meteo.com/v1/search", params={"name": city, "count": 1}
        )
        places = geo.json().get("results") if geo.status_code == 200 else None
        if not places:
            return ToolResult.error(f"I couldn't find a place called {city!r}")
        p = places[0]
        fc = await client.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": p["latitude"],
                "longitude": p["longitude"],
                "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,"
                "wind_speed_10m",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "timezone": "auto",
                "forecast_days": 1,
            },
        )
    if fc.status_code != 200:
        return ToolResult.error(f"weather service returned HTTP {fc.status_code}")
    data = fc.json()
    cur, day = data["current"], data["daily"]
    desc = WEATHER_CODES.get(int(cur["weather_code"]), "unknown conditions")
    place = ", ".join(x for x in (p.get("name"), p.get("country")) if x)
    text = (
        f"{place}: {desc}, {cur['temperature_2m']}°C (feels {cur['apparent_temperature']}°C), "
        f"humidity {cur['relative_humidity_2m']}%, wind {cur['wind_speed_10m']} km/h. "
        f"Today {day['temperature_2m_min'][0]}–{day['temperature_2m_max'][0]}°C, "
        f"{day['precipitation_probability_max'][0]}% chance of rain."
    )
    return ToolResult.success(text, place=place, current=cur)


class WikiArgs(BaseModel):
    topic: str = Field(min_length=1, max_length=200)


@tool("wikipedia", "Short encyclopedia summary of a person, place or concept", tags=("web",))
async def wikipedia(args: WikiArgs, ctx: ToolContext) -> ToolResult:
    title = quote(args.topic.strip().replace(" ", "_"))
    async with client_factory() as client:
        resp = await client.get(f"https://en.wikipedia.org/api/rest_v1/page/summary/{title}")
    if resp.status_code == 404:
        return ToolResult.error(f"No encyclopedia article for {args.topic!r}")
    if resp.status_code != 200:
        return ToolResult.error(f"Wikipedia returned HTTP {resp.status_code}")
    data = resp.json()
    url = data.get("content_urls", {}).get("desktop", {}).get("page", "")
    return ToolResult.success(f"{data.get('title')}: {data.get('extract', '')}", url=url)
