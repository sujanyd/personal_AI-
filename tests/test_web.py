import httpx
import pytest

from jarvis.tools import web

DDG_HTML = """
<div><a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.python.org%2F&rut=x">Welcome to <b>Python</b>.org</a>
<a class="result__snippet" href="#">The official home of the Python Programming Language.</a></div>
<div><a rel="nofollow" class="result__a" href="https://docs.python.org/3/">Python 3 docs</a>
<a class="result__snippet" href="#">Documentation &amp; tutorials</a></div>
"""


def mock(handler):
    return lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.fixture
def routes(monkeypatch):
    table = {}

    def handler(request: httpx.Request) -> httpx.Response:
        for prefix, response in table.items():
            if str(request.url).startswith(prefix):
                return response(request) if callable(response) else response
        return httpx.Response(404)

    monkeypatch.setattr(web, "client_factory", mock(handler))
    return table


async def test_search_parses_results(routes, registry, ctx):
    routes["https://html.duckduckgo.com/html/"] = httpx.Response(200, text=DDG_HTML)
    res = await registry.get("web_search").run({"query": "python"}, ctx)
    assert res.ok
    assert res.data["results"][0] == {
        "title": "Welcome to Python .org",
        "url": "https://www.python.org/",
        "snippet": "The official home of the Python Programming Language.",
    }
    assert res.data["results"][1]["snippet"] == "Documentation & tutorials"


async def test_search_errors(routes, registry, ctx):
    routes["https://html.duckduckgo.com/html/"] = httpx.Response(503)
    assert "503" in (await registry.get("web_search").run({"query": "x"}, ctx)).content
    routes["https://html.duckduckgo.com/html/"] = httpx.Response(200, text="<html></html>")
    assert "No results" in (await registry.get("web_search").run({"query": "x"}, ctx)).content


async def test_weather(routes, registry, ctx):
    routes["https://geocoding-api.open-meteo.com"] = httpx.Response(
        200,
        json={
            "results": [
                {"name": "Kolkata", "country": "India", "latitude": 22.5, "longitude": 88.3}
            ]
        },
    )
    routes["https://api.open-meteo.com"] = httpx.Response(
        200,
        json={
            "current": {
                "temperature_2m": 24.1,
                "apparent_temperature": 25.0,
                "relative_humidity_2m": 60,
                "weather_code": 2,
                "wind_speed_10m": 8.5,
            },
            "daily": {
                "temperature_2m_max": [28.0],
                "temperature_2m_min": [17.5],
                "precipitation_probability_max": [10],
            },
        },
    )
    res = await registry.get("weather").run({"city": "Kolkata"}, ctx)
    assert res.ok
    assert res.content.startswith("Kolkata, India: partly cloudy, 24.1°C")
    routes["https://geocoding-api.open-meteo.com"] = httpx.Response(200, json={})
    assert "couldn't find" in (await registry.get("weather").run({"city": "Atlantis"}, ctx)).content


async def test_wikipedia(routes, registry, ctx):
    routes["https://en.wikipedia.org/api/rest_v1/page/summary/Alan_Turing"] = httpx.Response(
        200,
        json={
            "title": "Alan Turing",
            "extract": "English mathematician.",
            "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Alan_Turing"}},
        },
    )
    res = await registry.get("wikipedia").run({"topic": "Alan Turing"}, ctx)
    assert res.content == "Alan Turing: English mathematician."
    assert not (await registry.get("wikipedia").run({"topic": "Qwxyz"}, ctx)).ok


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8765/api/memory",
        "http://localhost/",
        "http://10.0.0.1/admin",
        "http://169.254.169.254/latest/meta-data",
        "file:///etc/passwd",
    ],
)
async def test_fetch_blocks_private_addresses(url, registry, ctx):
    res = await registry.get("fetch_page").run({"url": url}, ctx)
    assert not res.ok


async def test_fetch_page_extracts_text(routes, registry, ctx, monkeypatch):
    async def public(url):
        return None

    monkeypatch.setattr(web, "assert_public_host", public)
    routes["https://example.com"] = httpx.Response(
        200,
        headers={"content-type": "text/html"},
        text="<html><head><title>x</title><script>evil()</script></head>"
        "<body><h1>Hello</h1><p>World &amp; friends</p></body></html>",
    )
    res = await registry.get("fetch_page").run({"url": "example.com"}, ctx)
    assert res.content == "Hello\nWorld & friends"


def test_html_to_text_strips_noise():
    assert web.html_to_text("<style>a{}</style><nav>menu</nav><p>keep</p>") == "keep"


async def test_search_falls_back_to_wikipedia_when_blocked(routes, registry, ctx):
    routes["https://html.duckduckgo.com/html/"] = httpx.Response(202, text="challenge")
    routes["https://en.wikipedia.org/w/api.php"] = httpx.Response(
        200,
        json={
            "query": {"search": [{"title": "Python (language)", "snippet": "A <b>language</b>"}]}
        },
    )
    res = await registry.get("web_search").run({"query": "python"}, ctx)
    assert res.ok and res.data["source"] == "Wikipedia"
    assert res.data["results"][0]["url"] == "https://en.wikipedia.org/wiki/Python_%28language%29"
    assert "A language" in res.content
