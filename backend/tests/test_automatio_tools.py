"""Unit tests for the Automatio community web search and fetch tools."""

import json
from unittest.mock import MagicMock, patch

import httpx
import pytest

_MODULE = "deerflow.community.automatio.tools"


@pytest.fixture(autouse=True)
def reset_warned():
    import deerflow.community.automatio.tools as automatio_mod

    automatio_mod._api_key_warned = set()
    yield
    automatio_mod._api_key_warned = set()


@pytest.fixture
def config():
    with patch(f"{_MODULE}.get_app_config") as get_app_config:
        tool_config = MagicMock()
        tool_config.model_extra = {"api_key": "test-automatio-key", "max_results": 5}
        get_app_config.return_value.get_tool_config.return_value = tool_config
        yield tool_config


def _serve(handler):
    """Route the module's httpx client through ``handler``."""
    client = httpx.Client
    return patch(f"{_MODULE}.httpx.Client", lambda **kwargs: client(transport=httpx.MockTransport(handler), **kwargs))


def _reply(data, status=200):
    return lambda request: httpx.Response(status, json={"success": True, "data": data})


def _search(query="deer", **kwargs):
    from deerflow.community.automatio.tools import web_search_tool

    return json.loads(web_search_tool.invoke({"query": query, **kwargs}))


def _fetch(url="https://example.com/page"):
    from deerflow.community.automatio.tools import web_fetch_tool

    return web_fetch_tool.invoke({"url": url})


class TestApiKey:
    def test_config_key_wins(self, config):
        from deerflow.community.automatio.tools import _get_api_key

        with patch.dict("os.environ", {"AUTOMATIO_API_KEY": "env-key"}):
            assert _get_api_key("web_search") == "test-automatio-key"

    def test_falls_back_to_env(self, config):
        from deerflow.community.automatio.tools import _get_api_key

        config.model_extra = {}
        with patch.dict("os.environ", {"AUTOMATIO_API_KEY": "env-key"}):
            assert _get_api_key("web_search") == "env-key"

    def test_missing_key_makes_no_request(self, config):
        config.model_extra = {}
        with patch.dict("os.environ", {}, clear=True), _serve(pytest.fail):
            assert _search()["error"] == "AUTOMATIO_API_KEY is not configured"
            assert _fetch() == "Error: AUTOMATIO_API_KEY is not configured"


class TestWebSearch:
    def test_sends_query_and_normalizes_results(self, config):
        seen = []

        def handler(request):
            seen.append(request)
            return _reply({"results": [{"title": "Deer", "url": "https://example.com/deer", "description": "About deer", "content": ""}]})(request)

        with _serve(handler):
            parsed = _search("  deer  ")

        assert str(seen[0].url) == "https://automatio.ai/api/v1/tools/web_search"
        assert seen[0].headers["Authorization"] == "Bearer test-automatio-key"
        assert json.loads(seen[0].content) == {"query": "deer"}
        assert parsed["results"] == [{"title": "Deer", "url": "https://example.com/deer", "snippet": "About deer"}]
        assert parsed["total_results"] == 1

    def test_caller_max_results_wins_over_config(self, config):
        rows = [{"title": str(i), "url": f"https://example.com/{i}"} for i in range(8)]
        with _serve(_reply({"results": rows})):
            assert _search()["total_results"] == 5
            assert _search(max_results=2)["total_results"] == 2

    @pytest.mark.parametrize("data", [{}, {"results": []}])
    def test_no_results(self, config, data):
        with _serve(_reply(data)):
            assert _search()["error"] == "No results found"

    @pytest.mark.parametrize("data", [{"results": "oops"}, {"results": ["oops"]}])
    def test_malformed_results(self, config, data):
        with _serve(_reply(data)):
            assert _search()["error"] == "Automatio returned an unexpected response format"

    def test_http_error(self, config):
        with _serve(_reply({}, status=402)):
            assert _search()["error"] == "Automatio API error: HTTP 402"

    def test_tool_failure_is_reported(self, config):
        with _serve(lambda request: httpx.Response(200, json={"success": False, "error": "out of credits"})):
            assert _search()["error"] == "Automatio error: out of credits"


class TestWebFetch:
    def test_returns_title_and_content(self, config):
        seen = []

        def handler(request):
            seen.append(request)
            return _reply({"title": "Page", "content": "Body"})(request)

        with _serve(handler):
            assert _fetch() == "# Page\n\nBody"

        assert str(seen[0].url) == "https://automatio.ai/api/v1/tools/web_read_url"
        assert json.loads(seen[0].content) == {"url": "https://example.com/page"}

    def test_truncates_long_content(self, config):
        with _serve(_reply({"content": "x" * 9000})):
            assert _fetch() == "# Untitled\n\n" + "x" * 4096

    def test_empty_page(self, config):
        with _serve(_reply({"title": "Page", "content": ""})):
            assert _fetch() == "Error: No content found"

    def test_private_url_is_refused_before_any_request(self, config):
        with _serve(pytest.fail):
            assert _fetch("http://169.254.169.254/latest/meta-data/").startswith("Error:")

    def test_network_error(self, config):
        def handler(request):
            raise httpx.ConnectError("no route", request=request)

        with _serve(handler):
            assert _fetch() == "Error: no route"
