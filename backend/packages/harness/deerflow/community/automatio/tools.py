"""
Web search and fetch tools powered by Automatio.

Automatio is a hosted API. ``web_search`` calls its search tool, which returns a
ranked list of titles, URLs and short snippets. ``web_fetch`` calls its page
reader, which returns the main content of one page as markdown.

An API key (``AUTOMATIO_API_KEY``) is required. Sign up at https://automatio.ai
to get one.
"""

import json
import logging
import os

import httpx
from langchain.tools import tool

from deerflow.community.provider_credentials import resolve_api_key
from deerflow.community.search_max_results import coerce_max_results
from deerflow.community.url_safety import safe_public_result_url, validate_hosted_fetch_url
from deerflow.config import get_app_config

logger = logging.getLogger(__name__)

_AUTOMATIO_BASE_URL = "https://automatio.ai/api/v1/tools"
# Reading a slow page can take longer than a search.
_AUTOMATIO_TIMEOUT = 60
_AUTOMATIO_FETCH_MAX_CHARS = 4096
_api_key_warned: set[str] = set()


def _get_api_key(tool_name: str) -> str | None:
    config = get_app_config().get_tool_config(tool_name)
    configured = resolve_api_key((config.model_extra or {}).get("api_key")) if config is not None else None
    return configured or resolve_api_key(os.getenv("AUTOMATIO_API_KEY"))


def _missing_key_message(tool_name: str) -> str:
    if tool_name not in _api_key_warned:
        _api_key_warned.add(tool_name)
        logger.warning("Automatio API key is not set for '%s'. Set AUTOMATIO_API_KEY in your environment or provide api_key in config.yaml. Sign up at https://automatio.ai", tool_name)
    return "AUTOMATIO_API_KEY is not configured"


def _automatio_request(tool_name: str, api_key: str, payload: dict) -> tuple[dict | None, str | None]:
    """Call one Automatio tool.

    Returns ``(data, None)`` on success or ``(None, error_message)``, so that a
    failed request reaches the model as a tool result and not as an exception.
    """
    headers = {"Authorization": f"Bearer {api_key}"}

    try:
        with httpx.Client(timeout=_AUTOMATIO_TIMEOUT) as client:
            response = client.post(f"{_AUTOMATIO_BASE_URL}/{tool_name}", headers=headers, json=payload)
        response.raise_for_status()
        body = response.json()
    except httpx.HTTPStatusError as e:
        logger.error("Automatio API returned HTTP %s: %s", e.response.status_code, (e.response.text or "")[:500])
        return None, f"Automatio API error: HTTP {e.response.status_code}"
    except Exception as e:
        logger.error("Automatio request failed: %s: %s", type(e).__name__, str(e)[:500])
        return None, str(e)[:500]

    if isinstance(body, dict) and body.get("success") is False:
        message = str(body.get("error") or "the tool reported a failure")[:500]
        logger.error("Automatio %s failed: %s", tool_name, message)
        return None, f"Automatio error: {message}"
    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, dict):
        logger.error("Automatio returned an unexpected payload type: %s", type(body).__name__)
        return None, "Automatio returned an unexpected response format"
    return data, None


@tool("web_search", parse_docstring=True)
def web_search_tool(query: str, max_results: int | None = None) -> str:
    """Search the web for information. Use this tool to find current information, news, articles, and facts from the internet.

    Args:
        query: Search keywords or a question describing what you want to find. Be specific for better results.
        max_results: Maximum number of results to return. If omitted, uses the configured value (default 5).
    """
    config = get_app_config().get_tool_config("web_search")
    config_extra = (config.model_extra or {}) if config is not None else {}
    # Honor the caller-supplied max_results; fall back to config only when omitted.
    if max_results is None:
        max_results = config_extra.get("max_results")
    max_results = coerce_max_results(max_results, provider="Automatio", logger=logger)

    api_key = _get_api_key("web_search")
    if not api_key:
        return json.dumps({"error": _missing_key_message("web_search"), "query": query}, ensure_ascii=False)

    data, error = _automatio_request("web_search", api_key, {"query": query.strip()})
    if error is not None:
        return json.dumps({"error": error, "query": query}, ensure_ascii=False)

    found = data.get("results")
    if found is None:
        found = []
    sources = [item for item in found if isinstance(item, dict)] if isinstance(found, list) else []
    if not isinstance(found, list) or (found and not sources):
        logger.error("Automatio returned an unexpected 'results' payload")
        return json.dumps({"error": "Automatio returned an unexpected response format", "query": query}, ensure_ascii=False)
    if not sources:
        return json.dumps({"error": "No results found", "query": query}, ensure_ascii=False)

    results = [
        {
            "title": source.get("title") or "",
            "url": safe_public_result_url(source.get("url")),
            "snippet": source.get("description") or "",
        }
        for source in sources[:max_results]
    ]
    return json.dumps({"query": query, "total_results": len(results), "results": results}, indent=2, ensure_ascii=False)


@tool("web_fetch", parse_docstring=True)
def web_fetch_tool(url: str) -> str:
    """Fetch the contents of a web page at a given URL.
    Only fetch EXACT URLs that have been provided directly by the user or have been returned in results from the web_search and web_fetch tools.
    This tool can NOT access content that requires authentication, such as private Google Docs or pages behind login walls.
    Do NOT add www. to URLs that do NOT have them.
    URLs must include the schema: https://example.com is a valid URL while example.com is an invalid URL.

    Args:
        url: The URL to fetch the contents of.
    """
    target_error = validate_hosted_fetch_url(url)
    if target_error:
        return target_error
    api_key = _get_api_key("web_fetch")
    if not api_key:
        return f"Error: {_missing_key_message('web_fetch')}"

    data, error = _automatio_request("web_read_url", api_key, {"url": url})
    if error is not None:
        return f"Error: {error}"

    content = data.get("content")
    content = content[:_AUTOMATIO_FETCH_MAX_CHARS] if isinstance(content, str) else ""
    if not content:
        return "Error: No content found"

    title = data.get("title") or "Untitled"
    return f"# {title}\n\n{content}"
