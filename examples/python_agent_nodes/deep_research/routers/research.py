"""Research execution router with pluggable web search."""

from __future__ import annotations

import json
import os
from typing import List

from agentfield import AgentRouter

from schemas import Citation, ResearchFindings, SearchQueries, TaskResult


research_router = AgentRouter(prefix="research")

PARALLEL_MCP_URL = "https://search.parallel.ai/mcp"
SERPLY_SEARCH_URL = "https://api.serply.io/v1/search"
# Serply treats `num` as an approximate upper bound with a ceiling of 10, so a
# response can hold more rows than requested. Ask for the ceiling and trim to
# the example's own budget client-side rather than trusting the count back.
SERPLY_REQUEST_LIMIT = 10
SERPLY_MAX_RESULTS = 5
# Keenable answers without a key on its public endpoint, which only asks the
# caller to name itself. KEENABLE_API_KEY switches to the keyed endpoint, which
# lifts the keyless rate limit. Five results per query matches the Tavily path.
KEENABLE_PUBLIC_SEARCH_URL = "https://api.keenable.ai/v1/search/public"
KEENABLE_SEARCH_URL = "https://api.keenable.ai/v1/search"
KEENABLE_APP_TITLE = "agentfield"
KEENABLE_MAX_RESULTS = 5
# Outcrawl search needs a bearer key (OUTCRAWL_API_KEY). Five results per query
# matches the Tavily path.
OUTCRAWL_SEARCH_URL = "https://api.outcrawl.ai/v1/search"
OUTCRAWL_MAX_RESULTS = 5
# SpecStream search needs a bearer key (SPECSTREAM_API_KEY) and uses the fast
# tier. Five results per query matches the Tavily path.
SPECSTREAM_SEARCH_URL = "https://api.specstream.ai/v1/web-search"
SPECSTREAM_MAX_RESULTS = 5
SUPPORTED_SEARCH_PROVIDERS = (
    "tavily",
    "parallel",
    "serply",
    "keenable",
    "outcrawl",
    "specstream",
)


def _search_provider() -> str:
    """Return the explicitly selected backend while preserving Tavily by default."""
    provider = os.getenv("SEARCH_PROVIDER", "tavily").strip().lower() or "tavily"
    if provider not in SUPPORTED_SEARCH_PROVIDERS:
        supported = ", ".join(SUPPORTED_SEARCH_PROVIDERS)
        raise ValueError(
            f"Unsupported SEARCH_PROVIDER '{provider}'. Expected one of: {supported}"
        )
    return provider


def _parallel_request(query: str, request_id: int) -> dict:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "tools/call",
        "params": {
            "name": "web_search",
            "arguments": {
                "objective": query,
                "search_queries": [query],
            },
        },
    }


def _parallel_results(response: object) -> list[dict]:
    """Decode one Parallel MCP response into the example's existing result shape."""
    if not isinstance(response, dict):
        raise ValueError("Parallel returned an invalid JSON-RPC response")
    if response.get("error") is not None:
        raise ValueError("Parallel returned a JSON-RPC error")

    result = response.get("result")
    if not isinstance(result, dict) or result.get("isError") is True:
        raise ValueError("Parallel returned an MCP tool error")

    content = result.get("content")
    if not isinstance(content, list):
        raise ValueError("Parallel returned no MCP content")

    payload = None
    for block in content:
        if not isinstance(block, dict) or block.get("type") != "text":
            continue
        text = block.get("text")
        if not isinstance(text, str):
            continue
        try:
            candidate = json.loads(text)
        except ValueError:
            continue
        if isinstance(candidate, dict) and isinstance(candidate.get("results"), list):
            payload = candidate
            break

    if payload is None:
        raise ValueError("Parallel returned invalid web_search content")

    normalized = []
    for item in payload["results"]:
        if not isinstance(item, dict):
            continue
        url = item.get("url")
        title = item.get("title")
        if not isinstance(url, str) or not url.strip():
            continue
        if not isinstance(title, str) or not title.strip():
            continue

        excerpts = item.get("excerpts", [])
        if isinstance(excerpts, str):
            excerpts = [excerpts]
        if not isinstance(excerpts, list):
            excerpts = []
        text = "\n\n".join(
            excerpt.strip()
            for excerpt in excerpts
            if isinstance(excerpt, str) and excerpt.strip()
        )
        normalized.append(
            {
                "title": title,
                "url": url,
                "content": text,
                "raw_content": text,
            }
        )

    return normalized


def _serply_error(status: int, response: object) -> str:
    """Prefer Serply's own `detail` text over a bare status code, when it sends one."""
    message = f"Serply returned HTTP status {status}"
    if isinstance(response, dict):
        detail = response.get("detail")
        if isinstance(detail, str) and detail.strip():
            return f"{message}: {detail.strip()}"
    return message


def _serply_results(response: object) -> list[dict]:
    """Decode one Serply search response into the example's existing result shape."""
    if not isinstance(response, dict):
        raise ValueError("Serply returned an invalid JSON response")

    results = response.get("results")
    if not isinstance(results, list):
        raise ValueError("Serply returned no results array")

    normalized = []
    for item in results:
        if not isinstance(item, dict):
            continue
        url = item.get("link")
        title = item.get("title")
        if not isinstance(url, str) or not url.strip():
            continue
        if not isinstance(title, str) or not title.strip():
            continue

        description = item.get("description")
        text = description.strip() if isinstance(description, str) else ""
        normalized.append(
            {
                "title": title,
                "url": url,
                "content": text,
                "raw_content": text,
            }
        )

    return normalized


def _keenable_error(status: int, response: object) -> str:
    """Prefer Keenable's own `message` text over a bare status code, when it sends one."""
    message = f"Keenable returned HTTP status {status}"
    if isinstance(response, dict):
        text = response.get("message")
        if isinstance(text, str) and text.strip():
            return f"{message}: {text.strip()}"
    return message


def _keenable_results(response: object) -> list[dict]:
    """Decode one Keenable search response into the example's existing result shape."""
    if not isinstance(response, dict):
        raise ValueError("Keenable returned an invalid JSON response")

    results = response.get("results")
    if not isinstance(results, list):
        raise ValueError("Keenable returned no results array")

    normalized = []
    for item in results:
        if not isinstance(item, dict):
            continue
        url = item.get("url")
        title = item.get("title")
        if not isinstance(url, str) or not url.strip():
            continue
        if not isinstance(title, str) or not title.strip():
            continue

        # The page text lives in `snippet`; `description` is only a fallback.
        snippet = item.get("snippet")
        if not isinstance(snippet, str) or not snippet.strip():
            snippet = item.get("description")
        text = snippet.strip() if isinstance(snippet, str) else ""
        normalized.append(
            {
                "title": title,
                "url": url,
                "content": text,
                "raw_content": text,
            }
        )

    return normalized


def _outcrawl_error(status: int, response: object) -> str:
    """Prefer Outcrawl's own `message` text over a bare status code, when it sends one."""
    message = f"Outcrawl returned HTTP status {status}"
    if isinstance(response, dict):
        text = response.get("message")
        if isinstance(text, str) and text.strip():
            return f"{message}: {text.strip()}"
    return message


def _outcrawl_results(response: object) -> list[dict]:
    """Decode one Outcrawl search response into the example's existing result shape."""
    if not isinstance(response, dict):
        raise ValueError("Outcrawl returned an invalid JSON response")

    hits = response.get("hits")
    if not isinstance(hits, list):
        raise ValueError("Outcrawl returned no hits array")

    normalized = []
    for item in hits:
        if not isinstance(item, dict):
            continue
        url = item.get("url")
        title = item.get("title")
        if not isinstance(url, str) or not url.strip():
            continue
        if not isinstance(title, str) or not title.strip():
            continue

        snippet = item.get("snippet")
        text = snippet.strip() if isinstance(snippet, str) else ""
        normalized.append(
            {
                "title": title,
                "url": url,
                "content": text,
                "raw_content": text,
            }
        )

    return normalized


def _specstream_error(status: int, response: object) -> str:
    """Prefer SpecStream's own `error.message` text over a bare status code."""
    message = f"SpecStream returned HTTP status {status}"
    if isinstance(response, dict):
        error = response.get("error")
        if isinstance(error, dict):
            text = error.get("message")
            if isinstance(text, str) and text.strip():
                return f"{message}: {text.strip()}"
    return message


def _specstream_results(response: object) -> list[dict]:
    """Decode one SpecStream search response into the example's existing result shape."""
    if not isinstance(response, dict):
        raise ValueError("SpecStream returned an invalid JSON response")

    data = response.get("data")
    sources = data.get("sources") if isinstance(data, dict) else None
    if not isinstance(sources, list):
        raise ValueError("SpecStream returned no data.sources array")

    normalized = []
    for item in sources:
        if not isinstance(item, dict):
            continue
        url = item.get("url")
        if not isinstance(url, str) or not url.strip():
            continue
        title = item.get("title")
        if not isinstance(title, str) or not title.strip():
            title = url

        snippet = item.get("snippet")
        text = snippet.strip() if isinstance(snippet, str) else ""
        if not text:
            highlights = item.get("highlights")
            if isinstance(highlights, list):
                text = " ".join(
                    part.strip()
                    for part in highlights
                    if isinstance(part, str) and part.strip()
                )
        normalized.append(
            {
                "title": title,
                "url": url,
                "content": text,
                "raw_content": text,
            }
        )

    return normalized


def _execute_tavily_search(queries: List[str]) -> list[dict]:
    try:
        from tavily import TavilyClient
    except ImportError:
        raise ImportError("tavily-python not installed. Run: pip install tavily-python")

    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError("TAVILY_API_KEY environment variable not set")

    client = TavilyClient(api_key=api_key)
    all_results = []
    for query in queries:
        try:
            result = client.search(
                query=query,
                search_depth="advanced",
                max_results=5,
                include_answer=False,
                include_raw_content=True,
            )
            all_results.append(result)
        except Exception as e:
            all_results.append({"error": str(e), "query": query})
    return all_results


async def _execute_parallel_search(queries: List[str]) -> list[dict]:
    import aiohttp

    headers = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
    }
    timeout = aiohttp.ClientTimeout(total=30)
    all_results = []

    async with aiohttp.ClientSession(timeout=timeout) as session:
        for request_id, query in enumerate(queries, start=1):
            try:
                async with session.post(
                    PARALLEL_MCP_URL,
                    json=_parallel_request(query, request_id),
                    headers=headers,
                ) as response:
                    if response.status < 200 or response.status >= 300:
                        raise ValueError(
                            f"Parallel returned HTTP status {response.status}"
                        )
                    envelope = await response.json(content_type=None)
                all_results.append({"results": _parallel_results(envelope)})
            except Exception as e:
                all_results.append({"error": str(e), "query": query})

    return all_results


async def _execute_serply_search(queries: List[str]) -> list[dict]:
    import aiohttp

    api_key = os.getenv("SERPLY_API_KEY")
    if not api_key:
        raise ValueError("SERPLY_API_KEY environment variable not set")

    headers = {
        "Accept": "application/json",
        "X-Api-Key": api_key,
    }
    timeout = aiohttp.ClientTimeout(total=30)
    all_results = []

    async with aiohttp.ClientSession(timeout=timeout) as session:
        for query in queries:
            try:
                async with session.get(
                    SERPLY_SEARCH_URL,
                    params={"q": query, "num": SERPLY_REQUEST_LIMIT},
                    headers=headers,
                ) as response:
                    status = response.status
                    try:
                        payload = await response.json(content_type=None)
                    except Exception:
                        payload = None
                    if status < 200 or status >= 300:
                        raise ValueError(_serply_error(status, payload))
                all_results.append(
                    {"results": _serply_results(payload)[:SERPLY_MAX_RESULTS]}
                )
            except Exception as e:
                all_results.append({"error": str(e), "query": query})

    return all_results


async def _execute_keenable_search(queries: List[str]) -> list[dict]:
    import aiohttp

    headers = {
        "Accept": "application/json",
        "X-Keenable-Title": KEENABLE_APP_TITLE,
    }
    url = KEENABLE_PUBLIC_SEARCH_URL
    api_key = os.getenv("KEENABLE_API_KEY")
    if api_key:
        headers["X-API-Key"] = api_key
        url = KEENABLE_SEARCH_URL
    timeout = aiohttp.ClientTimeout(total=30)
    all_results = []

    async with aiohttp.ClientSession(timeout=timeout) as session:
        for query in queries:
            try:
                async with session.post(
                    url,
                    json={"query": query, "max_results": KEENABLE_MAX_RESULTS},
                    headers=headers,
                ) as response:
                    status = response.status
                    try:
                        payload = await response.json(content_type=None)
                    except Exception:
                        payload = None
                    if status < 200 or status >= 300:
                        raise ValueError(_keenable_error(status, payload))
                all_results.append({"results": _keenable_results(payload)})
            except Exception as e:
                all_results.append({"error": str(e), "query": query})

    return all_results


async def _execute_outcrawl_search(queries: List[str]) -> list[dict]:
    import aiohttp

    api_key = os.getenv("OUTCRAWL_API_KEY")
    if not api_key:
        raise ValueError("OUTCRAWL_API_KEY environment variable not set")

    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    timeout = aiohttp.ClientTimeout(total=30)
    all_results = []

    async with aiohttp.ClientSession(timeout=timeout) as session:
        for query in queries:
            try:
                async with session.post(
                    OUTCRAWL_SEARCH_URL,
                    json={"query": query, "limit": OUTCRAWL_MAX_RESULTS},
                    headers=headers,
                ) as response:
                    status = response.status
                    try:
                        payload = await response.json(content_type=None)
                    except Exception:
                        payload = None
                    if status < 200 or status >= 300:
                        raise ValueError(_outcrawl_error(status, payload))
                all_results.append(
                    {"results": _outcrawl_results(payload)[:OUTCRAWL_MAX_RESULTS]}
                )
            except Exception as e:
                all_results.append({"error": str(e), "query": query})

    return all_results


async def _execute_specstream_search(queries: List[str]) -> list[dict]:
    import aiohttp

    api_key = os.getenv("SPECSTREAM_API_KEY")
    if not api_key:
        raise ValueError("SPECSTREAM_API_KEY environment variable not set")

    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    timeout = aiohttp.ClientTimeout(total=30)
    all_results = []

    async with aiohttp.ClientSession(timeout=timeout) as session:
        for query in queries:
            try:
                async with session.get(
                    SPECSTREAM_SEARCH_URL,
                    params={
                        "q": query,
                        "num": SPECSTREAM_MAX_RESULTS,
                        "speed": "fast",
                    },
                    headers=headers,
                ) as response:
                    status = response.status
                    try:
                        payload = await response.json(content_type=None)
                    except Exception:
                        payload = None
                    if status < 200 or status >= 300:
                        raise ValueError(_specstream_error(status, payload))
                all_results.append(
                    {"results": _specstream_results(payload)[:SPECSTREAM_MAX_RESULTS]}
                )
            except Exception as e:
                all_results.append({"error": str(e), "query": query})

    return all_results


@research_router.reasoner()
async def generate_search_queries(
    task_description: str,
    research_question: str,
    dependency_context: str = "",
) -> SearchQueries:
    """Generate focused search queries for a research task, optionally with dependency context."""
    context_section = ""
    if dependency_context:
        context_section = (
            "\n## DEPENDENCY CONTEXT\n"
            "You have answers from child tasks. Use this context to enhance your search queries:\n"
            f"{dependency_context}\n\n"
            "Your queries should:\n"
            "- Build on the provided context\n"
            "- Fill gaps or find additional information needed\n"
            "- Use context to make queries more specific and targeted\n"
        )

    response = await research_router.ai(
        system=(
            "You are a search query expert generating queries for a research task.\n\n"
            "## CONTEXT\n"
            "This task will be answered via web search.\n"
            "Generate queries optimized for finding specific answers.\n\n"
            f"{context_section}"
            "## YOUR TASK\n"
            "Generate 2-4 focused search queries optimized for web search.\n\n"
            "Each query should be:\n"
            "- Specific and targeted to answer the task question\n"
            "- Use relevant keywords and terminology\n"
            "- Cover different angles/aspects of the task\n"
            "- Designed to find specific answers, not general information\n\n"
            "Return ONLY a JSON object with a 'queries' array of search strings."
        ),
        user=(
            f"Research Question: {research_question}\n"
            f"Task (needs web search): {task_description}\n\n"
            f"{f'Context from dependencies: {dependency_context}' if dependency_context else ''}\n\n"
            f"Generate 2-4 search queries that will find specific answers to this question."
        ),
        schema=SearchQueries,
    )
    return response


@research_router.reasoner()
async def execute_search(queries: List[str]) -> dict:
    """Execute web search for given queries using the selected backend."""
    provider = _search_provider()
    if provider == "parallel":
        all_results = await _execute_parallel_search(queries)
    elif provider == "serply":
        all_results = await _execute_serply_search(queries)
    elif provider == "keenable":
        all_results = await _execute_keenable_search(queries)
    elif provider == "outcrawl":
        all_results = await _execute_outcrawl_search(queries)
    elif provider == "specstream":
        all_results = await _execute_specstream_search(queries)
    else:
        all_results = _execute_tavily_search(queries)

    # Combine results
    combined = {
        "results": [],
        "queries": queries,
    }

    for result in all_results:
        if "error" not in result and "results" in result:
            combined["results"].extend(result["results"])

    return combined


@research_router.reasoner()
async def synthesize_findings(
    task_description: str,
    research_question: str,
    search_results: dict,
) -> ResearchFindings:
    """Synthesize search results into structured findings with citations."""
    # Format search results for the prompt
    results_text = ""
    citations_data = []

    for idx, result in enumerate(search_results.get("results", [])[:10]):
        title = result.get("title", "Untitled")
        url = result.get("url", "")
        content = result.get("content", "")
        raw_content = result.get("raw_content", "")

        excerpt = raw_content[:500] if raw_content else content[:300]
        results_text += f"\n[{idx + 1}] {title}\nURL: {url}\nContent: {excerpt}\n"

        citations_data.append({"url": url, "title": title, "excerpt": excerpt})

    response = await research_router.ai(
        system=(
            "You are a research synthesis expert. Synthesize search results into "
            "structured findings with numbered points.\n\n"
            "Format findings as:\n"
            "1. First finding [1] (reference by number)\n"
            "2. Second finding [2]\n"
            "etc.\n\n"
            "Extract citations: for each numbered reference, provide URL, title, and excerpt.\n\n"
            "Assess confidence: 'high' if comprehensive, 'medium' if partial, 'low' if insufficient."
        ),
        user=(
            f"Research Question: {research_question}\n"
            f"Task: {task_description}\n\n"
            f"Search Results:{results_text}\n\n"
            f"Synthesize findings with numbered points and citations. "
            f"Reference sources by number [1], [2], etc."
        ),
        schema=ResearchFindings,
    )

    # Map citations from search results
    citation_map = {idx + 1: Citation(**c) for idx, c in enumerate(citations_data)}

    # Update citations in response based on references in findings
    final_citations = []
    for i in range(1, len(citations_data) + 1):
        if f"[{i}]" in response.findings and i in citation_map:
            final_citations.append(citation_map[i])

    response.citations = final_citations
    return response


@research_router.reasoner()
async def execute_research_task(
    task_id: str,
    task_description: str,
    research_question: str,
) -> TaskResult:
    """Orchestrate research execution: queries → search → synthesize."""
    # Generate search queries
    queries_response = await generate_search_queries(
        task_description, research_question
    )

    # Execute search
    search_results = await execute_search(queries_response.queries)

    # Synthesize findings
    findings_response = await synthesize_findings(
        task_description, research_question, search_results
    )

    # Convert to TaskResult
    sources = [f"{c.title} ({c.url})" for c in findings_response.citations]

    return TaskResult(
        task_id=task_id,
        description=task_description,
        findings=findings_response.findings,
        sources=sources,
        confidence=findings_response.confidence,
    )


@research_router.reasoner()
async def synthesize_from_dependencies(
    task_id: str,
    task_description: str,
    research_question: str,
    dependency_findings: List[TaskResult],
) -> TaskResult:
    """
    Synthesize answer for a parent task from its children's findings.

    This is for tasks that have dependencies - they synthesize from
    child task answers rather than searching the web.
    """
    # Format dependency findings for the prompt
    children_text = "\n\n".join(
        f"Child Task {idx + 1} ({dep.task_id}): {dep.description}\n"
        f"Answer: {dep.findings}\n"
        f"Sources: {', '.join(dep.sources) if dep.sources else 'N/A'}"
        for idx, dep in enumerate(dependency_findings)
    )

    response = await research_router.ai(
        system=(
            "You are answering a PARENT TASK by synthesizing answers from child tasks.\n\n"
            "## CONTEXT\n"
            "This is a parent task - it depends on child tasks that have already been answered.\n"
            "Your job is to combine the child answers to answer the parent question.\n\n"
            "## IMPORTANT\n"
            "- Do NOT search the web - use ONLY the provided child findings\n"
            "- Synthesize and combine the child answers\n"
            "- Create a coherent answer to the parent question\n"
            "- Reference which child tasks contributed to each point\n\n"
            "## OUTPUT FORMAT\n"
            "Provide a structured answer with numbered points.\n"
            "Reference child tasks like: 'Based on Child Task 1, ...'\n"
            "Assess confidence based on completeness of child answers."
        ),
        user=(
            f"Research Question: {research_question}\n\n"
            f"Parent Task: {task_description}\n\n"
            f"Child Task Answers:\n{children_text}\n\n"
            f"Synthesize an answer to the parent task by combining the child task findings. "
            f"Do not search - use only the provided child answers."
        ),
        schema=ResearchFindings,
    )

    # Collect sources from all dependencies
    all_sources = []
    for dep in dependency_findings:
        all_sources.extend(dep.sources)

    # Add references to child tasks
    child_refs = [f"Child task {dep.task_id}" for dep in dependency_findings]
    all_sources.extend(child_refs)

    return TaskResult(
        task_id=task_id,
        description=task_description,
        findings=response.findings,
        sources=list(set(all_sources)),  # Deduplicate
        confidence=response.confidence,
    )


@research_router.reasoner()
async def execute_research_task_with_context(
    task_id: str,
    task_description: str,
    research_question: str,
    dependency_findings: List[TaskResult],
) -> TaskResult:
    """
    Execute research task with dependency context for enhanced search.

    This is for parent tasks that need additional web search beyond
    what their children provide. Uses dependency context to enhance queries.
    """
    # Format dependency context for query generation
    dependency_context = "\n\n".join(
        f"Child Task {idx + 1} ({dep.task_id}): {dep.description}\n"
        f"Answer: {dep.findings}"
        for idx, dep in enumerate(dependency_findings)
    )

    # Generate enhanced search queries with context
    queries_response = await generate_search_queries(
        task_description=task_description,
        research_question=research_question,
        dependency_context=dependency_context,
    )

    # Execute search
    search_results = await execute_search(queries_response.queries)

    # Synthesize findings (can reference both search results and dependency context)
    results_text = ""
    citations_data = []

    for idx, result in enumerate(search_results.get("results", [])[:10]):
        title = result.get("title", "Untitled")
        url = result.get("url", "")
        content = result.get("content", "")
        raw_content = result.get("raw_content", "")

        excerpt = raw_content[:500] if raw_content else content[:300]
        results_text += f"\n[{idx + 1}] {title}\nURL: {url}\nContent: {excerpt}\n"

        citations_data.append({"url": url, "title": title, "excerpt": excerpt})

    # Synthesize with both search results and dependency context
    response = await research_router.ai(
        system=(
            "You are a research synthesis expert. Synthesize findings from web search "
            "AND dependency context into structured findings.\n\n"
            "## CONTEXT\n"
            "You have:\n"
            "1. Web search results (new information)\n"
            "2. Dependency context (answers from child tasks)\n\n"
            "## YOUR TASK\n"
            "Combine both sources to answer the task question comprehensively.\n"
            "Format findings as:\n"
            "1. First finding [1] (reference by number)\n"
            "2. Second finding [2]\n"
            "etc.\n\n"
            "Extract citations: for each numbered reference, provide URL, title, and excerpt.\n\n"
            "Assess confidence: 'high' if comprehensive, 'medium' if partial, 'low' if insufficient."
        ),
        user=(
            f"Research Question: {research_question}\n"
            f"Task: {task_description}\n\n"
            f"Dependency Context (from child tasks):\n{dependency_context}\n\n"
            f"Web Search Results:{results_text}\n\n"
            f"Synthesize findings combining both sources. "
            f"Reference web sources by number [1], [2], etc."
        ),
        schema=ResearchFindings,
    )

    # Map citations from search results
    citation_map = {idx + 1: Citation(**c) for idx, c in enumerate(citations_data)}

    # Update citations in response based on references in findings
    final_citations = []
    for i in range(1, len(citations_data) + 1):
        if f"[{i}]" in response.findings and i in citation_map:
            final_citations.append(citation_map[i])

    response.citations = final_citations

    # Collect sources from dependencies and search
    all_sources = []
    for dep in dependency_findings:
        all_sources.extend(dep.sources)
    all_sources.extend([f"{c.title} ({c.url})" for c in final_citations])

    return TaskResult(
        task_id=task_id,
        description=task_description,
        findings=response.findings,
        sources=list(set(all_sources)),  # Deduplicate
        confidence=response.confidence,
    )
