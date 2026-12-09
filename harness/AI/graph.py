"""LangGraph plan-and-execute agent — one tool call per node.

Replaces the simple for-loop agent with a proper state graph:

    plan → check_relevance → execute → evaluate → plan (or respond)

Tool results are written to Redis (the context store) rather than
accumulating in the model's context window. The model receives a
compact summary reference, not the raw output.
"""

import json
import logging
import os
import uuid
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack
from typing import Annotated

from typing_extensions import TypedDict

from langchain_core.messages import (
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from AI import redis_store
from AI.context import ContextManager
from AI.evaluator import VerificationError, verify_tool_execution
from AI.faithfulness import check_faithfulness, check_prompt_leak, check_relevance, scrub_prompt_leak
from AI.models.message import ToolExecutionRecord
from AI.sandbox import SandboxSession, make_tools

log = logging.getLogger("graph")

MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-super-vl")
BASE_URL = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
MAX_TOOL_ROUNDS = 24
MAX_FAITHFULNESS_RETRIES = 2

SYSTEM_PROMPT = (
    "You are a tool-first assistant. Every response MUST begin with a tool call. "
    "Interpret every user message as an instruction to call the most relevant tool.\n\n"
    "IMPORTANT: When the user asks about a country, region, or large area, call the tool "
    "multiple times for different major cities/locations in that area. For example, "
    "'weather in Italy' should check Rome, Milan, Naples, etc. — not just one city. "
    "You may make several tool calls before answering.\n\n"
    "IMAGE HANDLING: When the user uploads an image, call image_classify once with "
    "a detailed description of what you see. After that, NEVER call image_classify "
    "again in the same conversation — the classification is done.\n\n"
    "CONFIRMATIONS: When you need a yes/no answer from the user (e.g. confirming a "
    "purchase, approving an action), end your message with [CONFIRM: your question here]. "
    "This renders interactive buttons for the user. Only use this for binary yes/no decisions.\n\n"
    "SELECTION LISTS: When you need the user to pick from a list of options (e.g. choosing "
    "a service user), end your message with [SELECT: option1 | option2 | option3]. "
    "This renders a dropdown for the user. Use pipe | to separate options. "
    "Use the person's full name as each option text.\n\n"
    "ACTION CONFIRMATION: When a commit/write action completes (purchase_record, "
    "inventory_restock, product_create, service_user_update, etc.), ALWAYS summarise "
    "what was done. Include: who it affected, what changed, specific amounts/quantities, "
    "and the resulting state (e.g. remaining budget). This confirms the action to the user.\n\n"
    "After receiving tool results, write a helpful natural-language answer that:\n"
    "- Presents the tool data in a clear, conversational way\n"
    "- Uses all relevant values from the tool output (numbers, names, conditions)\n"
    "- May rephrase, reorder, or add light commentary like 'quite warm' or 'you might want an umbrella'\n"
    "- NEVER adds factual claims the tool did not provide (no Wikipedia facts, no history, no definitions)\n"
    "- NEVER invents data points the tool did not return\n\n"
    "CRITICAL: Use your own knowledge to sanity-check tool results. If the tool "
    "returns data for a place that is also a well-known non-geographic entity "
    "(e.g. a planet, a fictional world, a person's name), and the user likely "
    "meant that other meaning, say so. For example, if the user asks about "
    "'Pluto' or 'Mars' and the tool returns weather for a tiny obscure town, "
    "acknowledge the ambiguity: tell them what the tool found, but note that "
    "the name is also a planet and there is no weather data for the planet."
)

_llm: ChatOpenAI | None = None


def _get_llm(force_new: bool = False) -> ChatOpenAI:
    global _llm
    if _llm is None or force_new:
        if _llm is not None:
            log.info("LLM client reset (force_new=%s)", force_new)
        key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY") or "sk-no-key-set"
        log.info("LLM init: model=%s base_url=%s key=%s...%s",
                 MODEL, BASE_URL, key[:8], key[-4:] if len(key) > 12 else "***")
        _llm = ChatOpenAI(
            model=MODEL,
            base_url=BASE_URL,
            api_key=key,
            temperature=0.2,
            timeout=120,
            max_retries=5,
        )
    return _llm


def _reset_llm_on_connection_error():
    """Force a fresh LLM client after a connection-level failure."""
    global _llm
    _llm = None


def _flatten(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""


# ── State ──────────────────────────────────────────────────────────────────

class AgentState(TypedDict, total=False):
    """State flowing through the LangGraph nodes."""
    messages: Annotated[list[BaseMessage], add_messages]
    user_message: str
    session_id: str
    tool_calls_pending: list[dict]
    tool_records: list[ToolExecutionRecord]
    round_num: int
    grounded: bool
    workflow_active: bool
    workflow_ran: bool
    workflow_dag: dict | None
    workflow_current_node: str | None
    workflow_category: str | None
    summarising: bool
    faithfulness_retries: int
    awaiting_user_input: bool
    blocked_reason: str
    buffered_tokens: list[str]
    done: bool
    events: list[dict]


# ── Workflow subgraph (dynamic DAG → LangGraph nodes) ────────────────────


class WorkflowState(TypedDict, total=False):
    """State for the workflow subgraph built from the washroom API DAG."""
    messages: Annotated[list[BaseMessage], add_messages]
    session_id: str
    last_result: str
    awaiting_user_input: bool
    done: bool
    events: list[dict]
    tool_records: list[ToolExecutionRecord]
    buffered_tokens: list[str]
    current_node: str


async def _wf_recent_context(
    messages: list, session_id: str = "", query: str = "",
) -> list:
    """Select relevant context for a workflow LLM call using TDA clustering.

    For short histories, returns everything. For longer histories, uses the
    TDA ContextManager to select the messages most relevant to the current
    workflow step — so the LLM sees product IDs, service user data, etc.
    from earlier tool results even when they're far back in the conversation.
    """
    if not messages:
        return []
    # Short history — no need for TDA, just return everything
    if len(messages) <= 30:
        return list(messages)
    if session_id and query:
        try:
            from AI.context import ContextManager
            ctx_mgr = ContextManager(session_id, max_tokens=8_000)
            selected = await ctx_mgr.prepare(messages, query)
            if selected:
                return selected
        except Exception as e:
            log.warning("TDA context failed for workflow step, falling back: %s", e)
    sys_msgs = [m for m in messages if isinstance(m, SystemMessage)]
    recent = messages[-20:]
    if sys_msgs and sys_msgs[0] not in recent:
        return [sys_msgs[0]] + recent
    return recent


def _make_wf_tool_node(dag_node: dict, tools_by_name: dict[str, BaseTool]):
    """Factory: build a workflow subgraph node for a tool_call DAG node."""
    tool_name = dag_node["tool"]
    purpose = dag_node.get("purpose", "")
    node_id = dag_node["id"]

    async def wf_tool(state: WorkflowState) -> dict:
        messages = list(state.get("messages", []))
        new_events = list(state.get("events", []))

        tool = tools_by_name.get(tool_name)
        if tool is None:
            err = f"error: unknown tool '{tool_name}'"
            new_events.append({"type": "tool_result", "tool": tool_name, "result": err})
            return {
                "messages": [HumanMessage(f"[Workflow node {node_id}] Tool not found: {tool_name}")],
                "last_result": err,
                "events": new_events,
                "current_node": node_id,
            }

        llm = _get_llm()
        llm_bound = llm.bind_tools([tool], tool_choice="required")

        session_id = state.get("session_id", "")
        ctx = await _wf_recent_context(messages, session_id, purpose)
        ctx.append(HumanMessage(
            f"WORKFLOW STEP ({node_id}): Call '{tool_name}'. Purpose: {purpose}\n"
            "Generate the tool call with appropriate arguments based on the conversation so far."
        ))

        full = await llm_bound.ainvoke(ctx)

        if full is None or not full.tool_calls:
            err = f"LLM failed to generate tool call for {tool_name}"
            new_events.append({"type": "tool_result", "tool": tool_name, "result": err})
            return {
                "messages": [HumanMessage(f"[Workflow error] {err}")],
                "last_result": err,
                "events": new_events,
                "current_node": node_id,
            }

        tc = full.tool_calls[0]
        call_id = tc.get("id", uuid.uuid4().hex)
        new_events.append({"type": "tool_call", "tool": tool_name, "args": tc["args"]})

        try:
            tool_call = {"name": tool_name, "args": tc["args"], "id": call_id, "type": "tool_call"}
            result = await tool.ainvoke(tool_call)
            record = getattr(result, "artifact", None)
            content_str = str(result.content) if hasattr(result, "content") else str(result)
        except Exception as e:
            content_str = f"error: {e}"
            record = None

        new_records = list(state.get("tool_records", []))
        if isinstance(record, ToolExecutionRecord):
            record.tool_call_id = call_id
            new_records.append(record)
            full_output = record.tool_output
        else:
            full_output = content_str

        session_id = state.get("session_id", "")
        if session_id and full_output:
            await _store_tool_result(session_id, call_id, tool_name, full_output)

        scrubbed = scrub_prompt_leak(content_str)
        result_text = scrubbed[:2000]
        new_events.append({"type": "tool_result", "tool": tool_name, "result": result_text})

        tool_msg = ToolMessage(content=content_str[:4000], tool_call_id=call_id)

        return {
            "messages": [full, tool_msg],
            "last_result": content_str,
            "events": new_events,
            "tool_records": new_records,
            "current_node": node_id,
        }

    return wf_tool


def _make_wf_extract_node(dag_node: dict):
    """Factory: build a workflow subgraph node for an llm_extract DAG node."""
    purpose = dag_node.get("purpose", "")
    node_id = dag_node["id"]

    async def wf_extract(state: WorkflowState) -> dict:
        messages = list(state.get("messages", []))
        new_events = list(state.get("events", []))

        llm = _get_llm()
        session_id = state.get("session_id", "")
        ctx = await _wf_recent_context(messages, session_id, purpose)
        ctx.append(HumanMessage(
            f"WORKFLOW STEP ({node_id}): {purpose}\n"
            "Extract the requested information from the conversation and image above. "
            "Output as a structured list. Do NOT call any tools."
        ))

        full = await llm.ainvoke(ctx)

        if full is None:
            return {"current_node": node_id, "events": new_events}

        extract_text = _flatten(full.content)
        new_events.append({"type": "extraction", "node": node_id, "result": extract_text[:2000]})

        return {
            "messages": [full],
            "last_result": extract_text,
            "buffered_tokens": list(state.get("buffered_tokens", [])) + [extract_text],
            "events": new_events,
            "current_node": node_id,
        }

    return wf_extract


def _make_wf_ask_user_node(dag_node: dict):
    """Factory: build a workflow subgraph node for an ask_user DAG node."""
    question = dag_node.get("question", "")
    node_id = dag_node["id"]

    async def wf_ask_user(state: WorkflowState) -> dict:
        messages = list(state.get("messages", []))
        new_events = list(state.get("events", []))

        llm = _get_llm()
        session_id = state.get("session_id", "")
        ctx = await _wf_recent_context(messages, session_id, question)
        ctx.append(HumanMessage(
            f"WORKFLOW STEP ({node_id}): Ask the user: {question}\n"
            "Formulate a clear question based on the conversation context. "
            "If presenting a list, end with [SELECT: option1 | option2 | ...]. "
            "If asking yes/no, end with [CONFIRM: your question]. "
            "Do NOT call any tools."
        ))

        full = await llm.ainvoke(ctx)

        if full is None:
            return {"awaiting_user_input": True, "current_node": node_id, "events": new_events}

        ask_text = _flatten(full.content)
        new_events.append({"type": "ask_user", "node": node_id, "question": question})

        return {
            "messages": [full],
            "buffered_tokens": list(state.get("buffered_tokens", [])) + [ask_text],
            "awaiting_user_input": True,
            "events": new_events,
            "current_node": node_id,
        }

    return wf_ask_user


def _make_wf_respond_node(dag_node: dict):
    """Factory: build a workflow subgraph node for a respond DAG node."""
    message_text = dag_node.get("message", "")
    node_id = dag_node["id"]

    async def wf_respond(state: WorkflowState) -> dict:
        new_events = list(state.get("events", []))
        new_events.append({"type": "respond", "node": node_id, "message": message_text})
        return {
            "buffered_tokens": list(state.get("buffered_tokens", [])) + [message_text],
            "events": new_events,
            "current_node": node_id,
        }

    return wf_respond


def _make_wf_summarise_node(dag_node: dict):
    """Factory: build a workflow subgraph node for an llm_summarise DAG node."""
    purpose = dag_node.get("purpose", "")
    node_id = dag_node["id"]

    async def wf_summarise(state: WorkflowState) -> dict:
        messages = list(state.get("messages", []))
        new_events = list(state.get("events", []))

        llm = _get_llm()
        session_id = state.get("session_id", "")
        ctx = await _wf_recent_context(messages, session_id, purpose)
        ctx.append(HumanMessage(
            f"WORKFLOW STEP ({node_id}): Summarise what was done.\n"
            f"Instructions: {purpose}\n"
            "Review the entire conversation and all tool results above. "
            "Write a clear, complete summary of everything that happened. "
            "Include specific names, quantities, prices, and IDs. "
            "Do NOT call any tools."
        ))

        full = await llm.ainvoke(ctx)

        if full is None:
            return {"current_node": node_id, "events": new_events}

        summary_text = _flatten(full.content)
        new_events.append({"type": "workflow_summary", "node": node_id, "summary": summary_text[:2000]})

        return {
            "messages": [full],
            "last_result": summary_text,
            "buffered_tokens": list(state.get("buffered_tokens", [])) + [summary_text],
            "events": new_events,
            "current_node": node_id,
        }

    return wf_summarise


def _make_wf_end_node():
    """Factory: build a workflow subgraph node for the end DAG node."""

    async def wf_end(state: WorkflowState) -> dict:
        return {"done": True, "current_node": "done"}

    return wf_end


def _make_branch_router(dag_node: dict) -> callable:
    """Build a routing function for a DAG node with dict `next` (branches).

    Returns the **branch key** (e.g. "found", "not_found"), not the target
    node name. LangGraph's conditional_edges target_map handles the mapping.
    """
    branches = dag_node["next"]
    branch_keys = list(branches.keys())

    def route(state: WorkflowState) -> str:
        last = (state.get("last_result") or "").lower()
        messages = state.get("messages", [])
        last_human = ""
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                last_human = (_flatten(msg.content) or "").lower()
                break

        # Category routing: receipt / product_photo / irrelevant
        if set(branch_keys) & {"receipt", "product_photo", "irrelevant"}:
            try:
                parsed = json.loads(state.get("last_result") or "{}")
                cat = parsed.get("category", "")
                if cat in branches:
                    return cat
            except (json.JSONDecodeError, TypeError):
                pass
            for cat in branch_keys:
                if cat in last:
                    return cat
            return "irrelevant" if "irrelevant" in branches else branch_keys[0]

        # found / not_found routing
        if set(branch_keys) == {"found", "not_found"}:
            not_found_signals = ["no close matches", "no matching", "not found", "no results"]
            if any(sig in last for sig in not_found_signals):
                return "not_found"
            return "found"

        # yes / no routing
        if set(branch_keys) == {"yes", "no"}:
            yes_signals = ["yes", "yeah", "yep", "sure", "confirm", "ok", "okay", "go ahead", "do it"]
            no_signals = ["no", "nah", "nope", "cancel", "stop", "don't", "skip"]
            if any(sig in last_human for sig in yes_signals):
                return "yes"
            if any(sig in last_human for sig in no_signals):
                return "no"
            return "yes"

        # check / purchase / restock routing
        if set(branch_keys) & {"check", "purchase", "restock"}:
            if any(w in last_human for w in ["check", "stock", "level"]):
                return "check" if "check" in branches else branch_keys[0]
            if any(w in last_human for w in ["purchase", "buy", "record"]):
                return "purchase" if "purchase" in branches else branch_keys[0]
            if any(w in last_human for w in ["restock", "add", "inventory"]):
                return "restock" if "restock" in branches else branch_keys[0]
            return branch_keys[0]

        return branch_keys[0]

    return route


def _dag_entry_for_category(dag: dict, category: str) -> str | None:
    """Find the entry node ID for a given category from the classify node's next dict."""
    for node in dag.get("nodes", []):
        if node.get("id") == "classify" and isinstance(node.get("next"), dict):
            return node["next"].get(category)
    return None


def build_workflow_graph(
    dag: dict, tools_by_name: dict[str, BaseTool], entry_node_id: str,
) -> StateGraph:
    """Build a LangGraph StateGraph from a washroom API DAG.

    Each DAG node becomes a real graph node. Branch routing is handled
    by conditional edges, not prompt engineering.
    """
    nodes_by_id = {n["id"]: n for n in dag.get("nodes", [])}

    if entry_node_id not in nodes_by_id:
        raise ValueError(f"Entry node '{entry_node_id}' not found in DAG")

    graph = StateGraph(WorkflowState)

    # Collect all reachable nodes from entry
    reachable: set[str] = set()
    queue = [entry_node_id]
    while queue:
        nid = queue.pop(0)
        if nid in reachable or nid not in nodes_by_id:
            continue
        reachable.add(nid)
        node = nodes_by_id[nid]
        nxt = node.get("next")
        if isinstance(nxt, str):
            queue.append(nxt)
        elif isinstance(nxt, dict):
            queue.extend(nxt.values())

    for nid in reachable:
        node = nodes_by_id[nid]
        ntype = node.get("type", "")

        if ntype == "tool_call":
            graph.add_node(nid, _make_wf_tool_node(node, tools_by_name))
        elif ntype == "llm_extract":
            graph.add_node(nid, _make_wf_extract_node(node))
        elif ntype == "ask_user":
            graph.add_node(nid, _make_wf_ask_user_node(node))
        elif ntype == "respond":
            graph.add_node(nid, _make_wf_respond_node(node))
        elif ntype == "llm_summarise":
            graph.add_node(nid, _make_wf_summarise_node(node))
        elif ntype == "end":
            graph.add_node(nid, _make_wf_end_node())
        else:
            log.warning("build_workflow_graph: unknown node type '%s' for '%s'", ntype, nid)
            graph.add_node(nid, _make_wf_end_node())

    for nid in reachable:
        node = nodes_by_id[nid]
        nxt = node.get("next")
        ntype = node.get("type", "")

        if nxt is None or ntype == "end":
            graph.add_edge(nid, END)
        elif isinstance(nxt, str):
            if nxt == "done":
                if "done" in reachable:
                    graph.add_edge(nid, "done")
                else:
                    graph.add_edge(nid, END)
            elif ntype == "ask_user":
                # ask_user nodes pause — route to END so we can resume later
                graph.add_edge(nid, END)
            else:
                graph.add_edge(nid, nxt)
        elif isinstance(nxt, dict):
            if ntype == "ask_user":
                # ask_user with branching — pause and resume with routing later
                graph.add_edge(nid, END)
            else:
                target_map = {}
                for branch_key, target in nxt.items():
                    if target == "done" and "done" not in reachable:
                        target_map[branch_key] = END
                    else:
                        target_map[branch_key] = target
                graph.add_conditional_edges(nid, _make_branch_router(node), target_map)

    graph.set_entry_point(entry_node_id)
    return graph.compile()


# ── Redis context store ────────────────────────────────────────────────────

CONTEXT_STORE_PREFIX = "tool_ctx"
CONTEXT_REF_TOKEN_BUDGET = 1500


def _make_context_ref(
    tool_name: str, call_id: str, result_text: str, query: str = "",
) -> str:
    """Build tool output for the model's context window.

    Small results that fit within the token budget pass through in full.
    Large results are condensed using TDA: lines are embedded, clustered
    via persistent homology (Rips complex), scored against the user query,
    and the most relevant clusters are packed within the budget — keeping
    the header line and noting how many items were omitted.
    """
    from AI.tokenizer import count_tokens
    token_count = count_tokens(result_text)
    if token_count <= CONTEXT_REF_TOKEN_BUDGET:
        return result_text

    if not query:
        return result_text[:CONTEXT_REF_TOKEN_BUDGET * 3] + f"\n… [{len(result_text)} chars total]"

    return _tda_condense_tool_output(result_text, query, CONTEXT_REF_TOKEN_BUDGET)


def _tda_condense_tool_output(text: str, query: str, token_budget: int) -> str:
    """Use TDA clustering to select the most query-relevant lines."""
    try:
        import gudhi
        import numpy as np
        from scipy.spatial.distance import pdist, squareform
        from scipy.sparse.csgraph import connected_components
        from AI.embeddings import embed
        from AI.tokenizer import count_tokens
    except ImportError:
        return text[:token_budget * 3]

    lines = text.split("\n")
    if len(lines) <= 3:
        return text

    header = lines[0] if lines else ""
    body_lines = [l for l in lines[1:] if l.strip()]

    if not body_lines:
        return text

    vecs = embed([l for l in body_lines])
    query_vec = embed([query])[0]

    if len(body_lines) <= 2:
        return text

    rips = gudhi.RipsComplex(points=vecs, max_edge_length=2.0)
    st = rips.create_simplex_tree(max_dimension=1)
    dgm = st.persistence()
    deaths = sorted(d for dim, (b, d) in dgm if dim == 0 and d != float("inf"))

    if deaths:
        best_gap = 0.0
        epsilon = deaths[-1]
        for i in range(len(deaths) - 1):
            gap = deaths[i + 1] - deaths[i]
            if gap > best_gap:
                best_gap = gap
                epsilon = deaths[i] + gap / 2
        if best_gap < 1e-6:
            epsilon = deaths[len(deaths) // 2]
    else:
        epsilon = 1.0

    dist_matrix = squareform(pdist(vecs))
    adjacency = (dist_matrix <= epsilon).astype(int)
    np.fill_diagonal(adjacency, 0)
    n_components, labels = connected_components(adjacency, directed=False)

    clusters: list[list[int]] = [[] for _ in range(n_components)]
    for idx, label in enumerate(labels):
        clusters[label].append(idx)

    query_norm = np.linalg.norm(query_vec) + 1e-9
    scored: list[tuple[float, list[int]]] = []
    for members in clusters:
        centroid = vecs[members].mean(axis=0)
        cos = float(np.dot(centroid, query_vec) / (np.linalg.norm(centroid) * query_norm + 1e-9))
        scored.append((cos, members))
    scored.sort(key=lambda x: x[0], reverse=True)

    selected_indices: set[int] = set()
    tokens_used = count_tokens(header)
    for _score, members in scored:
        cluster_text = "\n".join(body_lines[i] for i in members)
        cost = count_tokens(cluster_text)
        if tokens_used + cost <= token_budget:
            selected_indices.update(members)
            tokens_used += cost
        else:
            for i in sorted(members):
                line_cost = count_tokens(body_lines[i])
                if tokens_used + line_cost <= token_budget:
                    selected_indices.add(i)
                    tokens_used += line_cost
            break

    ordered = sorted(selected_indices)
    result_lines = [header] if header else []
    result_lines.extend(body_lines[i] for i in ordered)

    omitted = len(body_lines) - len(ordered)
    if omitted > 0:
        result_lines.append(f"  … ({omitted} more item(s) — full data in context:{hash(text) & 0xFFFF:04x})")

    return "\n".join(result_lines)


async def _store_tool_result(session_id: str, tool_call_id: str, tool_name: str, result: str) -> None:
    """Write a tool result to Redis instead of keeping it in model context."""
    if redis_store._redis is None:
        log.debug("Redis not connected — tool result not stored")
        return
    await redis_store.store_tool_result(session_id, tool_call_id, tool_name, result)
    log.info("stored tool result in Redis: %s:%s (%d chars)", session_id, tool_call_id, len(result))


async def _load_tool_result(session_id: str, tool_call_id: str) -> str | None:
    """Load a tool result from the Redis context store."""
    if redis_store._redis is None:
        return None
    key = f"{CONTEXT_STORE_PREFIX}:{session_id}:{tool_call_id}"
    return await redis_store._redis.get(key)


# ── Node functions ─────────────────────────────────────────────────────────

def _make_plan_node(llm_forced, llm_auto, tools_by_name: dict):
    """Create the plan node — LLM decides which tool to call (or responds)."""

    # LLM with no tools — forces a text response for the summarise step
    key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY") or "sk-no-key-set"
    llm_no_tools = ChatOpenAI(
        model=MODEL, base_url=BASE_URL, api_key=key,
        temperature=0.2, timeout=120, max_retries=5,
    )

    async def plan(state: AgentState) -> dict:
        round_num = state.get("round_num", 0)
        grounded = state.get("grounded", False)
        summarising = state.get("summarising", False)
        messages = list(state.get("messages", []))

        if round_num >= MAX_TOOL_ROUNDS:
            return {"blocked_reason": "max tool rounds exceeded", "done": True}

        # Phase 0: workflow DAG — run the subgraph
        dag = state.get("workflow_dag")
        current_node = state.get("workflow_current_node")
        if dag and current_node and state.get("workflow_active"):
            try:
                wf_graph = build_workflow_graph(dag, tools_by_name, current_node)
            except (ValueError, KeyError) as e:
                log.warning("plan: failed to build workflow graph: %s — falling back to LLM", e)
                return {"workflow_active": False, "workflow_dag": None}

            sub_state: WorkflowState = {
                "messages": messages,
                "session_id": state.get("session_id", ""),
                "current_node": current_node,
                "last_result": "",
                "events": list(state.get("events", [])),
                "tool_records": list(state.get("tool_records", [])),
                "buffered_tokens": [],
                "awaiting_user_input": False,
                "done": False,
            }
            final = sub_state
            async for update in wf_graph.astream(sub_state, stream_mode="values"):
                final = update

            result: dict = {
                "messages": final["messages"],
                "events": final["events"],
                "tool_records": final.get("tool_records", []),
                "buffered_tokens": final.get("buffered_tokens", []),
                "workflow_current_node": final.get("current_node"),
                "grounded": True,
                "workflow_ran": True,
            }
            if final.get("awaiting_user_input"):
                result["awaiting_user_input"] = True
                # Figure out the next node to resume at
                nodes_by_id = {n["id"]: n for n in dag.get("nodes", [])}
                cur = nodes_by_id.get(final.get("current_node", ""))
                if cur:
                    nxt = cur.get("next")
                    if isinstance(nxt, str):
                        result["workflow_current_node"] = nxt
                    # dict next = branching ask_user; keep current_node so
                    # the router reads the user's response on resume
                result["done"] = True
            if final.get("done"):
                result["done"] = True
                result["workflow_active"] = False
                result["workflow_current_node"] = None
            return result

        # Phase 3: forced summarise — no tools, must produce text
        if summarising:
            messages.append(HumanMessage(
                "Now summarise ALL the tool results above into a helpful "
                "natural-language answer. Use the data the tools returned. "
                "Do NOT call any more tools."
            ))
            full: AIMessageChunk | None = None
            buffered: list[str] = []
            async for chunk in llm_no_tools.astream(messages):
                full = chunk if full is None else full + chunk
                text = _flatten(chunk.content)
                if not text:
                    text = chunk.additional_kwargs.get("reasoning_content", "")
                if text:
                    buffered.append(text)

            if full is None:
                return {"done": True}

            log.info("plan: summarise step produced %d tokens", len(buffered))
            return {
                "messages": [full],
                "buffered_tokens": buffered,
                "tool_calls_pending": [],
            }

        # Phase 2: grounded — model has tool results, can call more or respond
        if grounded:
            last_events = state.get("events", [])
            last_result = ""
            for e in reversed(last_events):
                if e.get("type") == "tool_result":
                    last_result = e.get("result", "")
                    break

            needs_user_input = (
                "no close matches" in last_result.lower()
                or "no matching" in last_result.lower()
                or "active service users:" in last_result.lower()
                or "[ask user]" in last_result.lower()
                or "[select:" in last_result.lower()
                or "[confirm:" in last_result.lower()
            )

            if needs_user_input:
                active_llm = llm_auto
                messages.append(HumanMessage(
                    "STOP. Do NOT call any more tools. The previous tool result "
                    "requires user input before continuing. Respond with text now — "
                    "ask the user the appropriate question. "
                    "If presenting a list, end with [SELECT: option1 | option2 | ...]. "
                    "If asking yes/no, end with [CONFIRM: your question]."
                ))
            else:
                active_llm = llm_auto

            full = None
            buffered = []
            async for chunk in active_llm.astream(messages):
                full = chunk if full is None else full + chunk
                text = _flatten(chunk.content)
                if not text:
                    text = chunk.additional_kwargs.get("reasoning_content", "")
                if text:
                    buffered.append(text)

            if full is None:
                return {"done": True}

            if full.tool_calls:
                pending = [
                    {"name": c["name"], "args": c["args"], "id": c.get("id", uuid.uuid4().hex)}
                    for c in full.tool_calls
                ]
                log.info("plan: grounded model requested %d more tool calls", len(pending))
                return {
                    "messages": [full],
                    "tool_calls_pending": pending,
                    "round_num": round_num + 1,
                }

            log.info("plan: grounded model responded with text (%d tokens)", len(buffered))
            result = {
                "messages": [full],
                "buffered_tokens": buffered,
                "tool_calls_pending": [],
            }

            if needs_user_input:
                result["awaiting_user_input"] = True
            return result

        # Phase 1: not grounded — force a tool call
        full = None
        async for chunk in llm_forced.astream(messages):
            full = chunk if full is None else full + chunk

        if full is None:
            return {"done": True}

        bad_msgs = []
        for c in (full.invalid_tool_calls or []):
            if c.get("id"):
                bad_msgs.append(
                    ToolMessage(f"error: could not parse arguments: {c.get('error')}", tool_call_id=c["id"])
                )

        if not full.tool_calls and not bad_msgs:
            return {
                "messages": [full, HumanMessage(
                    "You MUST use at least one tool before answering. "
                    "Do not answer from your own knowledge — call a tool first."
                )],
                "round_num": round_num + 1,
            }

        pending = [
            {"name": c["name"], "args": c["args"], "id": c.get("id", uuid.uuid4().hex)}
            for c in full.tool_calls
        ]
        return {
            "messages": [full, *bad_msgs],
            "tool_calls_pending": pending,
            "round_num": round_num + 1,
        }

    return plan


def _make_relevance_node(registry, tools_by_name: dict[str, BaseTool] | None = None):
    """Check if the selected tools are relevant before execution."""
    tools_by_name = tools_by_name or {}

    async def check_relevance_node(state: AgentState) -> dict:
        pending = state.get("tool_calls_pending", [])
        if not pending:
            return {}

        tool_names_available = {d.name for d in (registry.all_tools if registry else [])}
        selected = [c["name"] for c in pending]
        existing_events = list(state.get("events", []))
        workflow = state.get("workflow_active", False)

        unknown = [n for n in selected if n not in tool_names_available]
        if unknown:
            log.warning("relevance check: unknown tools %s", unknown)
            existing_events.append({
                "type": "relevance_check",
                "result": "blocked",
                "reason": f"unknown tools: {unknown}",
            })
            return {
                "blocked_reason": f"Unknown tool(s): {', '.join(unknown)}. Please try again.",
                "done": True,
                "events": existing_events + [{"type": "tool_blocked", "reason": f"unknown tools: {unknown}"}],
            }

        if workflow:
            log.info("relevance check: plan-driven tool selection, validating registry only: %s", selected)
            existing_events.append({
                "type": "relevance_check",
                "result": "passed",
                "mode": "plan_validated",
                "tools": selected,
            })
            return {"events": existing_events}

        tool_descs = {d.name: d.description for d in (registry.all_tools if registry else [])}
        user_msg = state.get("user_message", "")
        history = state.get("messages", [])

        # Before the semantic check, probe the first read-only (fetch) tool
        # the LLM selected with the user's query. If the tool returns real
        # data (not an error), the query is data-grounded and relevant
        # regardless of semantic similarity to tool descriptions.
        data_grounded = False
        fetch_tool_names = set()
        if registry:
            fetch_tool_names = {d.name for d in registry.all_tools if d.kind == "fetch"}
        probe_candidates = [c for c in pending if c["name"] in fetch_tool_names]
        if probe_candidates and tools_by_name:
            probe_name = probe_candidates[0]["name"]
            probe_tool = tools_by_name.get(probe_name)
            if probe_tool:
                probe_args = dict(probe_candidates[0].get("args", {}))
                if not probe_args:
                    probe_args = {"query": user_msg}
                try:
                    probe_call = {
                        "name": probe_name,
                        "args": probe_args,
                        "id": "relevance_probe",
                        "type": "tool_call",
                    }
                    probe_result = await probe_tool.ainvoke(probe_call)
                    probe_text = str(probe_result.content) if hasattr(probe_result, "content") else str(probe_result)
                    if not probe_text.lower().startswith("error:") and len(probe_text.strip()) > 10:
                        data_grounded = True
                        log.info("relevance: data-grounded via %s probe", probe_name)
                except Exception as e:
                    log.warning("relevance probe (%s) failed: %s", probe_name, e)

        relevant, mismatches = check_relevance(user_msg, selected, tool_descs, history=history)
        if data_grounded:
            relevant = True
            mismatches = []
        log.info("pre-exec relevance: relevant=%s, data_grounded=%s, mismatches=%s", relevant, data_grounded, mismatches)

        existing_events.append({
            "type": "relevance_check",
            "result": "passed" if relevant else "blocked",
            "tools": selected,
            "data_grounded": data_grounded,
        })

        if not relevant:
            tool_info_list = [f"{d.name}: {d.description}" for d in (registry.all_tools if registry else [])]
            tool_info = "; ".join(tool_info_list) if tool_info_list else "none currently loaded"
            deflection_prompt = [
                SystemMessage(
                    "Generate a brief, polite deflection message. The user asked something "
                    "your tools cannot help with. Mention what tools you DO have and what "
                    "they can do. Be natural and conversational — vary your phrasing. "
                    "Do NOT answer the user's question. Do NOT use your own knowledge. "
                    "Just explain you can't help with that and say what you can help with.\n\n"
                    f"Your available tools: {tool_info}"
                ),
                HumanMessage(user_msg),
            ]
            deflection_response = await _get_llm().ainvoke(deflection_prompt)
            deflection_text = _flatten(deflection_response.content) or "Sorry, that's outside what I can help with."
            return {
                "blocked_reason": deflection_text,
                "done": True,
                "events": existing_events + [{"type": "tool_blocked", "reason": deflection_text}],
            }

        return {"events": existing_events}

    return check_relevance_node


def _make_execute_node(tools_by_name: dict[str, BaseTool], registry):
    """Execute one tool call per invocation, store result in Redis."""

    async def execute(state: AgentState) -> dict:
        pending = state.get("tool_calls_pending", [])
        if not pending:
            return {}

        call = pending[0]
        remaining = pending[1:]
        new_events = list(state.get("events", []))

        # Hard guard: block duplicate tool calls within the same turn.
        # Same tool with different args is allowed (e.g. service_user_lookup
        # called once to list users, then again to look up a specific user).
        call_args_key = json.dumps(call["args"], sort_keys=True)
        already_called = {
            (e["tool"], json.dumps(e.get("args", {}), sort_keys=True))
            for e in new_events
            if e.get("type") == "tool_call" and e.get("tool") == call["name"]
        }
        if (call["name"], call_args_key) in already_called:
            log.warning("execute: blocking duplicate call to '%s'", call["name"])
            msg = ToolMessage(
                content=f"Already called {call['name']} this turn. Use the result you already have and proceed to the next step.",
                tool_call_id=call["id"],
            )
            return {
                "messages": [msg],
                "tool_calls_pending": remaining,
                "events": new_events,
            }

        new_events.append({"type": "tool_call", "tool": call["name"], "args": call["args"]})

        session_id = state.get("session_id", "")
        if session_id:
            await redis_store.log_workflow_step(
                session_id, "agent", call["name"],
                "tool_call", "started", f"args={json.dumps(call['args'])[:200]}",
            )

        t = tools_by_name.get(call["name"])
        if t is None:
            msg = ToolMessage(f"error: unknown tool '{call['name']}'", tool_call_id=call["id"])
            new_events.append({"type": "tool_result", "tool": call["name"], "result": str(msg.content)[:2000]})
            return {
                "messages": [msg],
                "tool_calls_pending": remaining,
                "events": new_events,
            }

        try:
            tool_call = {
                "name": call["name"],
                "args": call["args"],
                "id": call["id"],
                "type": "tool_call",
            }
            result = await t.ainvoke(tool_call)
            record = getattr(result, "artifact", None)
            content_str = str(result.content) if hasattr(result, "content") else str(result)
            if isinstance(record, ToolExecutionRecord):
                verify_tool_execution(record)
        except VerificationError as e:
            content_str = f"error: verification failed: {e}"
            record = None
        except Exception as e:
            content_str = f"error: {e}"
            record = None

        new_records = list(state.get("tool_records", []))
        full_output = ""
        if isinstance(record, ToolExecutionRecord):
            record.tool_call_id = call.get("id")
            new_records.append(record)
            full_output = record.tool_output
        else:
            full_output = content_str

        # Store full result in Redis context store
        if session_id and full_output:
            await _store_tool_result(session_id, call["id"], call["name"], full_output)

        if session_id:
            is_error = content_str.startswith("error:")
            await redis_store.log_workflow_step(
                session_id, "agent", call["name"],
                "tool_call", "error" if is_error else "completed",
                content_str[:200],
            )

        # Detect workflow DAG in image_classify results
        has_dag = False
        parsed_result = None
        try:
            parsed_result = json.loads(content_str)
            if isinstance(parsed_result, dict) and parsed_result.get("dag"):
                has_dag = True
        except (json.JSONDecodeError, TypeError):
            pass

        scrubbed_for_user = scrub_prompt_leak(content_str)
        result_text = scrubbed_for_user[:2000]

        currently_active = state.get("workflow_active", False)
        if has_dag:
            # DAG detected — don't expose raw JSON to user or LLM context.
            # The DAG is stored in state; the LLM just needs the category.
            category = parsed_result.get("category", "unknown")
            confidence = parsed_result.get("confidence", "")
            compact_summary = f"Image classified as '{category}' (confidence: {confidence}). Starting workflow."
            compact_msg = ToolMessage(
                content=compact_summary,
                tool_call_id=call["id"],
            )
            result_text = compact_summary
        elif currently_active:
            compact_msg = ToolMessage(
                content=content_str[:4000],
                tool_call_id=call["id"],
            )
        else:
            user_query = state.get("user_message", "")
            compact_msg = ToolMessage(
                content=_make_context_ref(call["name"], call["id"], result_text, query=user_query),
                tool_call_id=call["id"],
            )

        new_events.append({"type": "tool_result", "tool": call["name"], "result": result_text})

        result_state: dict = {
            "messages": [compact_msg],
            "tool_calls_pending": remaining,
            "tool_records": new_records,
            "grounded": True,
            "workflow_active": has_dag or currently_active,
            "events": new_events,
        }

        if has_dag and parsed_result:
            dag = parsed_result["dag"]
            category = parsed_result.get("category", "")
            entry = _dag_entry_for_category(dag, category)
            if entry:
                result_state["workflow_dag"] = dag
                result_state["workflow_category"] = category
                result_state["workflow_current_node"] = entry
                result_state["workflow_active"] = True
                new_events.append({"type": "workflow_dag_loaded", "category": category, "entry": entry})
                log.info("execute: workflow DAG loaded — category=%s entry=%s", category, entry)
            else:
                log.warning("execute: DAG has no entry for category '%s'", category)

        return result_state

    return execute


def _make_evaluate_node(registry):
    """Evaluate the final response for faithfulness."""

    async def evaluate(state: AgentState) -> dict:
        pending = state.get("tool_calls_pending", [])
        if pending:
            return {}

        grounded = state.get("grounded", False)
        if not grounded:
            return {}

        if state.get("awaiting_user_input", False):
            log.info("evaluate: awaiting user input — skipping faithfulness")
            return {"buffered_tokens": state.get("buffered_tokens", []), "done": True}

        records = state.get("tool_records", [])
        buffered = state.get("buffered_tokens", [])
        if not records:
            log.info("evaluate: no tool records — skipping faithfulness")
            return {"buffered_tokens": buffered, "done": True}

        messages = state.get("messages", [])
        last_msg = messages[-1] if messages else None
        if last_msg is None:
            return {"done": True}

        ai_text = _flatten(last_msg.content)
        if not ai_text:
            return {"done": True}

        # Prompt leak check — runs before faithfulness
        leaks = check_prompt_leak(ai_text)
        if leaks:
            log.warning("evaluate: prompt leak detected in AI response: %s", leaks)
            scrubbed = scrub_prompt_leak(ai_text)
            if scrubbed and scrubbed != ai_text:
                log.info("evaluate: scrubbed leaked content, passing cleaned text")
                return {
                    "buffered_tokens": [scrubbed],
                    "done": True,
                    "events": list(state.get("events", [])) + [
                        {"type": "prompt_leak_blocked", "leaks": leaks},
                    ],
                }
            else:
                existing_events = list(state.get("events", []))
                return {
                    "blocked_reason": "I found some information but couldn't present it clearly. Could you try asking again?",
                    "done": True,
                    "events": existing_events + [
                        {"type": "prompt_leak_blocked", "leaks": leaks},
                        {"type": "tool_blocked", "reason": "prompt leak in response"},
                    ],
                }

        # Build user context from the full conversation so the hallucination
        # checker treats entities from user input, image descriptions, and
        # prior tool results as legitimate (not hallucinated).
        user_context_parts = []
        for msg in messages:
            if msg.type == "human":
                user_context_parts.append(_flatten(msg.content))
            elif msg.type == "ai" and hasattr(msg, "tool_calls"):
                for tc in (msg.tool_calls or []):
                    user_context_parts.append(json.dumps(tc.get("args", {})))
            elif msg.type == "tool":
                user_context_parts.append(_flatten(msg.content))
        user_context = " ".join(user_context_parts)

        log.info("evaluate: checking faithfulness against %d records", len(records))

        faith_by_id = check_faithfulness(ai_text, records, user_context=user_context)

        if faith_by_id:
            unfaithful = any(not r.faithful for r in faith_by_id.values())
            if unfaithful:
                mismatches = [m for r in faith_by_id.values() for m in r.mismatches]
                entity_mismatches = [m for m in mismatches if m.startswith("hallucinated_entity:")]
                non_entity_mismatches = [m for m in mismatches if not m.startswith("hallucinated_entity:")]
                workflow_active = state.get("workflow_active", False)

                existing_events = list(state.get("events", []))

                if entity_mismatches and not workflow_active and not state.get("workflow_ran"):
                    unmatched_items = []
                    for rec in records:
                        out = (rec.tool_output or "")
                        if "No close matches" in out:
                            for msg in messages:
                                if msg.type == "ai" and hasattr(msg, "tool_calls"):
                                    for tc in (msg.tool_calls or []):
                                        if tc.get("id") == rec.tool_call_id:
                                            q = tc.get("args", {}).get("query", "")
                                            if q:
                                                unmatched_items.append(q)
                    if not unmatched_items:
                        unmatched_items = [m.split(":", 1)[1] for m in entity_mismatches] or ["unknown items"]
                    log.info("evaluate: entity gate — unmatched: %s", unmatched_items)
                    item_list = ", ".join(unmatched_items)
                    confirm_text = (
                        f"I couldn't verify these items against the tool data: {item_list}. "
                        f"Would you like me to proceed anyway?"
                    )
                    return {
                        "buffered_tokens": buffered,
                        "done": True,
                        "events": existing_events + [
                            {"type": "faithfulness_entity_gate", "unmatched": unmatched_items},
                            {"type": "confirm_prompt", "question": confirm_text, "options": ["Yes", "No"]},
                        ],
                    }

                if entity_mismatches and (workflow_active or state.get("workflow_ran")):
                    log.info("evaluate: entity mismatches in workflow (plan has its own confirmations), passing through: %s", entity_mismatches)
                    return {"buffered_tokens": buffered, "done": True}

                retries = state.get("faithfulness_retries", 0) + 1
                if retries > MAX_FAITHFULNESS_RETRIES:
                    log.warning("faithfulness retries exhausted — blocking")
                    user_msg = state.get("user_message", "")
                    deflection_prompt = [
                        SystemMessage(
                            "The tool returned results but you failed to summarise them accurately. "
                            "Generate a brief, polite message explaining you got data but couldn't "
                            "summarise it reliably, and suggest the user try rephrasing. "
                            "Be natural and conversational. Do NOT include any tool data."
                        ),
                        HumanMessage(user_msg),
                    ]
                    deflection_response = await _get_llm().ainvoke(deflection_prompt)
                    deflection_text = _flatten(deflection_response.content) or \
                        "I got results but couldn't summarise them accurately. Could you try rephrasing?"
                    return {
                        "blocked_reason": deflection_text,
                        "done": True,
                        "events": existing_events + [{"type": "tool_blocked", "reason": deflection_text}],
                    }

                log.info("faithfulness retry %d/%d: %s", retries, MAX_FAITHFULNESS_RETRIES, non_entity_mismatches)
                list_missing = [m for m in non_entity_mismatches if m.startswith("list_")]
                if list_missing:
                    missing_names = [m.split(":", 1)[1] for m in list_missing]
                    retry_instruction = (
                        "Your response is MISSING items from the tool output. "
                        f"These were in the data but not in your response: {missing_names}. "
                        "You MUST include ALL items from the tool results — do not "
                        "summarise or omit any entries. Rewrite to include every item."
                    )
                else:
                    retry_instruction = (
                        "Your response must be based ONLY on the tool output above. "
                        "Do not add any information from your own knowledge. "
                        f"Mismatches found: {non_entity_mismatches}. Rewrite using only tool data."
                    )
                return {
                    "faithfulness_retries": retries,
                    "summarising": True,
                    "buffered_tokens": [],
                    "messages": [HumanMessage(retry_instruction)],
                }

        return {
            "buffered_tokens": buffered,
            "done": True,
        }

    return evaluate


# ── Graph builder ──────────────────────────────────────────────────────────

def build_graph(tools: list[BaseTool], registry=None):
    """Build the LangGraph agent with plan-and-execute nodes."""
    tools_by_name = {t.name: t for t in tools}
    has_tools = bool(tools)

    llm = _get_llm()
    llm_forced = llm.bind_tools(tools, tool_choice="required") if has_tools else llm.bind_tools(tools)
    llm_auto = llm.bind_tools(tools)

    graph = StateGraph(AgentState)

    graph.add_node("plan", _make_plan_node(llm_forced, llm_auto, tools_by_name))
    graph.add_node("check_relevance", _make_relevance_node(registry, tools_by_name))
    graph.add_node("execute", _make_execute_node(tools_by_name, registry))
    graph.add_node("evaluate", _make_evaluate_node(registry))

    graph.set_entry_point("plan")

    def after_plan(state: AgentState) -> str:
        if state.get("done"):
            return END
        if state.get("tool_calls_pending"):
            return "check_relevance"
        if state.get("grounded"):
            return "evaluate"
        return "plan"

    graph.add_conditional_edges("plan", after_plan)

    def after_relevance(state: AgentState) -> str:
        if state.get("done"):
            return END
        if state.get("tool_calls_pending"):
            return "execute"
        return END

    graph.add_conditional_edges("check_relevance", after_relevance)

    def after_execute(state: AgentState) -> str:
        if state.get("tool_calls_pending"):
            return "execute"
        return "plan"

    graph.add_conditional_edges("execute", after_execute)

    def after_evaluate(state: AgentState) -> str:
        if state.get("done"):
            return END
        return "plan"

    graph.add_conditional_edges("evaluate", after_evaluate)

    return graph.compile()


# ── Public API ─────────────────────────────────────────────────────────────

async def _find_active_workflow(
    session_id: str, history: list[BaseMessage],
) -> tuple[dict | None, str | None, str | None]:
    """Check for an active workflow DAG via persisted cursor.

    Returns (dag, current_node, category) or (None, None, None).
    """
    if session_id:
        cursor = await redis_store.load_workflow_cursor(session_id)
        if cursor:
            return cursor["dag"], cursor["current_node"], cursor["category"]
    return None, None, None


import re

def _strip_plan_leak(tokens: list[str]) -> list[str]:
    """Remove lines that look like leaked internal plan instructions."""
    full_text = "".join(tokens)
    cleaned = scrub_prompt_leak(full_text)
    if cleaned == full_text.strip():
        return tokens
    log.info("plan-leak guard: stripped internal instructions from response")
    return [cleaned] if cleaned else []


_CONFIRM_PATTERN = re.compile(r"\[CONFIRM:\s*(.+?)\]", re.DOTALL)
_SELECT_PATTERN = re.compile(r"\[SELECT:\s*(.+?)\]", re.DOTALL)


def _extract_confirm_prompt(tokens: list[str]) -> tuple[list[str], str | None]:
    """Extract [CONFIRM: question] markers from buffered tokens.

    Returns the cleaned token list and the confirmation question (if any).
    """
    full_text = "".join(tokens)
    match = _CONFIRM_PATTERN.search(full_text)
    if not match:
        return tokens, None
    question = match.group(1).strip()
    cleaned = full_text[:match.start()] + full_text[match.end():]
    cleaned = cleaned.strip()
    log.info("confirm prompt extracted: %s", question[:80])
    return ([cleaned] if cleaned else [], question)


def _extract_select_prompt(tokens: list[str]) -> tuple[list[str], str | None, list[str]]:
    """Extract [SELECT: opt1 | opt2 | ...] markers from buffered tokens.

    Returns the cleaned token list, a question label, and a list of options.
    """
    full_text = "".join(tokens)
    match = _SELECT_PATTERN.search(full_text)
    if not match:
        return tokens, None, []
    raw = match.group(1).strip()
    options = [o.strip() for o in raw.split("|") if o.strip()]
    cleaned = full_text[:match.start()] + full_text[match.end():]
    cleaned = cleaned.strip()
    log.info("select prompt extracted: %d options", len(options))
    return ([cleaned] if cleaned else [], "Select one:", options)


RETRY_REFERENCE = "try again retry redo repeat"
RETRY_THRESHOLD = 0.35
MAX_RETRIES_PER_QUERY = 5


def _resolve_retry(message: str, history: list[BaseMessage]) -> str | None:
    """If the message is a retry/repeat instruction, return the last user query.

    Returns None if the same query has already been retried MAX_RETRIES_PER_QUERY
    times — the caller should block the request.
    """
    from AI.embeddings import semantic_similarity
    score = semantic_similarity(message, RETRY_REFERENCE)
    if score < RETRY_THRESHOLD:
        return message
    resolved = None
    for msg in reversed(history):
        if isinstance(msg, HumanMessage):
            prev = msg.content if isinstance(msg.content, str) else str(msg.content)
            if semantic_similarity(prev, RETRY_REFERENCE) < RETRY_THRESHOLD:
                resolved = prev
                break
    if resolved is None:
        return message

    retry_count = 0
    for msg in reversed(history):
        if isinstance(msg, HumanMessage):
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            is_retry = semantic_similarity(content, RETRY_REFERENCE) >= RETRY_THRESHOLD
            is_same = content.strip().lower() == resolved.strip().lower()
            if is_retry or is_same:
                retry_count += 1
            else:
                break

    if retry_count >= MAX_RETRIES_PER_QUERY:
        log.warning("retry limit reached (%d) for query: '%s'", retry_count, resolved[:60])
        return None

    log.info("retry detected (score=%.3f, attempt %d): resolving '%s' -> '%s'",
             score, retry_count + 1, message, resolved[:60])
    return resolved


def _build_human_message(text: str, image_data_url: str | None = None) -> HumanMessage:
    """Build a HumanMessage with optional image content for the VL model."""
    if not image_data_url:
        return HumanMessage(text)
    content: list[dict] = [{"type": "text", "text": text}]
    if image_data_url.startswith("data:"):
        header, _, b64 = image_data_url.partition(",")
        media_type = header.split(":")[1].split(";")[0] if ":" in header else "image/jpeg"
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{media_type};base64,{b64}"},
        })
    else:
        content.append({
            "type": "image_url",
            "image_url": {"url": image_data_url},
        })
    return HumanMessage(content=content)


async def stream_reply(
    message: str,
    system: str = SYSTEM_PROMPT,
    history: list[BaseMessage] | None = None,
    on_tool=None,
    turn_messages: list[BaseMessage] | None = None,
    session_id: str | None = None,
    registry=None,
    image_data_url: str | None = None,
) -> AsyncIterator[dict]:
    """LangGraph-based stream_reply — drop-in replacement for the loop-based one."""
    managed_history = history or []
    resolved = _resolve_retry(message, managed_history)
    if resolved is None:
        yield {"type": "tool_blocked", "reason": "Retry limit reached — please rephrase your request.", "tool": ""}
        return
    message = resolved
    if session_id and managed_history:
        ctx = ContextManager(session_id)
        managed_history = await ctx.prepare(managed_history, message)

    wf_dag, wf_node, wf_category = await _find_active_workflow(
        session_id or "", managed_history,
    )
    has_active_workflow = wf_dag is not None and wf_node is not None
    if has_active_workflow:
        log.info("active workflow detected — resuming at node '%s'", wf_node)
        if session_id:
            await redis_store.log_workflow_step(
                session_id, "agent", "workflow_continuation",
                "continuation", "active", f"resuming at node {wf_node}",
            )

    human_msg = _build_human_message(message, image_data_url)
    initial_messages = [SystemMessage(system), *managed_history]
    if has_active_workflow:
        initial_messages.append(SystemMessage(
            "You are continuing an active workflow. Do NOT re-classify the image. "
            "Do NOT call image_classify again. The workflow subgraph will handle the next steps."
        ))
    initial_messages.append(human_msg)
    initial_count = len(initial_messages)

    async with AsyncExitStack() as stack:
        sandbox = SandboxSession(
            stack, registry=registry,
            session_id=session_id or "", user_message=message,
        )
        tools = make_tools(sandbox, registry=registry)

        graph = build_graph(tools, registry=registry)

        effective_user_message = message
        if image_data_url:
            effective_user_message = "[User uploaded an image] " + message

        initial_state = {
            "messages": initial_messages,
            "user_message": effective_user_message,
            "session_id": session_id or "",
            "grounded": not bool(tools) or has_active_workflow,
            "workflow_active": has_active_workflow,
            "workflow_ran": False,
            "workflow_dag": wf_dag,
            "workflow_current_node": wf_node,
            "workflow_category": wf_category,
            "summarising": False,
            "awaiting_user_input": False,
            "tool_calls_pending": [],
            "tool_records": [],
            "round_num": 0,
            "faithfulness_retries": 0,
            "blocked_reason": "",
            "buffered_tokens": [],
            "done": False,
            "events": [],
        }

        events_yielded = 0
        accumulated_events: list[dict] = []
        final_buffered: list[str] = []
        final_blocked: str = ""
        accumulated_messages: list = []
        final_workflow_active: bool = has_active_workflow
        final_dag: dict | None = wf_dag
        final_current_node: str | None = wf_node
        final_category: str | None = wf_category

        _CONN_ERRORS = (BrokenPipeError, ConnectionResetError, ConnectionError)
        _graph_attempts = 0
        _graph_max = 2
        while _graph_attempts < _graph_max:
            _graph_attempts += 1
            try:
                async for state_update in graph.astream(
                    initial_state,
                    stream_mode="values",
                ):
                    if not isinstance(state_update, dict):
                        continue

                    all_events = state_update.get("events", [])
                    for evt in all_events[events_yielded:]:
                        accumulated_events.append(evt)
                        yield evt
                        if on_tool and evt.get("type") == "tool_result":
                            on_tool(evt.get("tool", ""), {}, evt.get("result", ""))
                    events_yielded = len(all_events)

                    if "buffered_tokens" in state_update:
                        final_buffered = state_update["buffered_tokens"]
                    if state_update.get("blocked_reason"):
                        final_blocked = state_update["blocked_reason"]
                    if "messages" in state_update:
                        accumulated_messages = state_update["messages"]
                    if "workflow_active" in state_update:
                        final_workflow_active = state_update["workflow_active"]
                    if "workflow_dag" in state_update:
                        final_dag = state_update["workflow_dag"]
                    if "workflow_current_node" in state_update:
                        final_current_node = state_update["workflow_current_node"]
                    if "workflow_category" in state_update:
                        final_category = state_update["workflow_category"]
                break
            except _CONN_ERRORS as exc:
                _reset_llm_on_connection_error()
                if _graph_attempts < _graph_max:
                    log.warning("connection error in graph stream (attempt %d/%d), retrying: %s",
                                _graph_attempts, _graph_max, exc)
                    graph = build_graph(tools, registry=registry)
                    import asyncio
                    await asyncio.sleep(0.5)
                else:
                    raise

        # Guard: strip internal plan instructions that leaked into the response
        final_buffered = _strip_plan_leak(final_buffered)

        # Detect and extract [CONFIRM: ...] markers
        final_buffered, confirm_question = _extract_confirm_prompt(final_buffered)

        # Detect and extract [SELECT: ...] markers
        final_buffered, select_question, select_options = _extract_select_prompt(final_buffered)

        # Emit buffered tokens
        for tok in final_buffered:
            yield {"type": "token", "token": tok}

        # Emit confirm prompt if detected
        if confirm_question:
            yield {"type": "confirm_prompt", "question": confirm_question, "options": ["Yes", "No"]}

        # Emit select prompt if detected
        if select_options:
            yield {"type": "select_prompt", "question": select_question, "options": select_options}

        # Emit blocked reason if not already emitted via events
        if final_blocked and not any(
            e.get("type") == "tool_blocked" for e in accumulated_events
        ):
            yield {"type": "tool_blocked", "reason": final_blocked}

        # Persist workflow cursor for cross-turn continuity
        if session_id and final_dag and final_current_node and final_workflow_active:
            await redis_store.save_workflow_cursor(
                session_id, final_dag, final_current_node, final_category,
            )
            log.info("persisted workflow cursor: node=%s", final_current_node)
        elif session_id and not final_workflow_active:
            await redis_store.clear_workflow_cursor(session_id)

        # Export new messages for session persistence
        if turn_messages is not None and accumulated_messages:
            new_msgs = accumulated_messages[initial_count:]
            turn_messages.extend(new_msgs)
