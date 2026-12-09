"""Tests for dynamic workflow DAG → LangGraph subgraph construction and routing."""

import json
import pytest

from AI.graph import (
    WorkflowState,
    build_workflow_graph,
    _dag_entry_for_category,
    _make_branch_router,
)


# ── Sample DAG (matches washroom API format) ────────────────────────────

RECEIPT_DAG = {
    "id": "receipt_ingestion",
    "description": "Process a receipt image into inventory records",
    "nodes": [
        {
            "id": "classify",
            "type": "tool_call",
            "tool": "image_classify",
            "purpose": "Determine image type",
            "next": {"receipt": "extract_items", "product_photo": "extract_products", "irrelevant": "abort"},
        },
        {
            "id": "extract_items",
            "type": "llm_extract",
            "purpose": "Read all line items from the receipt.",
            "next": "match_products",
        },
        {
            "id": "match_products",
            "type": "tool_call",
            "tool": "product_lookup",
            "purpose": "Match each extracted item against the product catalog.",
            "next": {"found": "ask_service_user", "not_found": "ask_create_product"},
        },
        {
            "id": "ask_create_product",
            "type": "ask_user",
            "question": "This product wasn't found. Would you like to add it?",
            "next": {"yes": "create_product", "no": "ask_service_user"},
        },
        {
            "id": "create_product",
            "type": "tool_call",
            "tool": "product_create",
            "purpose": "Add the product to the catalog.",
            "next": "ask_service_user",
        },
        {
            "id": "ask_service_user",
            "type": "tool_call",
            "tool": "service_user_lookup",
            "purpose": "Fetch the full list of service users.",
            "next": "pick_service_user",
        },
        {
            "id": "pick_service_user",
            "type": "ask_user",
            "question": "Which service user is this purchase for?",
            "next": "resolve_service_user",
        },
        {
            "id": "resolve_service_user",
            "type": "tool_call",
            "tool": "service_user_lookup",
            "purpose": "Look up the selected service user by name.",
            "next": "confirm_purchase",
        },
        {
            "id": "confirm_purchase",
            "type": "ask_user",
            "question": "Confirm the purchase summary before recording.",
            "next": "record_purchase",
        },
        {
            "id": "record_purchase",
            "type": "tool_call",
            "tool": "purchase_record",
            "purpose": "Record the purchase.",
            "next": "update_inventory",
        },
        {
            "id": "update_inventory",
            "type": "tool_call",
            "tool": "inventory_restock",
            "purpose": "Add items to inventory.",
            "next": "done",
        },
        {
            "id": "extract_products",
            "type": "llm_extract",
            "purpose": "List every distinct product visible in the photo.",
            "next": "identify_products",
        },
        {
            "id": "identify_products",
            "type": "tool_call",
            "tool": "product_lookup",
            "purpose": "Match the extracted products against the catalog.",
            "next": "ask_product_action",
        },
        {
            "id": "ask_product_action",
            "type": "ask_user",
            "question": "What would you like to do?",
            "next": {"check": "check_inventory", "purchase": "ask_service_user", "restock": "ask_service_user"},
        },
        {
            "id": "check_inventory",
            "type": "tool_call",
            "tool": "inventory_check",
            "purpose": "Check stock levels.",
            "next": "done",
        },
        {
            "id": "abort",
            "type": "respond",
            "message": "This image doesn't appear to be a receipt or product photo.",
            "next": "done",
        },
        {
            "id": "done",
            "type": "end",
        },
    ],
}


# ── _dag_entry_for_category ──────────────────────────────────────────────

class TestDagEntryForCategory:
    def test_receipt(self):
        assert _dag_entry_for_category(RECEIPT_DAG, "receipt") == "extract_items"

    def test_product_photo(self):
        assert _dag_entry_for_category(RECEIPT_DAG, "product_photo") == "extract_products"

    def test_irrelevant(self):
        assert _dag_entry_for_category(RECEIPT_DAG, "irrelevant") == "abort"

    def test_unknown_category(self):
        assert _dag_entry_for_category(RECEIPT_DAG, "unknown") is None

    def test_no_classify_node(self):
        dag = {"nodes": [{"id": "foo", "type": "end"}]}
        assert _dag_entry_for_category(dag, "receipt") is None


# ── build_workflow_graph ─────────────────────────────────────────────────

class TestBuildWorkflowGraph:
    def test_builds_from_receipt_entry(self):
        from unittest.mock import MagicMock
        tools = {"product_lookup": MagicMock(), "service_user_lookup": MagicMock(),
                 "purchase_record": MagicMock(), "inventory_restock": MagicMock(),
                 "product_create": MagicMock()}
        graph = build_workflow_graph(RECEIPT_DAG, tools, "extract_items")
        assert graph is not None

    def test_builds_from_product_entry(self):
        from unittest.mock import MagicMock
        tools = {"product_lookup": MagicMock(), "service_user_lookup": MagicMock(),
                 "inventory_check": MagicMock(), "purchase_record": MagicMock(),
                 "inventory_restock": MagicMock(), "product_create": MagicMock()}
        graph = build_workflow_graph(RECEIPT_DAG, tools, "extract_products")
        assert graph is not None

    def test_builds_abort_path(self):
        from unittest.mock import MagicMock
        graph = build_workflow_graph(RECEIPT_DAG, {}, "abort")
        assert graph is not None

    def test_invalid_entry_raises(self):
        with pytest.raises(ValueError, match="not found"):
            build_workflow_graph(RECEIPT_DAG, {}, "nonexistent_node")


# ── _make_branch_router ──────────────────────────────────────────────────

class TestBranchRouter:
    def test_found_not_found_found_path(self):
        node = {"id": "match", "type": "tool_call", "next": {"found": "ask_service_user", "not_found": "ask_create"}}
        router = _make_branch_router(node)
        state: WorkflowState = {
            "last_result": '{"products": [{"name": "Dove Shampoo"}]}',
            "messages": [],
        }
        assert router(state) == "found"

    def test_found_not_found_not_found_path(self):
        node = {"id": "match", "type": "tool_call", "next": {"found": "ask_service_user", "not_found": "ask_create"}}
        router = _make_branch_router(node)
        state: WorkflowState = {
            "last_result": "No close matches for 'shampoo'",
            "messages": [],
        }
        assert router(state) == "not_found"

    def test_category_routing_receipt(self):
        node = {"id": "classify", "type": "tool_call",
                "next": {"receipt": "extract_items", "product_photo": "extract_products", "irrelevant": "abort"}}
        router = _make_branch_router(node)
        state: WorkflowState = {
            "last_result": json.dumps({"category": "receipt"}),
            "messages": [],
        }
        assert router(state) == "receipt"

    def test_category_routing_product(self):
        node = {"id": "classify", "type": "tool_call",
                "next": {"receipt": "extract_items", "product_photo": "extract_products", "irrelevant": "abort"}}
        router = _make_branch_router(node)
        state: WorkflowState = {
            "last_result": json.dumps({"category": "product_photo"}),
            "messages": [],
        }
        assert router(state) == "product_photo"

    def test_yes_no_routing_yes(self):
        from langchain_core.messages import HumanMessage
        node = {"id": "ask", "type": "ask_user", "next": {"yes": "create", "no": "skip"}}
        router = _make_branch_router(node)
        state: WorkflowState = {
            "last_result": "",
            "messages": [HumanMessage("yes please")],
        }
        assert router(state) == "yes"

    def test_yes_no_routing_no(self):
        from langchain_core.messages import HumanMessage
        node = {"id": "ask", "type": "ask_user", "next": {"yes": "create", "no": "skip"}}
        router = _make_branch_router(node)
        state: WorkflowState = {
            "last_result": "",
            "messages": [HumanMessage("no thanks")],
        }
        assert router(state) == "no"

    def test_action_routing_check(self):
        from langchain_core.messages import HumanMessage
        node = {"id": "action", "type": "ask_user",
                "next": {"check": "inv_check", "purchase": "buy", "restock": "restock_node"}}
        router = _make_branch_router(node)
        state: WorkflowState = {
            "last_result": "",
            "messages": [HumanMessage("I want to check stock levels")],
        }
        assert router(state) == "check"

    def test_action_routing_purchase(self):
        from langchain_core.messages import HumanMessage
        node = {"id": "action", "type": "ask_user",
                "next": {"check": "inv_check", "purchase": "buy", "restock": "restock_node"}}
        router = _make_branch_router(node)
        state: WorkflowState = {
            "last_result": "",
            "messages": [HumanMessage("I'd like to record a purchase")],
        }
        assert router(state) == "purchase"

    def test_not_found_no_results(self):
        node = {"id": "match", "type": "tool_call", "next": {"found": "next", "not_found": "create"}}
        router = _make_branch_router(node)
        state: WorkflowState = {
            "last_result": "No results found in the catalog",
            "messages": [],
        }
        assert router(state) == "not_found"

    def test_not_found_no_matching(self):
        node = {"id": "match", "type": "tool_call", "next": {"found": "next", "not_found": "create"}}
        router = _make_branch_router(node)
        state: WorkflowState = {
            "last_result": "No matching products were found",
            "messages": [],
        }
        assert router(state) == "not_found"


# ── Redis cursor persistence (new format) ────────────────────────────────

class TestWorkflowCursor:
    @pytest.fixture(autouse=True)
    def _clear_memory(self):
        from AI import redis_store
        redis_store._memory.clear()
        yield
        redis_store._memory.clear()

    @pytest.mark.asyncio
    async def test_save_and_load(self):
        from AI import redis_store
        await redis_store.save_workflow_cursor("sess-1", RECEIPT_DAG, "pick_service_user", "receipt")
        result = await redis_store.load_workflow_cursor("sess-1")
        assert result is not None
        assert result["dag"] == RECEIPT_DAG
        assert result["current_node"] == "pick_service_user"
        assert result["category"] == "receipt"

    @pytest.mark.asyncio
    async def test_load_nonexistent(self):
        from AI import redis_store
        result = await redis_store.load_workflow_cursor("nonexistent")
        assert result is None

    @pytest.mark.asyncio
    async def test_clear(self):
        from AI import redis_store
        await redis_store.save_workflow_cursor("sess-2", RECEIPT_DAG, "extract_items", "receipt")
        await redis_store.clear_workflow_cursor("sess-2")
        result = await redis_store.load_workflow_cursor("sess-2")
        assert result is None

    @pytest.mark.asyncio
    async def test_overwrite(self):
        from AI import redis_store
        await redis_store.save_workflow_cursor("sess-3", RECEIPT_DAG, "extract_items", "receipt")
        await redis_store.save_workflow_cursor("sess-3", RECEIPT_DAG, "confirm_purchase", "receipt")
        result = await redis_store.load_workflow_cursor("sess-3")
        assert result["current_node"] == "confirm_purchase"
