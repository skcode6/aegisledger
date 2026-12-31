import time
from typing import Any

from sqlalchemy.orm import Session

from app.graph.engine import analyze_entity_graph
from app.ml.scorer import score_merchant, score_user
from app.rag.retriever import search_policies

# Model Context Protocol (MCP)-compatible tool definitions
MCP_TOOL_MANIFEST: list[dict[str, Any]] = [
    {
        "name": "score_entity_risk",
        "description": (
            "Compute SQL transaction velocity, PyTorch MLP fraud probability, credit tier "
            "(A-E), or merchant underwriting risk score for a user or merchant."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "entity_type": {"type": "string", "enum": ["user", "merchant"]},
                "entity_id": {"type": "string"},
            },
            "required": ["entity_type", "entity_id"],
        },
    },
    {
        "name": "inspect_identity_graph",
        "description": (
            "Traverse 2-hop shared identity links (device, IP, linked bank) in NetworkX to "
            "detect mule rings and collusive shell merchants."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "entity_id": {"type": "string"},
                "max_hops": {"type": "integer", "default": 2},
            },
            "required": ["entity_id"],
        },
    },
    {
        "name": "retrieve_fintech_policies",
        "description": (
            "Run Hybrid RAG (Neon pgvector cosine similarity + lexical overlap) over "
            "AegisLedger fraud, credit, merchant, and compliance policies."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 4},
                "domain": {"type": "string"},
            },
            "required": ["query"],
        },
    },
]


def execute_mcp_tool(
    db: Session,
    tool_name: str,
    arguments: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    """Execute a registered MCP risk tool and return (output, audit_trace_entry)."""
    started = time.perf_counter()

    if tool_name == "score_entity_risk":
        et = str(arguments["entity_type"]).lower().strip()
        eid = str(arguments["entity_id"]).strip()
        result = score_user(db, eid) if et == "user" else score_merchant(db, eid)
        summary = (
            f"action={result['recommended_action']}, "
            f"prob={result.get('fraud_prob', result.get('seller_risk_prob'))}"
        )
    elif tool_name == "inspect_identity_graph":
        eid = str(arguments["entity_id"]).strip()
        max_hops = int(arguments.get("max_hops", 2))
        result = analyze_entity_graph(db, eid, max_hops=max_hops)
        summary = (
            f"ring_flag={result['fraud_ring_flag']}, "
            f"confirmed_fraud_2hop={result['linked_confirmed_fraud_2hop']}, "
            f"nodes={len(result['subgraph']['nodes'])}"
        )
    elif tool_name == "retrieve_fintech_policies":
        query = str(arguments["query"])
        top_k = int(arguments.get("top_k", 4))
        domain = arguments.get("domain")
        result = search_policies(db, query=query, top_k=top_k, domain=domain)
        summary = f"retrieved={[p['policy_id'] for p in result]}"
    else:
        raise ValueError(f"Unknown MCP tool: {tool_name}")

    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
    trace_entry = {
        "tool": tool_name,
        "arguments": arguments,
        "summary": summary,
        "latency_ms": latency_ms,
    }
    return result, trace_entry
