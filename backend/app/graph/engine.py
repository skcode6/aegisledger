from typing import Any

import networkx as nx
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.models import EntityEdge, Merchant, User

# Only traverse shared-identity links so innocent shoppers aren't linked via shared merchants
IDENTITY_RELATIONS = ("USES_DEVICE", "USES_IP", "LINKED_BANK")


def build_identity_graph(db: Session) -> nx.Graph:
    """Load identity edges from Neon Postgres into an in-memory NetworkX graph."""
    graph = nx.Graph()

    confirmed_fraud_users = set(
        db.scalars(select(User.id).where(User.is_confirmed_fraud.is_(True))).all()
    )
    high_risk_merchants = set(
        db.scalars(select(Merchant.id).where(Merchant.is_high_risk.is_(True))).all()
    )

    edges = db.scalars(
        select(EntityEdge).where(EntityEdge.relation.in_(IDENTITY_RELATIONS))
    ).all()

    for edge in edges:
        graph.add_node(
            edge.source_id,
            node_type=edge.source_type,
            is_confirmed_fraud=edge.source_id in confirmed_fraud_users,
            is_high_risk_merchant=edge.source_id in high_risk_merchants,
        )
        graph.add_node(
            edge.target_id,
            node_type=edge.target_type,
            is_confirmed_fraud=edge.target_id in confirmed_fraud_users,
            is_high_risk_merchant=edge.target_id in high_risk_merchants,
        )
        graph.add_edge(edge.source_id, edge.target_id, relation=edge.relation)

    return graph


def analyze_entity_graph(
    db: Session,
    entity_id: str,
    max_hops: int = 2,
    graph: nx.Graph | None = None,
) -> dict[str, Any]:
    """Compute 2-hop fraud-ring signals and return a UI-ready subgraph for an entity."""
    g = graph if graph is not None else build_identity_graph(db)

    if entity_id not in g:
        return {
            "entity_id": entity_id,
            "identity_component_size": 1,
            "linked_confirmed_fraud_2hop": 0,
            "shared_device_accounts": 0,
            "shared_ip_accounts": 0,
            "shared_bank_accounts": 0,
            "min_hops_to_fraud": None,
            "fraud_ring_flag": False,
            "subgraph": {"nodes": [], "edges": []},
        }

    hop_distances = nx.single_source_shortest_path_length(g, entity_id, cutoff=max_hops)
    component_size = len(nx.node_connected_component(g, entity_id))

    linked_fraud_nodes: list[tuple[str, int]] = []
    for node_id, dist in hop_distances.items():
        if node_id == entity_id:
            continue
        if g.nodes[node_id].get("is_confirmed_fraud"):
            linked_fraud_nodes.append((node_id, dist))

    # Count distinct other accounts (users/merchants) sharing each infrastructure type
    shared_by_type: dict[str, set[str]] = {"device": set(), "ip": set(), "bank": set()}
    for infra_node in g.neighbors(entity_id):
        infra_type = g.nodes[infra_node].get("node_type")
        if infra_type in shared_by_type:
            for peer in g.neighbors(infra_node):
                if peer != entity_id and g.nodes[peer].get("node_type") in (
                    "user",
                    "merchant",
                ):
                    shared_by_type[infra_type].add(peer)

    min_hops = min((d for _, d in linked_fraud_nodes), default=None)
    fraud_ring_flag = len(linked_fraud_nodes) > 0 or (
        len(shared_by_type["device"]) >= 2 and len(shared_by_type["bank"]) >= 2
    )

    sub = g.subgraph(hop_distances.keys())
    nodes = [
        {
            "id": node_id,
            "type": sub.nodes[node_id].get("node_type", "unknown"),
            "hop": hop_distances[node_id],
            "is_target": node_id == entity_id,
            "is_confirmed_fraud": bool(
                sub.nodes[node_id].get("is_confirmed_fraud", False)
            ),
            "is_high_risk_merchant": bool(
                sub.nodes[node_id].get("is_high_risk_merchant", False)
            ),
        }
        for node_id in sorted(sub.nodes(), key=lambda n: (hop_distances[n], n))
    ]
    edges = [
        {
            "source": u,
            "target": v,
            "relation": data.get("relation", "LINKED"),
        }
        for u, v, data in sub.edges(data=True)
    ]

    return {
        "entity_id": entity_id,
        "identity_component_size": component_size,
        "linked_confirmed_fraud_2hop": len(linked_fraud_nodes),
        "shared_device_accounts": len(shared_by_type["device"]),
        "shared_ip_accounts": len(shared_by_type["ip"]),
        "shared_bank_accounts": len(shared_by_type["bank"]),
        "min_hops_to_fraud": min_hops,
        "fraud_ring_flag": fraud_ring_flag,
        "subgraph": {"nodes": nodes, "edges": edges},
    }
