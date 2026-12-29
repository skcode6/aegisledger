from app.core.db import SessionLocal
from app.graph.engine import build_identity_graph
from app.ml.features import extract_merchant_features, extract_user_features


def test_graph_catches_unflagged_mule_ring_member() -> None:
    """USR-0183 is NOT flagged as confirmed fraud, yet 2-hop identity traversal catches its ring."""
    db = SessionLocal()
    try:
        g = build_identity_graph(db)
        clean = extract_user_features(db, "USR-0001", graph=g)
        mule = extract_user_features(db, "USR-0183", graph=g)

        assert clean["graph"]["fraud_ring_flag"] is False
        assert clean["features"]["linked_confirmed_fraud_2hop"] == 0

        assert mule["graph"]["fraud_ring_flag"] is True
        assert mule["features"]["linked_confirmed_fraud_2hop"] >= 2
        assert mule["features"]["velocity_spike_ratio"] > 0.7
    finally:
        db.close()


def test_sql_catches_credit_bust_out_and_shell_merchant() -> None:
    db = SessionLocal()
    try:
        g = build_identity_graph(db)
        bust_out = extract_user_features(db, "USR-0197", graph=g)
        shell_mrc = extract_merchant_features(db, "MRC-037", graph=g)
        clean_mrc = extract_merchant_features(db, "MRC-001", graph=g)

        assert bust_out["features"]["credit_utilization"] >= 0.85
        assert bust_out["features"]["txn_volume_72h"] > 2000.0

        assert clean_mrc["graph"]["fraud_ring_flag"] is False
        assert shell_mrc["graph"]["fraud_ring_flag"] is True
        assert shell_mrc["features"]["linked_confirmed_fraud_2hop"] >= 2
    finally:
        db.close()
