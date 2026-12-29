import argparse
import random
from datetime import datetime, timedelta, timezone

from faker import Faker
from sqlalchemy import delete, func, select

from app.core.db import SessionLocal, init_db
from app.core.models import EntityEdge, Merchant, Transaction, User

fake = Faker()
Faker.seed(42)
random.seed(42)

MCCS = [
    "SaaS & Cloud",
    "Consumer Electronics",
    "Digital Gift Cards",
    "Apparel & Retail",
    "Home Goods",
    "Travel & Ticketing",
    "Health & Wellness",
]


def seed_database(reset: bool = False) -> None:
    init_db()
    db = SessionLocal()
    try:
        existing_users = db.scalar(select(func.count(User.id))) or 0
        if existing_users > 0 and not reset:
            print(
                f"Database already seeded ({existing_users} users). Use --reset to rebuild."
            )
            return

        if reset:
            db.execute(delete(Transaction))
            db.execute(delete(EntityEdge))
            db.execute(delete(Merchant))
            db.execute(delete(User))
            db.commit()
            print("Cleared existing seed data.")

        now = datetime.now(timezone.utc)
        users: list[User] = []
        merchants: list[Merchant] = []
        transactions: list[Transaction] = []
        edges: list[EntityEdge] = []
        seen_edges: set[tuple[str, str, str]] = set()

        def add_edge(
            src: str, src_t: str, tgt: str, tgt_t: str, rel: str, w: float = 1.0
        ) -> None:
            key = (src, tgt, rel)
            if key not in seen_edges:
                seen_edges.add(key)
                edges.append(
                    EntityEdge(
                        source_id=src,
                        source_type=src_t,
                        target_id=tgt,
                        target_type=tgt_t,
                        relation=rel,
                        weight=w,
                    )
                )

        # 1. Merchants (32 clean, 4 chargeback_spike, 4 shell_merchant)
        ring_banks = [f"BNK-RING-{r}" for r in range(1, 4)]

        for i in range(1, 41):
            mid = f"MRC-{i:03d}"
            if i <= 32:
                archetype = "clean"
                age = random.randint(180, 1800)
                gmv = round(random.uniform(15000, 250000), 2)
                cb = round(random.uniform(0.001, 0.007), 4)
                ref = round(random.uniform(0.01, 0.04), 4)
                fulfill = round(random.uniform(1.0, 3.5), 1)
                high_risk = False
                mcc = random.choice(MCCS)
                bank_id = f"BNK-MRC-{i:03d}"
            elif i <= 36:
                archetype = "chargeback_spike"
                age = random.randint(45, 240)
                gmv = round(random.uniform(40000, 180000), 2)
                cb = round(random.uniform(0.025, 0.068), 4)
                ref = round(random.uniform(0.08, 0.19), 4)
                fulfill = round(random.uniform(7.5, 16.0), 1)
                high_risk = True
                mcc = random.choice(["Consumer Electronics", "Travel & Ticketing"])
                bank_id = f"BNK-MRC-{i:03d}"
            else:
                archetype = "shell_merchant"
                age = random.randint(8, 40)
                gmv = round(random.uniform(60000, 160000), 2)
                cb = round(random.uniform(0.018, 0.045), 4)
                ref = round(random.uniform(0.05, 0.14), 4)
                fulfill = round(random.uniform(9.0, 20.0), 1)
                high_risk = True
                mcc = "Digital Gift Cards"
                bank_id = ring_banks[(i - 37) % len(ring_banks)]

            merchants.append(
                Merchant(
                    id=mid,
                    business_name=fake.company(),
                    mcc_category=mcc,
                    account_age_days=age,
                    monthly_gmv=gmv,
                    chargeback_rate=cb,
                    refund_rate=ref,
                    avg_fulfillment_days=fulfill,
                    reserve_pct=0.15 if high_risk else 0.0,
                    is_high_risk=high_risk,
                    risk_archetype=archetype,
                    created_at=now - timedelta(days=age),
                )
            )
            add_edge(mid, "merchant", bank_id, "bank", "LINKED_BANK")

        # 2. Users (180 clean, 15 mule_ring, 15 bust_out)
        user_meta: dict[str, dict[str, str]] = {}

        for i in range(1, 211):
            uid = f"USR-{i:04d}"
            if i <= 180:
                archetype = "clean"
                age = random.randint(90, 1600)
                income = round(random.uniform(45000, 185000), 2)
                limit = round(random.uniform(3000, 25000), 2)
                balance = round(limit * random.uniform(0.05, 0.42), 2)
                late = 0 if random.random() < 0.88 else 1
                confirmed_fraud = False
                kyc = "verified"
                device_id = f"DEV-{i:04d}"
                ip_addr = fake.ipv4_public()
                bank_id = f"BNK-USR-{i:04d}"
            elif i <= 195:
                ring_idx = (i - 181) // 5
                member_idx = (i - 181) % 5
                archetype = "mule_ring"
                age = random.randint(3, 35)
                income = round(random.uniform(28000, 62000), 2)
                limit = round(random.uniform(1500, 5000), 2)
                balance = round(limit * random.uniform(0.60, 0.95), 2)
                late = random.randint(0, 2)
                confirmed_fraud = member_idx < 2
                kyc = "partial" if member_idx >= 3 else "verified"
                device_id = f"DEV-RING-{ring_idx + 1}-{(member_idx % 2) + 1}"
                ip_addr = f"198.51.100.{10 + ring_idx}"
                bank_id = ring_banks[ring_idx]
            else:
                archetype = "bust_out"
                age = random.randint(180, 700)
                income = round(random.uniform(35000, 75000), 2)
                limit = round(random.uniform(8000, 18000), 2)
                balance = round(limit * random.uniform(0.86, 0.99), 2)
                late = random.randint(2, 5)
                confirmed_fraud = False
                kyc = "verified"
                device_id = f"DEV-{i:04d}"
                ip_addr = fake.ipv4_public()
                bank_id = f"BNK-USR-{i:04d}"

            users.append(
                User(
                    id=uid,
                    full_name=fake.name(),
                    email=f"user{i:04d}@{fake.free_email_domain()}",
                    kyc_status=kyc,
                    account_age_days=age,
                    annual_income=income,
                    credit_limit=limit,
                    current_balance=balance,
                    late_payments_12m=late,
                    is_confirmed_fraud=confirmed_fraud,
                    risk_archetype=archetype,
                    created_at=now - timedelta(days=age),
                )
            )
            user_meta[uid] = {
                "device_id": device_id,
                "ip": ip_addr,
                "archetype": archetype,
            }
            add_edge(uid, "user", device_id, "device", "USES_DEVICE")
            add_edge(uid, "user", ip_addr, "ip", "USES_IP")
            add_edge(uid, "user", bank_id, "bank", "LINKED_BANK")

        db.add_all(merchants)
        db.add_all(users)
        db.flush()

        # 3. Transactions (~2,200 total)
        txn_counter = 1
        clean_merchant_ids = [m.id for m in merchants if m.risk_archetype == "clean"]
        risky_merchant_ids = [m.id for m in merchants if m.is_high_risk]

        for u in users:
            meta = user_meta[u.id]
            arch = meta["archetype"]
            n_txns = (
                random.randint(7, 13) if arch == "clean" else random.randint(10, 16)
            )

            for t in range(n_txns):
                tid = f"TXN-{txn_counter:06d}"
                txn_counter += 1

                if arch == "clean":
                    mid = random.choice(clean_merchant_ids)
                    amt = round(random.uniform(12.0, 380.0), 2)
                    days_ago = random.uniform(0.2, 85.0)
                    channel = random.choice(["card", "wallet", "ach"])
                    is_fraud = False
                    status = "completed" if random.random() < 0.97 else "declined"
                elif arch == "mule_ring":
                    mid = random.choice(
                        risky_merchant_ids
                        if random.random() < 0.7
                        else clean_merchant_ids
                    )
                    amt = round(random.uniform(450.0, 2900.0), 2)
                    days_ago = random.uniform(0.02, 3.0)
                    channel = random.choice(["instant_transfer", "card"])
                    is_fraud = random.random() < 0.85
                    status = "chargeback" if random.random() < 0.35 else "completed"
                else:  # bust_out
                    mid = random.choice(
                        risky_merchant_ids if t >= n_txns - 4 else clean_merchant_ids
                    )
                    if t >= n_txns - 4:
                        amt = round(random.uniform(950.0, 3800.0), 2)
                        days_ago = random.uniform(0.05, 2.0)
                        is_fraud = True
                        status = "chargeback" if random.random() < 0.4 else "completed"
                    else:
                        amt = round(random.uniform(25.0, 220.0), 2)
                        days_ago = random.uniform(15.0, 80.0)
                        is_fraud = False
                        status = "completed"
                    channel = "card"

                transactions.append(
                    Transaction(
                        id=tid,
                        user_id=u.id,
                        merchant_id=mid,
                        amount=amt,
                        currency="USD",
                        channel=channel,
                        device_id=meta["device_id"],
                        ip_address=meta["ip"],
                        country="US",
                        status=status,
                        is_fraud=is_fraud,
                        created_at=now - timedelta(days=days_ago),
                    )
                )
                add_edge(u.id, "user", mid, "merchant", "TRANSACTED_WITH")

        db.add_all(transactions)
        db.add_all(edges)
        db.commit()

        print(
            f"Seed complete: {len(users)} users, {len(merchants)} merchants, "
            f"{len(transactions)} transactions, {len(edges)} graph edges."
        )
    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed AegisLedger fintech database.")
    parser.add_argument(
        "--reset", action="store_true", help="Drop existing rows and re-seed."
    )
    args = parser.parse_args()
    seed_database(reset=args.reset)
