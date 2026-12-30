import time

from pofl.chain import Block, Blockchain
from pofl.chain.transactions import (Transaction, make_data, make_grant,
                                     make_revoke, TX_CREDIT, TX_CREDIT_SPEND)
from pofl.crypto import KeyPair


def make_block(chain, keypair, txs):
    return Block(index=chain.height + 1, prev_hash=chain.head.block_hash,
                 proposer=keypair.address, transactions=txs,
                 consensus={"type": "test"}).sign(keypair)


def test_add_valid_block():
    kp = KeyPair()
    chain = Blockchain()
    tx = make_data(kp, "abc", 100)
    ok, reason = chain.add_block(make_block(chain, kp, [tx]))
    assert ok, reason
    assert chain.height == 1


def test_reject_bad_linkage_and_tamper():
    kp = KeyPair()
    chain = Blockchain()
    block = make_block(chain, kp, [])
    block.prev_hash = "f" * 64
    ok, _ = chain.add_block(block)
    assert not ok
    # tampering a tx after signing must invalidate
    tx = make_data(kp, "abc", 100)
    block2 = make_block(chain, kp, [tx])
    block2.transactions[0].payload["size_bytes"] = 999999
    ok, _ = chain.add_block(block2)
    assert not ok


def test_unsigned_tx_rejected():
    kp = KeyPair()
    chain = Blockchain()
    tx = Transaction("DATA", kp.address, {"record_hash": "x", "size_bytes": 1})
    ok, _ = chain.add_block(make_block(chain, kp, [tx]))
    assert not ok


def test_grant_revoke_access_control():
    patient, hospital_a = KeyPair(), "hospital-a"
    chain = Blockchain()
    grant = make_grant(patient, "patient-1", hospital_a, ttl_seconds=3600)
    ok, _ = chain.add_block(make_block(chain, patient, [grant]))
    assert ok
    assert chain.has_access("patient-1", hospital_a)
    assert not chain.has_access("patient-1", "hospital-b")
    # unauthorized party cannot revoke patient's grant
    attacker = KeyPair()
    bad_revoke = make_revoke(attacker, "patient-1", hospital_a, grant.tx_id)
    ok, reason = chain.add_block(make_block(chain, attacker, [bad_revoke]))
    assert not ok and "unauthorized revoke" in reason
    assert chain.has_access("patient-1", hospital_a)
    # unknown grant cannot be revoked
    ghost_revoke = make_revoke(patient, "patient-1", hospital_a, "0" * 64)
    ok, _ = chain.add_block(make_block(chain, patient, [ghost_revoke]))
    assert not ok
    # real patient revoke kills access
    revoke = make_revoke(patient, "patient-1", hospital_a, grant.tx_id)
    ok, _ = chain.add_block(make_block(chain, patient, [revoke]))
    assert ok
    assert not chain.has_access("patient-1", hospital_a)


def test_grant_scope_and_duplicate_tx_rejected():
    patient = KeyPair()
    chain = Blockchain()
    g_rad = make_grant(patient, "p1", "h1", scope="radiology", ttl_seconds=60)
    ok, reason = chain.add_block(make_block(chain, patient, [g_rad]))
    assert ok, reason
    assert chain.has_access("p1", "h1")
    assert chain.has_access("p1", "h1", scope="radiology")
    assert not chain.has_access("p1", "h1", scope="pathology")
    g_all = make_grant(patient, "p1", "h2", scope="*", ttl_seconds=60)
    ok, _ = chain.add_block(make_block(chain, patient, [g_all]))
    assert ok
    assert chain.has_access("p1", "h2", scope="pathology")
    # duplicate tx across blocks and within a single block must be rejected
    tx = make_data(patient, "dup-hash", 12)
    ok, _ = chain.add_block(make_block(chain, patient, [tx]))
    assert ok
    ok, reason = chain.add_block(make_block(chain, patient, [tx]))
    assert not ok and "duplicate" in reason
    tx2 = make_data(patient, "dup-in-block", 12)
    ok, reason = chain.add_block(make_block(chain, patient, [tx2, tx2]))
    assert not ok and "duplicate" in reason


def test_grant_ttl_expiry():
    patient = KeyPair()
    chain = Blockchain()
    grant = make_grant(patient, "p1", "h1", ttl_seconds=1)
    chain.add_block(make_block(chain, patient, [grant]))
    assert chain.has_access("p1", "h1")
    assert not chain.has_access("p1", "h1", now=time.time() + 10)


def test_credit_double_spend_rejected():
    kp = KeyPair()
    chain = Blockchain()
    credit = Transaction(TX_CREDIT, kp.address,
                         {"credit_id": "c1", "proof_root": "r",
                          "workload": {"score": 1.0}}).sign(kp)
    spend = Transaction(TX_CREDIT_SPEND, kp.address,
                        {"credit_id": "c1"}).sign(kp)
    ok, _ = chain.add_block(make_block(chain, kp, [credit, spend]))
    assert ok
    spend2 = Transaction(TX_CREDIT_SPEND, kp.address,
                         {"credit_id": "c1"}).sign(kp)
    ok, reason = chain.add_block(make_block(chain, kp, [spend2]))
    assert not ok and "spent" in reason


def test_persistence_roundtrip(tmp_path):
    kp = KeyPair()
    path = str(tmp_path / "chain.jsonl")
    chain = Blockchain(storage_path=path)
    for i in range(3):
        ok, _ = chain.add_block(make_block(chain, kp,
                                           [make_data(kp, f"h{i}", i)]))
        assert ok
    loaded = Blockchain.load(path)
    assert loaded.height == 3
    assert loaded.head.block_hash == chain.head.block_hash


def test_model_update_records_credit_and_proof_root():
    from pofl.chain.transactions import make_model_update
    from pofl.crypto import sha256

    kp = KeyPair()
    chain = Blockchain()
    up = make_model_update(
        kp, 3, sha256(b"w"), {"steps": 32},
        credit_id="cid-123", proof_root=sha256(b"root-123"))
    ok, reason = chain.add_block(make_block(chain, kp, [up]))
    assert ok, reason
    assert len(chain.model_updates) == 1
    assert chain.model_updates[0]["credit_id"] == "cid-123"
    assert chain.model_updates[0]["proof_root"] == sha256(b"root-123")
