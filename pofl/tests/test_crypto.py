import pytest

from pofl.crypto import (KeyPair, canonical_json, merkle_proof, merkle_root,
                         verify_merkle_proof, verify_obj_signature,
                         verify_signature, sha256)


@pytest.mark.parametrize("scheme", ["ed25519", "rsa"])
def test_sign_verify_roundtrip(scheme):
    kp = KeyPair(scheme)
    data = b"cross-hospital record hash"
    sig = kp.sign(data)
    assert verify_signature(kp.public_pem, data, sig)
    assert not verify_signature(kp.public_pem, b"tampered", sig)
    other = KeyPair(scheme)
    assert not verify_signature(other.public_pem, data, sig)


def test_obj_signature_canonical():
    kp = KeyPair()
    obj = {"b": 2, "a": 1}
    sig = kp.sign_obj(obj)
    assert verify_obj_signature(kp.public_pem, {"a": 1, "b": 2}, sig)


def test_keypair_persistence():
    kp = KeyPair()
    restored = KeyPair.from_private_pem(kp.private_pem())
    assert restored.address == kp.address
    sig = restored.sign(b"x")
    assert verify_signature(kp.public_pem, b"x", sig)


def test_merkle_root_and_proofs():
    leaves = [sha256(f"leaf{i}".encode()) for i in range(7)]
    root = merkle_root(leaves)
    for i in range(len(leaves)):
        proof = merkle_proof(leaves, i)
        assert verify_merkle_proof(root, proof)
    bad = merkle_proof(leaves, 3)
    bad.leaf = sha256(b"forged")
    assert not verify_merkle_proof(root, bad)


def test_merkle_root_changes_on_any_leaf():
    leaves = [sha256(f"leaf{i}".encode()) for i in range(4)]
    root = merkle_root(leaves)
    leaves[2] = sha256(b"changed")
    assert merkle_root(leaves) != root
