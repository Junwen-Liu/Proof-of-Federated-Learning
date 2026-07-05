"""Cryptographic primitives: node identities, signatures, hashing, Merkle trees.

Default signature scheme is Ed25519 (fast, 64-byte signatures). RSA-2048 is
kept as an alternative arm so experiments can quantify the difference
(the original proposal specified RSA).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Sequence

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, padding, rsa


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(obj: Any) -> bytes:
    """Deterministic serialization used for all hashing and signing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def hash_obj(obj: Any) -> str:
    return sha256(canonical_json(obj))


class KeyPair:
    """A node identity supporting 'ed25519' (default) or 'rsa' schemes."""

    def __init__(self, scheme: str = "ed25519", _priv=None):
        self.scheme = scheme
        if _priv is not None:
            self._priv = _priv
        elif scheme == "ed25519":
            self._priv = ed25519.Ed25519PrivateKey.generate()
        elif scheme == "rsa":
            self._priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        else:
            raise ValueError(f"unknown scheme {scheme}")

    @property
    def public_pem(self) -> str:
        return self._priv.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        ).decode()

    @property
    def address(self) -> str:
        """Short node identifier derived from the public key."""
        return sha256(self.public_pem.encode())[:40]

    def sign(self, data: bytes) -> str:
        if self.scheme == "ed25519":
            return self._priv.sign(data).hex()
        return self._priv.sign(
            data, padding.PSS(mgf=padding.MGF1(hashes.SHA256()),
                              salt_length=padding.PSS.MAX_LENGTH),
            hashes.SHA256(),
        ).hex()

    def sign_obj(self, obj: Any) -> str:
        return self.sign(canonical_json(obj))

    def private_pem(self) -> str:
        return self._priv.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ).decode()

    @classmethod
    def from_private_pem(cls, pem: str, scheme: str = "ed25519") -> "KeyPair":
        priv = serialization.load_pem_private_key(pem.encode(), password=None)
        return cls(scheme=scheme, _priv=priv)


def verify_signature(public_pem: str, data: bytes, signature_hex: str) -> bool:
    try:
        pub = serialization.load_pem_public_key(public_pem.encode())
        sig = bytes.fromhex(signature_hex)
        if isinstance(pub, ed25519.Ed25519PublicKey):
            pub.verify(sig, data)
        else:
            pub.verify(
                sig, data,
                padding.PSS(mgf=padding.MGF1(hashes.SHA256()),
                            salt_length=padding.PSS.MAX_LENGTH),
                hashes.SHA256(),
            )
        return True
    except (InvalidSignature, ValueError):
        return False


def verify_obj_signature(public_pem: str, obj: Any, signature_hex: str) -> bool:
    return verify_signature(public_pem, canonical_json(obj), signature_hex)


@dataclass
class MerkleProof:
    leaf: str
    index: int
    path: list[str]  # sibling hashes bottom-up


def merkle_root(leaves: Sequence[str]) -> str:
    """Merkle root over hex-string leaves (already hashed). Empty -> hash of ''."""
    if not leaves:
        return sha256(b"")
    level = list(leaves)
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [sha256((level[i] + level[i + 1]).encode())
                 for i in range(0, len(level), 2)]
    return level[0]


def merkle_proof(leaves: Sequence[str], index: int) -> MerkleProof:
    path = []
    level = list(leaves)
    i = index
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        sib = i + 1 if i % 2 == 0 else i - 1
        path.append(level[sib])
        level = [sha256((level[j] + level[j + 1]).encode())
                 for j in range(0, len(level), 2)]
        i //= 2
    return MerkleProof(leaf=leaves[index], index=index, path=path)


def verify_merkle_proof(root: str, proof: MerkleProof) -> bool:
    h = proof.leaf
    i = proof.index
    for sib in proof.path:
        h = sha256(((h + sib) if i % 2 == 0 else (sib + h)).encode())
        i //= 2
    return h == root
