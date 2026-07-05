"""Pending-transaction pool."""
from __future__ import annotations

from .transactions import Transaction


class Mempool:
    def __init__(self, max_size: int = 100_000):
        self._txs: dict[str, Transaction] = {}
        self.max_size = max_size

    def add(self, tx: Transaction) -> bool:
        if len(self._txs) >= self.max_size or tx.tx_id in self._txs:
            return False
        if not tx.verify():
            return False
        self._txs[tx.tx_id] = tx
        return True

    def take(self, n: int) -> list[Transaction]:
        """Oldest-first batch for the next block (not removed until confirmed)."""
        txs = sorted(self._txs.values(), key=lambda t: t.timestamp)[:n]
        return txs

    def remove_confirmed(self, txs: list[Transaction]) -> None:
        for tx in txs:
            self._txs.pop(tx.tx_id, None)

    def __len__(self) -> int:
        return len(self._txs)
