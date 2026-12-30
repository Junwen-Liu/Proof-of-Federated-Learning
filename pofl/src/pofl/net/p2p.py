"""Minimal asyncio TCP peer-to-peer layer (JSON-lines protocol).

Used identically for N processes on one host (development / controlled
experiments) and for physical nodes over the 200 GbE fabric (config-driven
peer addresses) — see configs/.
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Awaitable, Callable

log = logging.getLogger("pofl.p2p")

Handler = Callable[[dict], Awaitable[None]]

MAX_LINE = 256 * 1024 * 1024  # model states / proofs can be large


class P2PNode:
    def __init__(self, node_id: str, host: str, port: int,
                 peers: list[tuple[str, int]]):
        self.node_id = node_id
        self.host, self.port = host, port
        self.peer_addrs = peers
        self.handlers: dict[str, Handler] = {}
        self._writers: dict[tuple[str, int], asyncio.StreamWriter] = {}
        self._writer_locks: dict[tuple[str, int], asyncio.Lock] = {}
        self._server: asyncio.AbstractServer | None = None

    def on(self, msg_type: str, handler: Handler) -> None:
        self.handlers[msg_type] = handler

    async def start(self) -> None:
        self._server = await asyncio.start_server(
            self._serve, self.host, self.port, limit=MAX_LINE)
        log.info("%s listening on %s:%d", self.node_id, self.host, self.port)

    async def _serve(self, reader: asyncio.StreamReader,
                     writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                line = await reader.readline()
                if not line:
                    break
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                handler = self.handlers.get(msg.get("type"))
                if handler:
                    try:
                        await handler(msg)
                    except Exception:
                        log.exception("handler error for %s", msg.get("type"))
        finally:
            writer.close()

    async def _writer_for(self, addr: tuple[str, int]):
        w = self._writers.get(addr)
        if w is None or w.is_closing():
            try:
                # bounded connect: an unreachable peer (NAT, firewall) must
                # not stall broadcasts for the kernel's full SYN timeout
                _, w = await asyncio.wait_for(
                    asyncio.open_connection(*addr, limit=MAX_LINE),
                    timeout=3.0)
                self._writers[addr] = w
            except (OSError, asyncio.TimeoutError):
                return None
        return w

    async def send(self, addr: tuple[str, int], msg: dict) -> bool:
        lock = self._writer_locks.setdefault(addr, asyncio.Lock())
        async with lock:
            w = await self._writer_for(addr)
            if w is None:
                return False
            try:
                w.write(json.dumps(msg).encode() + b"\n")
                await w.drain()
                return True
            except OSError:
                self._writers.pop(addr, None)
                return False

    async def broadcast(self, msg: dict) -> int:
        msg.setdefault("from", self.node_id)
        results = await asyncio.gather(
            *(self.send(a, dict(msg)) for a in self.peer_addrs))
        return sum(results)

    async def stop(self) -> None:
        # close outbound writers first: peers' servers are waiting on them
        for w in self._writers.values():
            try:
                w.close()
            except Exception:
                pass
        self._writers.clear()
        if self._server:
            self._server.close()
            try:
                # py3.12 wait_closed() also waits for live handler connections
                await asyncio.wait_for(self._server.wait_closed(), timeout=1.0)
            except asyncio.TimeoutError:
                pass
