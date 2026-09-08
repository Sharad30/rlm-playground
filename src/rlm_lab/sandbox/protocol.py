"""Length-prefixed JSON framing over a socket, shared by parent and worker.

Wire format (mirrors rlm-official's broker): a 4-byte big-endian unsigned length
prefix, followed by that many bytes of UTF-8 JSON. ``recv_msg`` returns ``None``
on a clean EOF so callers can detect a dead peer.
"""

from __future__ import annotations

import json
import socket
import struct

_HEADER = struct.Struct(">I")  # 4-byte unsigned length prefix


def send_msg(sock: socket.socket, obj: dict) -> None:
    """Send one JSON object framed with a 4-byte length prefix."""
    body = json.dumps(obj).encode("utf-8")
    sock.sendall(_HEADER.pack(len(body)) + body)


def _recv_exactly(sock: socket.socket, n: int) -> bytes | None:
    """Read exactly ``n`` bytes, or ``None`` if the peer closed first."""
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_msg(sock: socket.socket) -> dict | None:
    """Receive one framed JSON object, or ``None`` on EOF."""
    header = _recv_exactly(sock, _HEADER.size)
    if header is None:
        return None
    (length,) = _HEADER.unpack(header)
    body = _recv_exactly(sock, length)
    if body is None:
        return None
    return json.loads(body.decode("utf-8"))
