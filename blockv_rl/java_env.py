"""Client for the Block V Java TCP server (TetrisTCPserver_v0.9.jar)."""

import io
import shutil
import socket
import struct
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from . import engine

# The jar ships inside the package (a copy of Final_tetris_RL/TetrisTCP/out/
# artifacts/TetrisTCPServer_jar/TetrisTCPserver_v0.9.jar), so that it is
# there after `pip install`. It needs Java 11 or newer.
SERVER_JAR = Path(__file__).resolve().parent / "server" / "TetrisTCPserver_v0.9.jar"
PORT = 10612

# TetrisGame.brick_colors, indexed by piece id.
BRICK_COLORS = np.array([
    (0, 0, 0), (204, 102, 102), (102, 204, 102), (102, 102, 204),
    (204, 204, 102), (204, 102, 204), (102, 204, 204), (218, 170, 0),
    (255, 90, 0), (220, 0, 60), (0, 130, 90), (140, 80, 30),
    (120, 0, 180), (0, 130, 255)], np.int32)


@dataclass
class Response:
    game_over: bool
    lines: int
    height: int
    holes: int
    next_id: int
    next_grid: np.ndarray      # 5 x 5, row 0 = top
    png: bytes

    def piece_grid(self):
        """Piece id of every drawn cell, H x W, row 0 = top of the screen."""
        img = np.asarray(Image.open(io.BytesIO(self.png)).convert("RGB"),
                         np.int32)
        centres = img[5::10, 5::10]                       # H x W x 3
        dist = np.abs(centres[:, :, None, :] - BRICK_COLORS).sum(-1)
        if dist.min(-1).max() != 0:
            raise ValueError("unknown colour in server screenshot")
        return dist.argmin(-1)


def port_open(host="127.0.0.1", port=PORT):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def start_server(jar=SERVER_JAR, wait=15.0):
    """Start the Java server and return its process once the port accepts."""
    if port_open():
        raise RuntimeError(f"port {PORT} is already in use")
    if shutil.which("java") is None:
        raise RuntimeError("Java was not found. Install Java 11 or newer "
                           "(on Colab: !apt-get -qq install -y default-jre-headless)")
    proc = subprocess.Popen(
        ["java", "-Djava.awt.headless=true", "-jar", str(jar)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + wait
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("Java server exited during start-up")
        if port_open():
            return proc
        time.sleep(0.1)
    proc.kill()
    raise RuntimeError("Java server did not open its port")


class JavaClient:
    """One connection = one game on the server."""

    def __init__(self, host="127.0.0.1", port=PORT):
        self.sock = socket.create_connection((host, port))
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def close(self):
        self.sock.close()

    def _recv(self, n):
        # The server sends each response in several small writes. Without
        # immediate ACKs every request stalls about 40 ms (Nagle on its side,
        # delayed ACK on ours). Linux clears the flag again, so set it on
        # every read.
        if hasattr(socket, "TCP_QUICKACK"):
            self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_QUICKACK, 1)
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("server closed the connection")
            buf += chunk
        return bytes(buf)

    def request(self, line):
        self.sock.sendall(line.encode() + b"\n")
        return self.read_response()

    def read_response(self):
        over, lines, height, holes, next_id = struct.unpack(
            ">Biiii", self._recv(17))
        grid = np.frombuffer(self._recv(25), np.uint8).reshape(5, 5)
        (size,) = struct.unpack(">i", self._recv(4))
        return Response(bool(over), lines, height, holes, next_id, grid,
                        self._recv(size))

    def send(self, cmd, a=0, b=1):
        return self.request(format_command(cmd, a, b))


def format_command(cmd, a=0, b=1):
    if cmd == engine.CMD_START:
        return "start"
    if cmd == engine.CMD_MOVE:
        return f"move {a}"
    if cmd == engine.CMD_ROTATE:
        return f"rotate {a} {b}"
    if cmd == engine.CMD_DROP:
        return "drop"
    if cmd == engine.CMD_NEW_PIECE:
        return f"new_piece {a}"
    raise ValueError(cmd)
