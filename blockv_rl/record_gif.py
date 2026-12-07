"""Record one game on the real Java server as an animated GIF.

    python -m blockv_rl.record_gif runs/value_double2/best.pt --out best.gif

Each frame is the screenshot the server sends back for one request, enlarged,
with the line and piece counts written underneath. Games of the best agent
run for tens of thousands of pieces, so only the first `--pieces` are kept.
"""

import argparse
import io

import numpy as np
from PIL import Image, ImageDraw

from . import engine as E
from . import model as M
from .agent import ValueAgent
from .java_env import JavaClient, port_open, start_server
from .play_java import NetPolicy, verify


def frame(resp, pieces, scale):
    shot = Image.open(io.BytesIO(resp.png)).convert("RGB")
    w, h = shot.size
    img = Image.new("RGB", (w * scale, h * scale + 28), (20, 20, 24))
    img.paste(shot.resize((w * scale, h * scale), Image.NEAREST), (0, 0))
    ImageDraw.Draw(img).text(
        (8, h * scale + 8), f"lines {resp.lines}   pieces {pieces}",
        fill=(235, 235, 235))
    return img


def record(agent, out="game.gif", pieces=400, scale=3, ms=40):
    """Play one game on the Java server and save it as a GIF.

    `agent` is anything with act(env) -> (choice, _), where env is a BatchEnv
    on which enumerate() has been called. Returns (lines, pieces, game over).
    """
    policy = NetPolicy(agent, 1)
    proc = None if port_open() else start_server()
    frames = []
    try:
        client, game = JavaClient(), E.Game()
        resp = client.send(E.CMD_START)
        ids = np.unique(resp.piece_grid())
        game.start(int(ids[ids != 0][0]), resp.next_id)
        verify(game, resp, "start")
        frames.append(frame(resp, 0, scale))
        placed = 0
        while not game.game_over and placed < pieces:
            placed += 1
            for cmd in policy.commands([game], [0])[0]:
                resp = client.send(*cmd)
                game.send(*cmd, new_next=resp.next_id)
                verify(game, resp, cmd)
                frames.append(frame(resp, placed, scale))
        client.close()
    finally:
        if proc:
            proc.kill()
            proc.wait()          # so the port is free before anyone restarts it
    # One shared palette keeps the file small and the colours steady.
    pal = frames[len(frames) // 2].quantize(32)
    frames = [f.quantize(palette=pal, dither=Image.NONE) for f in frames]
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=ms, loop=0, optimize=False)
    print(f"{out}: {len(frames)} frames, {placed} pieces, "
          f"{game.lines} lines, game over: {game.game_over}")
    return game.lines, placed, game.game_over


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--out", default="best.gif")
    ap.add_argument("--search-width", type=int, default=4)
    ap.add_argument("--pieces", type=int, default=400)
    ap.add_argument("--scale", type=int, default=3)
    ap.add_argument("--ms", type=int, default=40, help="time per frame")
    args = ap.parse_args()

    net, ck = M.load(args.path)
    net.eval()
    agent = ValueAgent(net, ck.get("gamma", 0.99), args.search_width,
                       rho=ck.get("rho", 0.0))
    record(agent, args.out, args.pieces, args.scale, args.ms)


if __name__ == "__main__":
    main()
