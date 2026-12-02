# Welcome to
# __________         __    __  .__                               __
# \______   \_____ _/  |__/  |_|  |   ____   ______ ____ _____  |  | __ ____
#  |    |  _/\__  \\   __\   __\  | _/ __ \ /  ___//    \\__  \ |  |/ // __ \
#  |    |   \ / __ \|  |  |  | |  |_\  ___/ \___ \|   |  \/ __ \|    <\  ___/
#  |________/(______/__|  |__| |____/\_____>______>___|__(______/__|__\\_____>
#
# For more info see docs.battlesnake.com

import random
import time
import typing
from collections import deque
import os


def info() -> typing.Dict:
    print("INFO")
    return {
        "apiversion": "1",
        "author": "saumin33",
        "color": "#FF3434",
        "head": "smart-caterpillar",
        "tail": "mystic-moon",
    }


def start(game_state: typing.Dict):
    print("GAME START")


def end(game_state: typing.Dict):
    print("GAME OVER\n")


# ---------------------------------------------------------------------
# Load the neural network. If this fails, the rules below still work
# (the network is just skipped).
# ---------------------------------------------------------------------
try:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from model_logic import model, encode_live
    MODEL_OK = True
    print("Model loaded", flush=True)
except Exception as e:
    MODEL_OK = False
    print("MODEL FAILED TO LOAD:", repr(e), flush=True)

# ---------------------------------------------------------------------
# Board basics
# ---------------------------------------------------------------------
SIZE = 11
MOVES = ["up", "down", "left", "right"]
DIRS = [(0, 1), (0, -1), (-1, 0), (1, 0)]   # up is y+1, same order as MOVES

# ---------- tuning knobs: change one at a time and re-test ----------
HUNGRY_BELOW = 30      # below this health, the snake steers toward food
FOOD_STEP_BONUS = 2.0  # score per step closer to food (only when hungry)
EAT_BONUS = 2.0        # extra score for stepping onto food (only when hungry)
KILL_BONUS = 0.0       # score for moving next to a smaller enemy head
SPACE_WEIGHT = 1.0     # score for having more room to move into
NET_DEADLINE = 0.15    # seconds: if we're already this slow, skip the network
USE_NET = not os.environ.get("NO_NET")    # NO_NET=1 gives a rules-only snake


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def blocked_cells(state):
    # Every snake's body except the tail tip (it moves away next turn).
    # When a snake has just eaten, its last two segments share a square,
    # so that square stays blocked automatically.
    cells = set()
    for s in state["board"]["snakes"]:
        for p in s["body"][:-1]:
            cells.add((p["x"], p["y"]))
    return cells


def flood(start, blocked):
    # Count squares reachable from `start` (a small number means a dead end)
    seen, q = {start}, deque([start])
    while q:
        cx, cy = q.popleft()
        for dx, dy in DIRS:
            n = (cx + dx, cy + dy)
            if 0 <= n[0] < SIZE and 0 <= n[1] < SIZE and n not in blocked and n not in seen:
                seen.add(n)
                q.append(n)
    return len(seen)


def choose_move(state):
    t0 = time.time()                       # start the clock (speed guard)
    me = state["you"]
    head = (me["body"][0]["x"], me["body"][0]["y"])
    my_len = len(me["body"])
    health = me["health"]
    blocked = blocked_cells(state)         # squares that kill me
    food = [(p["x"], p["y"]) for p in state["board"]["food"]]

    # Split enemy heads into dangerous (as long as me or longer) and killable (shorter)
    big_heads, small_heads = [], []
    for s in state["board"]["snakes"]:
        if s["id"] == me["id"]:
            continue
        h = (s["body"][0]["x"], s["body"][0]["y"])
        (big_heads if len(s["body"]) >= my_len else small_heads).append(h)

    # Squares a dangerous enemy head could step onto next turn
    danger_zone = set()
    for hx, hy in big_heads:
        for dx, dy in DIRS:
            danger_zone.add((hx + dx, hy + dy))

    hungry = health < HUNGRY_BELOW
    cur_food = min((manhattan(head, f) for f in food), default=None)

    # ---- Step 1: rate each of the 4 moves with cheap rules ----
    # tier 0 = fatal (wall or body)
    # tier 1 = trapped (reachable area smaller than my length)
    # tier 2 = risky (next to an enemy head that would win a head-to-head)
    # tier 3 = could get cornered (little room if big enemies move first)
    # tier 4 = clean
    info_list = []
    for dx, dy in DIRS:
        n = (head[0] + dx, head[1] + dy)
        off_board = not (0 <= n[0] < SIZE and 0 <= n[1] < SIZE)
        if off_board or n in blocked:
            info_list.append((0, 0.0))
            continue

        area = flood(n, blocked)                            # room if nobody moves
        area_p = flood(n, blocked | (danger_zone - {n}))    # room if big enemies cut me off

        if area < my_len:
            tier = 1
        elif n in danger_zone:
            tier = 2
        elif area_p < my_len:
            tier = 3
        else:
            tier = 4

        # Prefer squares with more room (0 to SPACE_WEIGHT)
        bonus = SPACE_WEIGHT * min(area_p, 3 * my_len) / (3 * my_len)

        # Aggression: next to a smaller head is a chance to kill it
        if tier == 4 and any(manhattan(n, h) == 1 for h in small_heads):
            bonus += KILL_BONUS

        # Hunger: when low on health, reward moving closer to food
        if hungry and food:
            fd = min(manhattan(n, f) for f in food)
            bonus += FOOD_STEP_BONUS * (cur_food - fd)      # +2 if closer, -2 if farther
            if n in food:
                bonus += EAT_BONUS

        info_list.append((tier, bonus))

    # ---- Step 2: ask the network, but only if we still have time ----
    logp = [0.0, 0.0, 0.0, 0.0]            # zeros = "no opinion" if we skip it
    if MODEL_OK and USE_NET:
        if time.time() - t0 < NET_DEADLINE:
            try:
                with torch.no_grad():
                    x = torch.tensor(encode_live(state)).unsqueeze(0)
                    logp = F.log_softmax(model(x), dim=1)[0].tolist()
            except Exception as e:
                print("network error:", repr(e), flush=True)
        else:
            print("skipping network: out of time", flush=True)

    # ---- Step 3: pick the best move ----
    # Safety tier decides first. Within a tier: network opinion + bonuses.
    best = max(range(4), key=lambda i: (info_list[i][0], info_list[i][1] + logp[i]))
    return MOVES[best]


def fallback_move(game_state: typing.Dict) -> str:
    # Last resort if choose_move itself crashes: a random move that avoids walls and bodies
    head = game_state["you"]["body"][0]
    w, h = game_state["board"]["width"], game_state["board"]["height"]
    blocked = blocked_cells(game_state)
    safe = []
    for name, (dx, dy) in zip(MOVES, DIRS):
        x, y = head["x"] + dx, head["y"] + dy
        if 0 <= x < w and 0 <= y < h and (x, y) not in blocked:
            safe.append(name)
    return random.choice(safe) if safe else "down"


def move(game_state: typing.Dict) -> typing.Dict:
    t0 = time.time()
    try:
        next_move = choose_move(game_state)
        source = "model" if MODEL_OK else "rules"
    except Exception as e:
        print(f"MOVE {game_state['turn']}: error {repr(e)}", flush=True)
        next_move = fallback_move(game_state)
        source = "fallback"

    ms = (time.time() - t0) * 1000
    print(f"MOVE {game_state['turn']}: {next_move} ({source}, {ms:.0f} ms)", flush=True)
    return {"move": next_move}


# Start server when `python main.py` is run
if __name__ == "__main__":
    from server import run_server

    print("Starting server...", flush=True)
    run_server({"info": info, "start": start, "move": move, "end": end})