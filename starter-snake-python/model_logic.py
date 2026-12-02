import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from collections import deque
import os


torch.set_num_threads(1)   # keep inference light and fast
SIZE = 11
MOVES = ["up", "down", "left", "right"]          # labels 0..3, same as training
DIRS = [(0, 1), (0, -1), (-1, 0), (1, 0)]        # up is y+1

# ---- the SAME network definition as in train.py (must match exactly) ----
class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1); self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1); self.b2 = nn.BatchNorm2d(c)
    def forward(self, x):
        return F.relu(x + self.b2(self.c2(F.relu(self.b1(self.c1(x))))))

class PolicyNet(nn.Module):
    def __init__(self, in_ch=9, c=32, blocks=3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_ch, c, 3, padding=1),
                                  nn.BatchNorm2d(c), nn.ReLU())
        self.blocks = nn.Sequential(*[Block(c) for _ in range(blocks)])
        self.head = nn.Sequential(nn.Conv2d(c, 4, 1), nn.ReLU(), nn.Flatten(),
                                  nn.Linear(4 * 11 * 11, 4))
    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))

model = PolicyNet(c=int(os.environ.get("NET_C", "32")),
                  blocks=int(os.environ.get("NET_BLOCKS", "3")))
model.load_state_dict(torch.load(
    os.path.join(os.path.dirname(__file__), os.environ.get("POLICY", "policy.pt")),
    map_location="cpu"))
model.eval()

def encode_live(state):
    """Build the same 9-layer board as build_dataset.py, but from the LIVE
    game format. NOTE: live data uses lowercase keys ("x", "y", "body"),
    while the replay files used capitalized ones ("X", "Y", "Body")."""
    snakes = state["board"]["snakes"]
    me = state["you"]
    my_len = len(me["body"])
    x = np.zeros((9, SIZE, SIZE), dtype=np.float32)

    def put(ch, p):
        x[ch, p["y"], p["x"]] = 1.0

    put(0, me["body"][0])
    for p in me["body"][1:]:
        put(1, p)
    for s in snakes:
        if s["id"] == me["id"]:
            continue
        put(2, s["body"][0])
        for p in s["body"][1:]:
            put(3, p)
        if len(s["body"]) >= my_len:
            put(8, s["body"][0])
    for p in state["board"]["food"]:
        put(4, p)
    for p in state["board"].get("hazards", []):
        put(5, p)
    x[6, :, :] = me["health"] / 100.0
    x[7, :, :] = my_len / 20.0
    return x


def blocked_cells(state):
    # Every snake's body except the tail tip (it moves away next turn)
    cells = set()
    for s in state["board"]["snakes"]:
        for p in s["body"][:-1]:
            cells.add((p["x"], p["y"]))
    return cells


def flood(start, blocked):
    # Count squares reachable from `start`; small = dead end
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
    head = state["you"]["body"][0]
    my_len = len(state["you"]["body"])
    blocked = blocked_cells(state)

    # 1) Ask the network for its 4 move scores
    with torch.no_grad():
        x = torch.tensor(encode_live(state)).unsqueeze(0)   # add batch dimension
        scores = model(x)[0].numpy()

    # 2) SAFETY LAYER: rate each move, then pick the best-scoring safe one
    best, best_key = None, None
    for i, (dx, dy) in enumerate(DIRS):
        n = (head["x"] + dx, head["y"] + dy)
        fatal = not (0 <= n[0] < SIZE and 0 <= n[1] < SIZE) or n in blocked
        if fatal:
            key = (0, 0, scores[i])            # worst category
        else:
            area = flood(n, blocked)
            trap = area < my_len               # would get stuck in a small pocket
            key = (2 if not trap else 1, 0, scores[i])  # safe > trap > fatal
        if best_key is None or key > best_key:
            best, best_key = i, key
    return MOVES[best]