import glob, json, os
import numpy as np
import torch

# Reuse your snake's own rules, knobs and model (this prints "Model loaded")
from main import (blocked_cells, flood, manhattan, DIRS, SIZE, HUNGRY_BELOW,
                  FOOD_STEP_BONUS, EAT_BONUS, SPACE_WEIGHT, model, encode_live)

MY_NAME = "IronFang"
RAW_GLOB = "../snake_ml/raw_mine/*.json"   # your games, downloaded by score.py
OUT = "../snake_ml/data"


def to_live(frame, me_id):
    """Turn a replay frame (capitalized keys) into the live /move format
    that encode_live and the rules expect. Dead snakes are dropped."""
    alive = [s for s in frame["Snakes"] if s["Death"] is None]
    snakes = [{"id": s["ID"], "health": s["Health"],
               "body": [{"x": p["X"], "y": p["Y"]} for p in s["Body"]]} for s in alive]
    me = next((s for s in snakes if s["id"] == me_id), None)
    if me is None:
        return None                      # I'm already dead in this frame
    return {"you": me,
            "board": {"width": SIZE, "height": SIZE, "snakes": snakes,
                      "food": [{"x": p["X"], "y": p["Y"]} for p in frame["Food"]],
                      "hazards": [{"x": p["X"], "y": p["Y"]} for p in frame["Hazards"]]}}


def rate_moves(state):
    """The teacher: the same tier and bonus logic as choose_move, with the
    network and the aggression bonus left out. Keep this in sync if you change
    the rules in main.py. Returns [(tier, bonus)] for up, down, left, right."""
    me = state["you"]
    head = (me["body"][0]["x"], me["body"][0]["y"])
    my_len = len(me["body"])
    blocked = blocked_cells(state)
    food = [(p["x"], p["y"]) for p in state["board"]["food"]]
    big_heads = [(s["body"][0]["x"], s["body"][0]["y"]) for s in state["board"]["snakes"]
                 if s["id"] != me["id"] and len(s["body"]) >= my_len]
    danger_zone = {(hx + dx, hy + dy) for hx, hy in big_heads for dx, dy in DIRS}
    hungry = me["health"] < HUNGRY_BELOW
    cur_food = min((manhattan(head, f) for f in food), default=None)

    out = []
    for dx, dy in DIRS:
        n = (head[0] + dx, head[1] + dy)
        if not (0 <= n[0] < SIZE and 0 <= n[1] < SIZE) or n in blocked:
            out.append((0, 0.0))
            continue
        area = flood(n, blocked)
        area_p = flood(n, blocked | (danger_zone - {n}))
        if area < my_len:
            tier = 1
        elif n in danger_zone:
            tier = 2
        elif area_p < my_len:
            tier = 3
        else:
            tier = 4
        bonus = SPACE_WEIGHT * min(area_p, 3 * my_len) / (3 * my_len)
        if hungry and food:
            fd = min(manhattan(n, f) for f in food)
            bonus += FOOD_STEP_BONUS * (cur_food - fd)
            if n in food:
                bonus += EAT_BONUS
        out.append((tier, bonus))
    return out


X, y = [], []
states = unclear = mistakes = 0
for path in sorted(glob.glob(RAW_GLOB)):
    frames = [m["Data"] for m in json.load(open(path)) if m.get("Type") == "frame"]
    me_id = next((s["ID"] for s in frames[0]["Snakes"] if s["Name"] == MY_NAME), None)
    if me_id is None:
        continue
    for fr in frames[:-1]:                       # the last frame has no move after it
        state = to_live(fr, me_id)
        if state is None:
            break
        states += 1
        keys = rate_moves(state)
        best_key = max(keys)
        best_moves = [i for i, k in enumerate(keys) if k == best_key]

        x = encode_live(state)
        with torch.no_grad():
            logits = model(torch.tensor(x).unsqueeze(0))[0].tolist()
        net_top = max(range(4), key=lambda i: logits[i])

        if len(best_moves) > 1:
            if net_top in best_moves:
                unclear += 1                     # tied safe moves and net picked one of them
                continue
            # Net picked a worse move! Teach it whichever tied best move the net preferred.
            best = max(best_moves, key=lambda i: logits[i])
        else:
            best = best_moves[0]

        if keys[net_top][0] < keys[best][0]:
            mistakes += 1                        # the raw network chose a worse safety tier
        X.append(x)
        y.append(best)

print(f"states seen: {states}   unclear (skipped): {unclear}   kept: {len(y)}")
print(f"network picked a worse safety tier on {mistakes} kept states "
      f"({100 * mistakes / max(len(y), 1):.1f}%)")
if y:
    print("label counts (up,down,left,right):", np.bincount(y, minlength=4))
    os.makedirs(OUT, exist_ok=True)
    np.save(f"{OUT}/Xd.npy", np.stack(X))
    np.save(f"{OUT}/yd.npy", np.array(y, dtype=np.int64))
    print("saved Xd.npy and yd.npy")