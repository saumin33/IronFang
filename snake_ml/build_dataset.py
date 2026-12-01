import json, glob, os
import numpy as np
size = 11
DELTA = {(0, 1): 0, (0, -1): 1, (-1, 0): 2, (1, 0): 3}  # up, down, left, right

def encode (frame , me_id):
    """turn one board state into a 9 x 11 x 11 array (like a 9-layer image), seen from pov of the snake with id me_id"""
    snakes = frame['Snakes']
    me = next(s for s in snakes if s['ID'] == me_id) # find my snake
    my_len = len(me['Body'])
    x = np.zeros((9, size, size), dtype=np.float32) # 9 empty layers

    def put(ch, p):
        # Mark a cell as 1 on layer `ch`. Row = y, column = x.
        x[ch, p["Y"], p["X"]] = 1.0

    # Layer 0: my head. Layer 1: the rest of my body.
    # (Body[0] is the head, as we saw in the data.)
    put(0, me["Body"][0])
    for p in me["Body"][1:]:
        put(1, p)
    
    for s in snakes:
        # Skip myself and any snake that is already dead
        if s["ID"] == me_id or s["Death"] is not None:
            continue
        put(2, s["Body"][0])             # Layer 2: enemy heads
        for p in s["Body"][1:]:
            put(3, p)                    # Layer 3: enemy bodies
        if len(s["Body"]) >= my_len:
            put(8, s["Body"][0])         # Layer 8: enemy heads that would beat me
                                         # (or tie me) in a head-to-head collision

    for p in frame["Food"]:
        put(4, p)                        # Layer 4: food
    for p in frame["Hazards"]:
        put(5, p)                        # Layer 5: hazards (empty in standard games)

    # Layers 6 and 7 are single numbers (health, length) copied across the whole
    # board, so the CNN can see them. Dividing keeps values in a small range.
    x[6, :, :] = me["Health"] / 100.0
    x[7, :, :] = my_len / 20.0
    return x


def process_game(path):
    """Read one downloaded game and return (list of states, list of move labels),
    using only the winner's moves."""
    msgs = json.load(open(path))
    # Keep only "frame" messages, in order. Each frame is one turn.
    frames = [m["Data"] for m in msgs if m.get("Type") == "frame"]
    if len(frames) < 2:
        return None  # too short to get any (state, move) pair

    # Find the winner: exactly one snake still alive in the last frame.
    alive = [s for s in frames[-1]["Snakes"] if s["Death"] is None]
    if len(alive) != 1:
        return None  # draw or unfinished game, so skip it
    winner = alive[0]["ID"]

    X, y = [], []
    # Look at each pair of consecutive frames: (turn t, turn t+1)
    for a, b in zip(frames[:-1], frames[1:]):
        sa = next((s for s in a["Snakes"] if s["ID"] == winner), None)
        sb = next((s for s in b["Snakes"] if s["ID"] == winner), None)
        if sa is None or sb is None:
            continue  # winner missing in a frame, skip this pair

        # The move made = how the head moved between the two frames.
        h0, h1 = sa["Body"][0], sb["Body"][0]
        d = (h1["X"] - h0["X"], h1["Y"] - h0["Y"])
        if d not in DELTA:
            continue  # not a normal one-step move, skip (e.g. no movement)

        X.append(encode(a, winner))  # the board BEFORE the move
        y.append(DELTA[d])           # the move that was made (label 0 to 3)
    return X, y


def main():
    os.makedirs("data", exist_ok=True)
    allX, ally, allg = [], [], []

    # Go through every downloaded game in raw/
    for gi, path in enumerate(sorted(glob.glob("raw/*.json"))):
        res = process_game(path)
        if res is None:
            print("skipped", path)
            continue
        X, y = res
        allX += X
        ally += y
        allg += [gi] * len(y)  # remember which game each example came from
        print(path.split("/")[-1], len(y), "examples")

    # Stack everything into big arrays and save them for training
    X = np.stack(allX)                    # shape: (examples, 9, 11, 11)
    y = np.array(ally, dtype=np.int64)    # shape: (examples,)  values 0..3
    g = np.array(allg, dtype=np.int64)    # game index per example
    np.save("data/X.npy", X)
    np.save("data/y.npy", y)
    np.save("data/g.npy", g)  # used later to split train/validation BY GAME

    print("total:", X.shape, "label counts (up,down,left,right):",
          np.bincount(y, minlength=4))


main()     


