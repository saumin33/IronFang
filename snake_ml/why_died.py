import json
gid = "dab1b787-e724-4536-9ec6-c631e2334049"
msgs = json.load(open(f"raw/{gid}.json"))
frames = [m["Data"] for m in msgs if m.get("Type") == "frame"]
f = frames[20]                      # the board BEFORE the fatal move
for s in f["Snakes"]:
    print(s["Name"], "health", s["Health"], "body", [(p["X"], p["Y"]) for p in s["Body"]])
print("food:", [(p["X"], p["Y"]) for p in f["Food"]])
me = next(s for s in f["Snakes"] if s["Name"] == "Anac-1")
hx, hy = me["Body"][0]["X"], me["Body"][0]["Y"]
for name, (dx, dy) in {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0)}.items():
    print(name, (hx + dx, hy + dy))