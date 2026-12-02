import re, time, os, urllib.request

LB = "d692fd01-5376-4060-8c4c-91dc2ecfe3ba"
BASE = "https://arena.battlesnake.com"

# Snakes to learn from: name -> entry id (the UUID in the snake's leaderboard link)
ENTRIES = {
    "Bwukinator":   "41e7c9d8-e4eb-41ce-ae20-3be140228d02",
    "Odiodin":      "cdceb34a-8b4a-437f-9edc-d956a6370995",
    "NMC2":         "fad08cd9-2d60-48ad-957d-c89ed80bd65d",
    "Deimos Denim": "d5732daf-24db-4fab-b94c-fdf853e69388",
    "Phobos Phlox": "bfa5569f-4fc1-4584-b6ef-be951496e9a7",
}
PAGES_PER_SNAKE = 10    # ~20 games per page; start small, raise later
UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
GAME = re.compile(r"/games/(" + UUID + ")")


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "ignore")


def wins_on_page(html):
    # Look at each table row; keep the game link only if the row says 1st place
    ids = []
    for row in re.findall(r"<tr.*?</tr>", html, re.S):
        m = GAME.search(row)
        if not m:
            continue
        text = re.sub(r"<[^>]+>", " ", row)
        if re.search(r"\b1st\b", text):
            ids.append(m.group(1))
    return ids


known = set()
if os.path.exists("ids.txt"):
    known = {l.strip().rstrip("/").split("/")[-1] for l in open("ids.txt") if l.strip()}

new = []
with open("game_sources.csv", "a") as src:
    for name, entry in ENTRIES.items():
        got = 0
        for page in range(PAGES_PER_SNAKE):
            url = f"{BASE}/leaderboards/{LB}/entries/{entry}?page={page}"
            try:
                html = fetch(url)
            except Exception as e:
                print(name, "page", page, "failed:", e)
                break
            has_games = bool(GAME.search(html))
            wins = [g for g in wins_on_page(html) if g not in known]
            for g in wins:
                known.add(g)
                new.append(g)
                src.write(f"{g},{name}\n")
            got += len(wins)
            print(f"{name} page {page}: {len(wins)} new wins")
            if not has_games:
                break              # ran out of pages
            time.sleep(1)          # be polite to the server
        print(f"== {name}: {got} wins collected")

with open("ids.txt", "a") as f:
    for g in new:
        f.write(g + "\n")
print("added", len(new), "game ids to ids.txt")