import re, time, os, urllib.request

LB = "d692fd01-5376-4060-8c4c-91dc2ecfe3ba"
BASE = "https://arena.battlesnake.com"
OUT_FILE = "my_game_ids.txt"

# Snakes to learn from: name -> entry id (the UUID in the snake's leaderboard link)
ENTRIES = {
    "IronFang": "78b07154-9ceb-4604-9b02-17c1e0892871",
}
MAX_PAGES = None        # None = fetch all pages; set an int to cap pages
UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
GAME = re.compile(r"/games/(" + UUID + ")")
PAGE_INFO = re.compile(r"Page\s+(\d+)\s+of\s+(\d+)")


def fetch(url, retries=3):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(retries):
        try:
            return urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "ignore")
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def games_on_page(html):
    # Keep every game link found in table rows, preserving newest-to-oldest order
    ids = []
    seen = set()
    for row in re.findall(r"<tr.*?</tr>", html, re.S):
        m = GAME.search(row)
        if m:
            gid = m.group(1)
            if gid not in seen:
                seen.add(gid)
                ids.append(gid)
    return ids


known = set()
if os.path.exists(OUT_FILE):
    with open(OUT_FILE, encoding="utf-8") as f:
        known = {l.strip().rstrip("/").split("/")[-1] for l in f if l.strip()}

new = []
with open("game_sources.csv", "a", encoding="utf-8") as src:
    for name, entry in ENTRIES.items():
        snake_games = []
        seen_for_snake = set()
        page = 1
        completed = True

        while MAX_PAGES is None or page <= MAX_PAGES:
            url = f"{BASE}/leaderboards/{LB}/entries/{entry}?page={page}"
            try:
                html = fetch(url)
            except Exception as e:
                print(name, "page", page, "failed:", e)
                completed = False
                break

            page_games = games_on_page(html)
            if not page_games:
                break

            added_this_page = [g for g in page_games if g not in seen_for_snake]
            if not added_this_page:
                break  # safety stop if the server repeats the last page

            snake_games.extend(added_this_page)
            seen_for_snake.update(added_this_page)

            text = re.sub(r"<[^>]+>", " ", html)
            m = PAGE_INFO.search(text)
            total_pages = int(m.group(2)) if m else None
            print(f"{name} page {page}" + (f"/{total_pages}" if total_pages else "") + f": {len(added_this_page)} games")

            if total_pages is not None and page >= total_pages:
                break

            page += 1
            time.sleep(1)          # be polite to the server

        if not completed:
            print(f"!! {name}: stopped early due to error; skipping to avoid trimming the wrong 5 games")
            continue

        # History is newest -> oldest, so the 5 earliest games are the last 5 items
        eligible = snake_games[:-5]
        fresh = [g for g in eligible if g not in known]
        for g in fresh:
            known.add(g)
            new.append(g)
            src.write(f"{g},{name}\n")

        print(f"== {name}: {len(snake_games)} total found, skipped 5 earliest, {len(fresh)} new added")

with open(OUT_FILE, "a", encoding="utf-8") as f:
    for g in new:
        f.write(g + "\n")
print("added", len(new), f"game ids to {OUT_FILE}")