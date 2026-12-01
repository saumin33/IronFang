import asyncio, json, os, websockets

async def fetch_game(game_id):
    url = f"wss://arena.battlesnake.com/api/games/{game_id}/events"
    msgs = []
    async with websockets.connect(url) as ws:
        try:
            async for msg in ws:
                msgs.append(json.loads(msg))
        except websockets.ConnectionClosed:
            pass
    return msgs

async def main():
    os.makedirs("raw", exist_ok=True)
    ids = [l.strip().rstrip("/").split("/")[-1] for l in open("ids.txt") if l.strip()]
    for gid in ids:
        path = f"raw/{gid}.json"
        if os.path.exists(path):
            continue
        try:
            msgs = await fetch_game(gid)
            if not msgs:
                print(gid, "got 0 messages, not saving")
                continue
            json.dump(msgs, open(path, "w"))
            print(gid, len(msgs), "messages")
        except Exception as e:
            print(gid, "failed:", e)
        await asyncio.sleep(1)

asyncio.run(main())
