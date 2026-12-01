import asyncio, websockets

async def main():
    gid = "51a31295-aa61-4560-9311-f33bd17b34f6"
    url = f"wss://arena.battlesnake.com/api/games/{gid}/events"
    async with websockets.connect(url) as ws:
        for i in range(4):
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=10)
                print(i, msg[:800], "\n")
            except Exception as e:
                print(i, "ended:", repr(e))
                break

asyncio.run(main())
