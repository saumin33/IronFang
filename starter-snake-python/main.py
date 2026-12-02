# Welcome to
# __________         __    __  .__                               __
# \______   \_____ _/  |__/  |_|  |   ____   ______ ____ _____  |  | __ ____
#  |    |  _/\__  \\   __\   __\  | _/ __ \ /  ___//    \\__  \ |  |/ // __ \
#  |    |   \ / __ \|  |  |  | |  |_\  ___/ \___ \|   |  \/ __ \|    <\  ___/
#  |________/(______/__|  |__| |____/\_____>______>___|__(______/__|__\\_____>
#
# This file can be a nice home for your Battlesnake logic and helper functions.
# For more info see docs.battlesnake.com

import random
import time
import typing


# info is called when you create your Battlesnake on play.battlesnake.com
# and controls your Battlesnake's appearance
def info() -> typing.Dict:
    print("INFO")

    return {
        "apiversion": "1",
        "author": "saumin33",
        "color": "#FF3434",
        "head": "smart-caterpillar",
        "tail": "mystic-moon",
    }


# start is called when your Battlesnake begins a game
def start(game_state: typing.Dict):
    print("GAME START")


# end is called when your Battlesnake finishes a game
def end(game_state: typing.Dict):
    print("GAME OVER\n")


# Load the model once, when the server starts. If loading fails, print why and
# fall back to simple safe-move logic so the snake still plays.
try:
    from model_logic import choose_move
    print("Model loaded")
except Exception as e:
    choose_move = None
    print("MODEL FAILED TO LOAD:", repr(e))


def fallback_move(game_state: typing.Dict) -> str:
    # Pick a random move that doesn't hit a wall or a snake's body
    head = game_state["you"]["body"][0]
    w, h = game_state["board"]["width"], game_state["board"]["height"]
    blocked = set()
    for s in game_state["board"]["snakes"]:
        for p in s["body"][:-1]:
            blocked.add((p["x"], p["y"]))
    options = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0)}
    safe = []
    for name, (dx, dy) in options.items():
        x, y = head["x"] + dx, head["y"] + dy
        if 0 <= x < w and 0 <= y < h and (x, y) not in blocked:
            safe.append(name)
    return random.choice(safe) if safe else "down"


# move is called on every turn and returns your next move
# Valid moves are "up", "down", "left", or "right"
def move(game_state: typing.Dict) -> typing.Dict:
    t0 = time.time()
    next_move = None

    # Ask the model first
    if choose_move is not None:
        try:
            next_move = choose_move(game_state)
        except Exception as e:
            print(f"MOVE {game_state['turn']}: model error {repr(e)}")

    # If the model isn't available or crashed, use the fallback
    if next_move is None:
        next_move = fallback_move(game_state)

    ms = (time.time() - t0) * 1000
    print(f"MOVE {game_state['turn']}: {next_move} "
          f"(model={choose_move is not None}, {ms:.0f} ms)")
    return {"move": next_move}


# Start server when `python main.py` is run
if __name__ == "__main__":
    from server import run_server

    run_server({"info": info, "start": start, "move": move, "end": end})