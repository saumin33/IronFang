from model_logic import choose_move

def snake(sid, name, health, cells):
    return {"id": sid, "name": name, "health": health,
            "body": [{"x": x, "y": y} for x, y in cells]}

opp = snake("opp", "opp", 96, [(4,8),(4,7),(4,6),(3,6),(2,6),(2,5)])
me = snake("me", "Anac-1", 87, [(5,7),(5,6),(5,5),(6,5)])
state = {"turn": 20, "you": me,
         "board": {"width": 11, "height": 11,
                   "food": [{"x": 4, "y": 10}, {"x": 7, "y": 1}],
                   "snakes": [opp, me], "hazards": []}}
print(choose_move(state))
