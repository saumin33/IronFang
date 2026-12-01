import numpy as np
X = np.load("data/X.npy"); y = np.load("data/y.npy")
print("label counts (up,down,left,right):", np.bincount(y, minlength=4))

D = [(0, 1), (0, -1), (-1, 0), (1, 0)]   # up, down, left, right
off = bad = 0
for xi, yi in zip(X, y):
    r, c = np.argwhere(xi[0] == 1)[0]    # my head: row = y, col = x
    dx, dy = D[yi]
    nr, nc = r + dy, c + dx              # where the labeled move lands
    if not (0 <= nr < 11 and 0 <= nc < 11):
        off += 1                         # labeled move walks off the board
    elif xi[1, nr, nc] == 1 or xi[3, nr, nc] == 1:
        bad += 1                         # labeled move walks into a body
print("moves off board:", off / len(y))
print("moves into a body:", bad / len(y))