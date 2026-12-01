import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); np.random.seed(0)

X = torch.tensor(np.load("data/X.npy")); y = torch.tensor(np.load("data/y.npy"))
g = np.load("data/g.npy")
ug = np.unique(g)
val = torch.tensor(np.isin(g, ug[:max(1, len(ug) // 5)]))
Xtr, ytr, Xva, yva = X[~val], y[~val], X[val], y[val]
print("X shape", tuple(X.shape), "| non-zero per channel:",
      [int((X[:, c] != 0).sum()) for c in range(9)])

class Blk(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.c1 = nn.Conv2d(c, c, 3, padding=1); s.b1 = nn.BatchNorm2d(c)
        s.c2 = nn.Conv2d(c, c, 3, padding=1); s.b2 = nn.BatchNorm2d(c)
    def forward(s, x):
        return F.relu(x + s.b2(s.c2(F.relu(s.b1(s.c1(x))))))

class Net(nn.Module):
    def __init__(s, c=32, blocks=3):
        super().__init__()
        s.stem = nn.Sequential(nn.Conv2d(9, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU())
        s.blocks = nn.Sequential(*[Blk(c) for _ in range(blocks)])
        s.head = nn.Sequential(nn.Conv2d(c, 4, 1), nn.ReLU(), nn.Flatten(), nn.Linear(4 * 121, 4))
    def forward(s, x):
        return s.head(s.blocks(s.stem(x)))

def acc(m, Xs, ys):
    m.eval()
    with torch.no_grad():
        return (m(Xs).argmax(1) == ys).float().mean().item()

def run(name, Xt, yt, epochs):
    m = Net(); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(yt))
        for i in range(0, len(perm), 128):
            idx = perm[i:i + 128]
            loss = F.cross_entropy(m(Xt[idx]), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"{name} ep{ep+1:2d}  loss {loss.item():.3f}  "
              f"train acc {acc(m, Xt[:3000], yt[:3000]):.3f}  val acc {acc(m, Xva, yva):.3f}")

run("tiny-overfit", Xtr[:512], ytr[:512], 40)   # can it memorize 512 examples?
run("full-no-aug", Xtr, ytr, 8)                 # does it learn the real data?