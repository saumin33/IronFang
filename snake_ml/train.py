import os
import numpy as np
import torch
import torch.nn as nn, torch.nn.functional as F

torch.manual_seed(0)
np.random.seed(0)

device  = "cuda" if torch.cuda.is_available() else "cpu"

#STEP !: LOAD THE DATASET
X = np.load("data/X.npy")
y = np.load("data/y.npy")
g = np.load("data/g.npy")

#STEP 2 : SPLIT THE DATSET INTO TTRAINING AND VALIDATING DATASET, BY GAME

games = np.unique(g)
np.random.shuffle(games)
n_val = max(1, int(len(games) * 0.2))
val_games = games[:n_val]
is_val = np.array([gi in val_games for gi in g])

Xtr, ytr = torch.tensor(X[~is_val], dtype=torch.float32, device=device), torch.tensor(y[~is_val], dtype=torch.int64, device=device)
Xva, yva = torch.tensor(X[is_val], dtype=torch.float32, device=device), torch.tensor(y[is_val], dtype=torch.int64, device=device)
print(f"train : {len(ytr)} examples, validation: {len(yva)} examples"
      f"({len(games)-n_val} / {n_val} games validation)")

if os.path.exists("data/Xd.npy"):
    REPEAT = 15     # give your own-game DAgger examples enough weight alongside the base data
    Xd = torch.tensor(np.load("data/Xd.npy"), dtype=torch.float32, device=device)
    yd = torch.tensor(np.load("data/yd.npy"), dtype=torch.int64, device=device)
    Xtr = torch.cat([Xtr] + [Xd] * REPEAT)
    ytr = torch.cat([ytr] + [yd] * REPEAT)
    print("added DAgger examples:", len(yd), "x", REPEAT)

#STEP 3: DATA AUGMENTATION
# ROTATING AND MIRRORING THE BATTLESNAKE BOARD IS STILL A VALID BOARD, AND THE CORRESPONDING MOVE LABELS CAN BE ADJUSTED ACCORDINGLY.
# THIS GIVES 8X MORE EXAMPLES FOR TRAINING, AND ALSO MAKES THE MODEL INVARIANT TO ROTATION AND MIRRORING.
VEC = {0: (0, 1), 1: (0, -1), 2: (-1, 0), 3: (1, 0)}  # up, down, left, right
LAB = {v:k for k,v in VEC.items()}  # delta -> move label

def make_sym(flip_x, flip_y, transpose):
    perm = []
    for lab in range(4):
        dx, dy = VEC[lab]
        if flip_x: dx = -dx
        if flip_y: dy = -dy
        if transpose: dx, dy = dy, dx
        perm.append(LAB[(dx, dy)])
    return torch.tensor(perm)

SYMS = [(fx,fy,t) for fx in (0, 1) for fy in (0, 1) for t in (0, 1)]
PERMS = [make_sym(fx, fy, t) for fx, fy, t in SYMS]
print(PERMS[0], PERMS[5])

def augment(xb, yb):
     """appply one random symmetry to a whole batch of (boards and labels )
     board tensor layout is (batch, channel, row = y, col = x)"""
     k = np.random.randint(8) # pick any of the 8 symmetries
     fx, fy, t = SYMS[k]
     if fx: xb = torch.flip(xb, dims=[3])  # flip x = flip cols
     if fy: xb = torch.flip(xb, dims=[2])  # flip y = flip rows
     if t: xb = xb.transpose(2, 3)         # transpose = swap rows and cols
     return xb.contiguous(), PERMS[k].to(yb.device)[yb]  # apply the label permutation to the whole batch

D = [(0, 1), (0, -1), (-1, 0), (1, 0)]   # true directions: up, down, left, right
xs, ys = Xtr[:3000], ytr[:3000]
for _ in range(8):
    xa, ya = augment(xs, ys)
    off = 0
    for xi, yi in zip(xa.cpu().numpy(), ya.cpu().numpy()):
        r, c = np.argwhere(xi[0] == 1)[0]    # head position after augmenting
        dx, dy = D[yi]
        if not (0 <= r + dy < 11 and 0 <= c + dx < 11):
            off += 1                         # label walks off the board
    print("off-board after augment:", off / len(ys))

#STEP: 4  THE MODEL USING NUERAL NETWORK
class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1); self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1); self.b2 = nn.BatchNorm2d(c)
    def forward(self, x):
        return F.relu(x + self.b2(self.c2(F.relu(self.b1(self.c1(x))))))

class PolicyNet(nn.Module):
    def __init__(self, in_ch=9, c=32, blocks=3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_ch, c, 3, padding=1),
                                  nn.BatchNorm2d(c), nn.ReLU())
        self.blocks = nn.Sequential(*[Block(c) for _ in range(blocks)])
        self.head = nn.Sequential(nn.Conv2d(c, 4, 1), nn.ReLU(), nn.Flatten(),
                                  nn.Linear(4 * 11 * 11, 4))
    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))

model = PolicyNet().to(device)

# ---------------------------------------------------------------------
# STEP 5: TRAINING SETTINGS
# ---------------------------------------------------------------------
EPOCHS, BS = 30, 256   # EPOCHS = passes through the data; BS = examples per batch
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

def evaluate():
    """Test the model on the held-out validation games.
    Returns (loss, accuracy). Accuracy = how often its top pick matches
    the winner's move."""
    model.eval()
    with torch.no_grad():
        logits = model(Xva)
        loss = F.cross_entropy(logits, yva).item()
        acc = (logits.argmax(1) == yva).float().mean().item()
    return loss, acc

# ---------------------------------------------------------------------
# STEP 6: THE TRAINING LOOP
# ---------------------------------------------------------------------
best_acc = 0.0
for ep in range(EPOCHS):
    model.train()
    perm = torch.randperm(len(ytr))
    total = 0.0
    for i in range(0, len(perm), BS):
        idx = perm[i:i + BS]
        xb, yb = augment(Xtr[idx].to(device), ytr[idx].to(device))
        loss = F.cross_entropy(model(xb), yb, label_smoothing=0.05)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(idx)
    sched.step()

    vl, va = evaluate()
    print(f"epoch {ep+1:2d}  train loss {total/len(ytr):.3f}  "
          f"val loss {vl:.3f}  val acc {va:.3f}")

    if va > best_acc:
        best_acc = va
        torch.save(model.state_dict(), "models/policy.pt")

print("best val acc:", best_acc, "(saved to models/policy.pt)")