import sys
from itertools import accumulate as _accumulate
from model import *
from utils_torch import progress_bar

assert torch.cuda.is_available()

N_CORES = 6
BATCH_SIZE = 12
model_num = int(sys.argv[1])
AUX_W = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
SPLICE_W = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
INIT = sys.argv[5] if len(sys.argv) > 5 else None
DAMP = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0
N_AUX = 8
torch.backends.cudnn.benchmark = True

ds = H5Dataset(sys.argv[2], 12)
val = round(0.1 * len(ds))
train = len(ds) - val
train_ds, val_ds = data.random_split(ds, (train, val))

train_dl = data.DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=N_CORES, pin_memory=True)
val_dl = data.DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=N_CORES, pin_memory=True)

print("dataset loaded | aux_w=%g splice_w=%g init=%s" % (AUX_W, SPLICE_W, INIT), flush=True)

model = Pangolin(L, W, AR, 4, N_AUX)
if INIT:
    model.load_state_dict(torch.load(INIT, map_location='cpu'), strict=True)
    print("warm-started from %s" % INIT, flush=True)
model.cuda()

def crossent(y_pred, y_true):
    return - torch.mean(y_true[:, 0, :]*torch.log(y_pred[:, 0, :]+1e-10)
                      + y_true[:, 1, :]*torch.log(y_pred[:, 1, :]+1e-10))

bce = nn.BCELoss()

def splice_loss(y_pred, y_true):
    y_pred = torch.split(y_pred, [2,1,2,1,2,1,2,1], dim=1)
    y_true = torch.split(y_true, [2,1,2,1,2,1,2,1], dim=1)
    loss_cat = crossent(y_pred[0], y_true[0]) + crossent(y_pred[2], y_true[2]) + crossent(y_pred[4], y_true[4]) + crossent(y_pred[6], y_true[6])
    loss_cont = (bce(y_pred[1][y_true[1]>=0], y_true[1][y_true[1]>=0]) + bce(y_pred[3][y_true[3]>=0], y_true[3][y_true[3]>=0]) +
                 bce(y_pred[5][y_true[5]>=0], y_true[5][y_true[5]>=0]) + bce(y_pred[7][y_true[7]>=0], y_true[7][y_true[7]>=0]))
    return loss_cat + loss_cont

def step(inputs, targets):
    seq = inputs[:, :4, :]
    struct = inputs[:, 4:, 5000:10000]
    out, aux = model(seq)
    ls = splice_loss(out, targets)
    la = bce(aux.clamp(1e-6, 1-1e-6), struct.clamp(0, 1))
    return SPLICE_W * ls + AUX_W * la, ls, la

def run(dl, train_mode):
    model.train() if train_mode else model.eval()
    tot = tot_s = tot_a = 0.0
    for i, (inputs, targets) in enumerate(dl):
        inputs, targets = inputs.cuda(), targets.cuda()
        if train_mode:
            loss, ls, la = step(inputs, targets)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            scheduler.step(epoch + i / iters)
        else:
            with torch.no_grad():
                loss, ls, la = step(inputs, targets)
        tot += float(loss); tot_s += float(ls); tot_a += float(la)
        progress_bar(i, len(dl), 'L %.5f  splice %.5f  aux %.5f' % (tot/(i+1), tot_s/(i+1), tot_a/(i+1)))
    return tot/(i+1), tot_s/(i+1), tot_a/(i+1)

def is_early(n):
    if n.startswith("conv1") or n.startswith("skip"): return True
    if n.startswith("resblocks"): return int(n.split(".")[1]) < 8
    return False

early = [p for n, p in model.named_parameters() if is_early(n)]
late  = [p for n, p in model.named_parameters() if not is_early(n)]
print("early (stem+res0-7): %d tensors lr x%g | late: %d tensors" % (len(early), DAMP, len(late)), flush=True)
optimizer = torch.optim.AdamW([{"params": early, "lr": 5e-4 * DAMP},
                               {"params": late,  "lr": 5e-4}], lr=5e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, 2, 2)
iters = len(train_dl)
flog = open("log.%s.txt" % model_num, 'w')

for epoch in range(0, 14):
    print('\nEpoch: %d' % epoch, flush=True)
    tr = run(train_dl, True)
    te = run(val_dl, False)
    print(epoch, tr[0], te[0], tr[1], te[1], tr[2], te[2], file=flog, flush=True)
    torch.save(model.state_dict(), "models/model.%s.%s" % (model_num, epoch))
