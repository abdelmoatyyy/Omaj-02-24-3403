"""Train one model on one fold and save its predictions. Started by src/train.py, one process per GPU.

Usage: python train_worker.py CONFIG.json FOLD OUTPUT.npz
"""
import sys, json, math
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup, set_seed

cfg, fold, out_path = json.load(open(sys.argv[1])), int(sys.argv[2]), sys.argv[3]
OUT, DEVICE = cfg["work_dir"], "cuda" if torch.cuda.is_available() else "cpu"
train, dev, pairs = (pd.read_pickle(f"{OUT}/{n}.pkl") for n in ("train", "dev", "pairs"))
test = pd.read_pickle(f"{OUT}/test.pkl") if cfg["has_test"] else None
val, P = train[train.fold == fold], pairs[pairs.fold != fold].reset_index(drop=True)
if cfg["quick"]: P = P.sample(300, random_state=0).reset_index(drop=True)
REV = [0, 2, 1, 3]                                           # label of the reversed pair
LANGS = cfg.get("langs", ["en", "es", "eu"])                                         # training languages (variant: English only)
TWO_WAY = cfg.get("both_directions", True)                             # variant: no reversed copy of each pair
SAME, CROSS = [(l, l) for l in LANGS], [(a, b) for a in LANGS for b in LANGS if a != b]
set_seed(cfg["seed"])

# ---- model ----
tok = AutoTokenizer.from_pretrained(cfg["model"])
model = AutoModelForSequenceClassification.from_pretrained(cfg["model"], num_labels=4, ignore_mismatched_sizes=True).float().to(DEVICE)
params = {n: p for n, p in model.named_parameters() if p.requires_grad}
is_head = lambda n: n.startswith(("classifier", "pooler"))  # new classification head: 10x learning rate
opt = torch.optim.AdamW([{"params": [p for n, p in params.items() if not is_head(n)], "lr": cfg["lr"]},
                         {"params": [p for n, p in params.items() if is_head(n)], "lr": 10*cfg["lr"]}], weight_decay=0.01, eps=1e-6)
steps = cfg["epochs"]*math.ceil(len(P)*cfg["views"]/cfg["bs"])
sched = get_linear_schedule_with_warmup(opt, int(0.1*steps), steps)
amp = cfg["fp16"] and DEVICE == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=amp)

# ---- helpers ----
def logits(a, b):
    x = tok(list(a), list(b), padding=True, truncation=True, max_length=cfg["max_len"], return_tensors="pt").to(DEVICE)
    with torch.autocast(DEVICE, dtype=torch.float16, enabled=amp):
        return model(**x).logits.float()

@torch.no_grad()
def predict(d):
    # log-probabilities in the given order (fw) and in the swapped order, mapped back (bw)
    model.eval(); bs = 256
    fw, bw = list(zip(d.text1, d.text2)), list(zip(d.text2, d.text1))
    uniq = sorted(set(fw + bw), key=lambda s: (len(s[0]) + len(s[1]), s)); at = {u: i for i, u in enumerate(uniq)}
    lp = torch.cat([F.log_softmax(logits(*zip(*uniq[i:i+bs])), -1).cpu() for i in range(0, len(uniq), bs)]).numpy()
    assert np.isfinite(lp).all(), "non-finite predictions"
    return lp[[at[u] for u in fw]], lp[[at[u] for u in bw]][:, REV]

def weighted_f1(y, p):
    M = np.bincount(y*4 + p, minlength=16).reshape(4, 4); n = M.sum(1)
    return float((2*np.diag(M)/np.maximum(M.sum(0) + n, 1)*n).sum()/n.sum())

def epoch_views(ep):
    # every pair rotates through its language versions: half same-language, half cross-language
    r, h, out = np.random.default_rng(cfg["seed"]), cfg["views"]//2, []
    if len(LANGS) == 1:                                      # one language: each pair once per epoch
        out = [(i, LANGS[0], LANGS[0]) for i in range(len(P))]
        np.random.default_rng(cfg["seed"]*1000 + ep).shuffle(out)
        return out
    for i in range(len(P)):
        s, c = r.permutation(3), r.permutation(6)
        out += [(i, *SAME[s[(ep*h + k) % 3]]) for k in range(h)] + [(i, *CROSS[c[(ep*h + k) % 6]]) for k in range(h)]
    np.random.default_rng(cfg["seed"]*1000 + ep).shuffle(out)
    return out

# ---- training ----
weight = torch.tensor([1, 1, 1, cfg["negw"]], device=DEVICE); rev = torch.tensor(REV, device=DEVICE)
best, hist = -1, []
for ep in range(cfg["epochs"]):
    model.train(); views, total = epoch_views(ep), 0
    for s in range(0, len(views), cfg["bs"]):
        batch = views[s:s+cfg["bs"]]; n = len(batch)
        a, b = [P[f"a_{l}"][i] for i, l, _ in batch], [P[f"b_{l}"][i] for i, _, l in batch]
        y = torch.tensor([P.y[i] for i, _, _ in batch], device=DEVICE)
        if TWO_WAY:
            z = logits(a + b, b + a)                         # both directions of every pair
            loss = F.cross_entropy(z[:n], y, weight=weight) + F.cross_entropy(z[n:], rev[y], weight=weight)
        else:
            loss = F.cross_entropy(logits(a, b), y, weight=weight)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0)
        scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
        total += loss.item()*n
    fw, bw = predict(val); p = (fw + bw).argmax(1)
    f1 = [weighted_f1(val.y.values[m], p[m]) for m in ((val.track == t).values for t in (1, 2, 3, 4))]
    hist.append({"epoch": ep, "loss": total/len(views), "mean_wf1": float(np.mean(f1))}); print(hist[-1], flush=True)
    if hist[-1]["mean_wf1"] > best:
        best, best_ep, val_out = hist[-1]["mean_wf1"], ep, (fw, bw)
        state = {n: q.detach().cpu().clone() for n, q in params.items()}
    elif ep - best_ep >= cfg["patience"]: break

# ---- predictions of the best epoch ----
with torch.no_grad():
    for n, q in params.items(): q.copy_(state[n].to(q.device))
ids = lambda d: np.array([f"{t}|{i}" for t, i in zip(d.track, d.instance_id)], dtype=np.str_)
out = {"val_fw": val_out[0], "val_bw": val_out[1], "val_ids": ids(val)}
out["dev_fw"], out["dev_bw"] = predict(dev)
if test is not None: out["test_fw"], out["test_bw"] = predict(test); out["test_ids"] = ids(test)
np.savez_compressed(out_path, hist_json=json.dumps(hist), best_epoch=best_ep, config_json=json.dumps(cfg), **out)
