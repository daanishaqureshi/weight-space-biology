# Head surgery on ESM2 per PREREG-N5, on CPU. Prints and appends one row per arm. Lesion = zero the head's slice of query and key weights.
import json, os, numpy as np, torch, time
from transformers import AutoTokenizer, EsmForMaskedLM
class LR:
    # logistic refit on the 660 map features, L2 like ESM's contact head fit, gradient descent only on this probe and never on the model
    def fit(self, X, y):
        X = torch.tensor(X, dtype=torch.float32); y = torch.tensor(y, dtype=torch.float32); self.mu, self.sd = X.mean(0), X.std(0).clamp_min(1e-6); Z = (X - self.mu) / self.sd; self.w = torch.zeros(Z.shape[1], requires_grad=True); self.b = torch.zeros(1, requires_grad=True); o = torch.optim.LBFGS([self.w, self.b], max_iter=200)
        def cl():
            o.zero_grad(); l = torch.nn.functional.binary_cross_entropy_with_logits(Z @ self.w + self.b, y) + 1e-3 * (self.w ** 2).sum(); l.backward(); return l
        with torch.enable_grad(): o.step(cl)
        return self
    def score(self, A):
        Z = (torch.tensor(A, dtype=torch.float32) - self.mu) / self.sd; return (Z @ self.w.detach() + self.b.detach()).numpy()
H = os.path.expanduser("~/wsp/esm"); torch.set_num_threads(int(os.environ.get("TH", 6))); snap = "/dev/shm/wsp_esm"; tok = AutoTokenizer.from_pretrained(snap); m = EsmForMaskedLM.from_pretrained(snap, attn_implementation="eager").eval()
C = json.load(open(f"{H}/chains.json")); fit, test = C[:30], C[30:60]; L, N = len(m.esm.encoder.layer), m.config.num_attention_heads; D = m.config.hidden_size // N
base = {k: v.clone() for k, v in m.state_dict().items() if "attention.self" in k}
rg = m.esm.contact_head.regression.weight.detach().numpy()[0]; print("regression", rg.shape, L, N, flush=True); imp = np.abs(rg).reshape(L, N)
rank = [tuple(x) for x in np.array(np.unravel_index(np.argsort(-imp.ravel()), imp.shape)).T]; rng = np.random.default_rng(20261104)
def lesion(hs):
    sd = m.state_dict()
    for k, v in base.items(): sd[k].copy_(v)
    for l, h in hs:
        s = m.esm.encoder.layer[l].attention.self
        for w in (s.query.weight, s.key.weight): w.data[h * D:(h + 1) * D] = 0
masks = {c["id"]: np.random.default_rng(abs(hash(c["id"])) % 2**32 if False else sum(map(ord, c["id"]))).random(len(c["seq"])) < 0.15 for c in C[:60]}
@torch.no_grad()
def run(c):
    x = tok(c["seq"], return_tensors="pt"); o = m(**x, output_attentions=True); att = torch.stack(o.attentions, 1)[0]; att = att[:, :, 1:-1, 1:-1]   # layers, heads, n, n after dropping specials
    a = att + att.transpose(-1, -2); a1 = a.sum(1, keepdim=False) if False else a
    # APC as in ESM's contact head
    f = a.reshape(L * N, *a.shape[2:]); s1 = f.sum(-1, keepdim=True); s2 = f.sum(-2, keepdim=True); s12 = f.sum((-1, -2), keepdim=True); apc = f - s1 * s2 / s12.clamp_min(1e-9); n = apc.shape[-1]
    frozen = torch.sigmoid((apc.permute(1, 2, 0) @ m.esm.contact_head.regression.weight[0]) + m.esm.contact_head.regression.bias)
    ids = x.input_ids.clone(); mk = torch.tensor(masks[c["id"]]); ids[0, 1:-1][mk] = tok.mask_token_id; lg = m(input_ids=ids, attention_mask=x.attention_mask).logits[0, 1:-1]; ok = (lg[mk].argmax(-1) == x.input_ids[0, 1:-1][mk]).float()
    return frozen.numpy(), apc.permute(1, 2, 0).numpy(), float(ok.sum()), int(mk.sum())
def truth(c):
    n = len(c["seq"]); T = np.zeros((n, n), bool); 
    for i, j in c["contacts"]: T[i, j] = T[j, i] = True
    return T
def prec(P, T):
    n = len(P); iu = np.triu_indices(n, 24); o = np.argsort(-P[iu])[: n // 5]; return float(T[iu][o].mean()) if len(o) else np.nan
def arm(name, hs):
    t0 = time.time(); lesion(hs); Xf, yf = [], []; g = np.random.default_rng(1)
    for c in fit:
        _, a, _, _ = run(c); T = truth(c); iu = np.triu_indices(len(c["seq"]), 6); i = g.permutation(len(iu[0]))[:400]; Xf.append(a[iu][i]); yf.append(T[iu][i])
    lr = LR().fit(np.concatenate(Xf), np.concatenate(yf)); pf, pr, ok, tot = [], [], 0, 0
    for c in test:
        P, a, k, n = run(c); T = truth(c); pf.append(prec(P, T)); ok += k; tot += n; pr.append(prec(lr.score(a), T))
    r = {"arm": name, "k": len(hs), "frozen": float(np.nanmean(pf)), "refit": float(np.nanmean(pr)), "recovery": ok / tot, "s": round(time.time() - t0)}; open(f"{H}/n5.jsonl", "a").write(json.dumps(r) + "\n"); print(r, flush=True)
arm("base", [])
for k in (20, 66, 132, 330):
    arm(f"top{k}", rank[:k])
    for d in range(5):
        idx = rng.choice(L * N, k, replace=False); arm(f"rand{k}_{d}", [(int(i) // N, int(i) % N) for i in idx])
print("N5_DONE")
