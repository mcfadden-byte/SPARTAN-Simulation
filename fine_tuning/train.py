"""LoRA fine-tuning of the coverage question: one yes / no token per question, no worked examples.
Run with torchrun, one process per GPU (see README.md). The base weights stay frozen; only the adapters are saved, in OUT/best.pt
(lowest log loss on held-out settings) and OUT/last.pt. Needs MODEL_DIR (the model's folder) and CHAT_TEMPLATE (a .jinja file)."""
import argparse, json, math, os, random, time
import torch, torch.nn as nn, torch.nn.functional as F, torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers.models.nemotron_h.modeling_nemotron_h as H
from common import system_prompt, load, pick, auc
ap = argparse.ArgumentParser()
for k, v in dict(data="questions", out="adapter", n=40000, val=1200, bs=8, lr=1e-4, r=16, alpha=32, every=200, minutes=45.0).items(): ap.add_argument("--" + k, type=type(v), default=v)
a = ap.parse_args()
dist.init_process_group("nccl"); rank, world = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.environ["LOCAL_RANK"])); dev = torch.device("cuda"); torch.manual_seed(0)
say = lambda *x: rank == 0 and print(*x, flush=True)

def scan(x, dt, A, B, C, chunk_size, D=None, dt_bias=None, dt_softplus=False, dt_limit=(0.0, float("inf")), **kw):
    """transformers' mamba2_chunk_scan with the large products contracted directly (same result, much less memory)."""
    bs, L0, nh, hd = x.shape
    dt = dt + dt_bias.to(dt.dtype); dt = F.softplus(dt)      # vLLM, which serves the model, sets no limits here; transformers would clamp at time_step_min
    x = x.float(); g = nh // B.shape[2]
    B, C = (t.float().repeat_interleave(g, dim=2, output_size=nh) for t in (B, C))
    pad = (chunk_size - L0 % chunk_size) % chunk_size
    res = D[..., None] * H.pad_tensor_by_size(x, pad)
    x = x * dt[..., None].float(); A = A.to(x.dtype) * dt.float()
    x, A, B, C = [H.reshape_into_chunks(t, pad, chunk_size) for t in (x, A, B, C)]
    A = A.permute(0, 3, 1, 2); Ac = torch.cumsum(A, -1)
    M = torch.einsum("bcihn,bcjhn->bcijh", C, B) * torch.exp(H.segment_sum(A)).permute(0, 2, 3, 4, 1)
    y = torch.einsum("bcijh,bcjhd->bcihd", M, x)
    decay = torch.exp(Ac[..., -1:] - Ac).permute(0, 2, 3, 1)
    s = torch.einsum("bcjhn,bcjhd->bchdn", B * decay[..., None], x)
    s = torch.cat([torch.zeros_like(s[:, :1]), s], 1)
    dc = torch.exp(H.segment_sum(F.pad(Ac[..., -1], (1, 0)))).transpose(1, 3)
    s = torch.einsum("bjih,bjhdn->bihdn", dc, s)[:, :-1]
    y = y + torch.einsum("bcihn,bchdn->bcihd", C, s) * torch.exp(Ac).permute(0, 2, 3, 1)[..., None]
    return (y.reshape(bs, -1, nh, hd) + res)[:, :L0]

if rank == 0:      # the rewritten scan must agree with the original
    torch.manual_seed(1); b, L, nh, hd, ng, ns = 2, 300, 8, 16, 2, 32
    t = dict(x=torch.randn(b, L, nh, hd, device=dev), dt=torch.randn(b, L, nh, device=dev) - 4, A=-torch.rand(nh, device=dev) * 8, B=torch.randn(b, L, ng, ns, device=dev), C=torch.randn(b, L, ng, ns, device=dev))
    kw = dict(chunk_size=128, D=torch.randn(nh, device=dev), dt_bias=torch.randn(nh, device=dev), dt_softplus=True)
    e = (scan(*t.values(), **kw) - H.mamba2_chunk_scan(*t.values(), **kw)).abs().max().item(); print("scan check, largest difference", e, flush=True); assert e < 1e-2

path = os.environ["MODEL_DIR"]; t0 = time.time()
tok = AutoTokenizer.from_pretrained(path); tok.chat_template = open(os.environ["CHAT_TEMPLATE"]).read()
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
H.mamba2_chunk_scan = scan
for p in model.parameters(): p.requires_grad_(False)
class LoRA(nn.Module):
    def __init__(self, base):
        super().__init__(); self.base = base
        self.A = nn.Parameter(torch.empty(a.r, base.in_features, device=dev)); self.B = nn.Parameter(torch.zeros(base.out_features, a.r, device=dev))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
    weight = property(lambda s: s.base.weight); bias = property(lambda s: s.base.bias)
    def forward(self, x): return self.base(x) + ((x.float() @ self.A.T) @ self.B.T * (a.alpha / a.r)).to(x.dtype)
torch.manual_seed(0); lora = {}
for name, m in list(model.named_modules()):
    if isinstance(m, nn.Linear) and name.split(".")[-1] in ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj", "up_proj", "down_proj"):
        parent, leaf = name.rsplit(".", 1); lora[name] = LoRA(m); setattr(model.get_submodule(parent), leaf, lora[name])
params = [p for l in lora.values() for p in (l.A, l.B)]
for p in params: dist.broadcast(p.data, 0)
say(f"loaded in {time.time()-t0:.0f}s, {len(lora)} layers adapted, {sum(p.numel() for p in params)/1e6:.1f}M trainable, {torch.cuda.memory_allocated()/1e9:.0f} GB")
body = getattr(model, model.base_model_prefix)
ids = {w: tok.encode(w, add_special_tokens=False) for w in ("yes", "no")}; assert all(len(v) == 1 for v in ids.values()), ids
Y, NO = ids["yes"][0], ids["no"][0]
def enc(r):
    s = tok.apply_chat_template([{"role": "system", "content": system_prompt(r)}, {"role": "user", "content": r["case"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False, thinking=False)
    return tok.encode(s, add_special_tokens=False)
def logits(rows):
    e = [enc(r) for r in rows]; L = max(map(len, e)); x = torch.full((len(e), L), tok.pad_token_id or 0, device=dev)
    for i, v in enumerate(e): x[i, :len(v)] = torch.tensor(v, device=dev)
    h = body(input_ids=x, use_cache=False).last_hidden_state      # padding is on the right, so it cannot affect earlier tokens
    return model.lm_head(h[torch.arange(len(e), device=dev), torch.tensor([len(v) - 1 for v in e], device=dev)]).float()
train = pick(load(a.data, "train"), a.n, 1)
val = pick(load(a.data, "held_out"), a.val, 3)
say("train", len(train), "covered", round(sum(r["answer"] for r in train) / len(train), 3), "val", len(val), "tokens in one question", len(enc(train[0]))); say(repr(tok.decode(enc(val[0]))[-420:]))
@torch.no_grad()
def evaluate():
    model.eval(); mine = sorted(range(rank, len(val), world), key=lambda i: len(val[i]["case"])); got = torch.zeros(len(val), device=dev)
    for k in range(0, len(mine), 2 * a.bs):
        b = mine[k:k + 2 * a.bs]; l = logits([val[i] for i in b]); got[b] = torch.sigmoid(l[:, Y] - l[:, NO])
    dist.all_reduce(got); y = [r["answer"] for r in val]; p = got.tolist(); model.train()
    return auc(p, y), -sum(math.log(max(q if t else 1 - q, 1e-6)) for q, t in zip(p, y)) / len(y), p
def save(tag):
    if rank == 0:
        os.makedirs(f"{a.out}", exist_ok=True)
        torch.save({"r": a.r, "alpha": a.alpha, "lora": {k: (l.A.data.cpu(), l.B.data.cpu()) for k, l in lora.items()}}, f"{a.out}/{tag}.pt")
model.train(); model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.config.use_cache = False
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
rng = random.Random(5); chunk = a.bs * world * 8; order = list(range(len(train))); rng.shuffle(order); steps = []
for i in range(0, len(order) - chunk + 1, chunk):       # similar lengths together
    c = sorted(order[i:i + chunk], key=lambda j: len(train[j]["case"])); g = [c[k:k + a.bs * world] for k in range(0, chunk, a.bs * world)]; rng.shuffle(g); steps += g
best, t0, run = None, time.time(), []
A0, L0, _ = evaluate(); say(f"before training: AUC {A0:.3f} log loss {L0:.3f} ({time.time()-t0:.0f}s)"); t0 = time.time(); total = len(steps); s = 0
while s < total:
    frac = max(s / total, (time.time() - t0) / 60 / a.minutes); f = torch.tensor([frac], device=dev); dist.broadcast(f, 0); frac = f.item()
    if frac >= 1: break
    for g in opt.param_groups: g["lr"] = a.lr * min(1, (s + 1) / 30) * 0.5 * (1 + math.cos(math.pi * frac))
    b = [train[j] for j in steps[s][rank::world]]; y = torch.tensor([Y if r["answer"] else NO for r in b], device=dev)
    loss = F.cross_entropy(logits(b), y); loss.backward()
    for p in params: dist.all_reduce(p.grad); p.grad /= world
    gn = torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True); run.append(loss.item()); s += 1
    if s in (1, 5, 20) or s % 50 == 0: say(f"step {s}/{total} loss {sum(run[-50:])/len(run[-50:]):.3f} grad {gn:.2f} {(time.time()-t0)/s:.2f}s/step peak {torch.cuda.max_memory_allocated()/1e9:.0f} GB")
    if s % a.every == 0 or s == total:
        A1, L1, p = evaluate(); say(f"== step {s}: AUC {A1:.3f} log loss {L1:.3f}")
        if best is None or L1 < best: best = L1; save("best"); rank == 0 and json.dump({"step": s, "auc": A1, "logloss": L1, "p": p}, open(f"{a.out}/best.json", "w"))
save("last"); A1, L1, p = evaluate(); say(f"final step {s}: AUC {A1:.3f} log loss {L1:.3f}; best log loss {best}")
dist.destroy_process_group()
