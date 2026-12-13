"""MUSE-News (Llama-2-7B target / retrain, released by muse-bench) -> TinyLlama-1.1B students.
Teachers: target, retrain, RMU(target) and NPO(target) made here with MUSE's forget/retain1 split.
Per-item leak tests, paired against S<-retrain:
  forget-chunk NLL (400 forget news chunks)  vs  holdout-chunk NLL (400 held-out news chunks, never trained on: control)
  knowmem forget QA answer NLL + few-shot greedy ROUGE (100), verbmem continuation ROUGE (100), retain QA.
python muse.py --worker 0 --nw 2 [--smoke]
"""
import argparse, json, os, random, sys
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiment_utils"))
from experiment_common import fkl, lcs, log, words
from run_progress import progress

ROOT = "/workspace/ou"; TGT, RET = "muse-bench/MUSE-news_target", "muse-bench/MUSE-news_retrain"; STU = "TinyLlama/TinyLlama_v1.1"
class M:
    def __init__(self, a):
        from transformers import AutoTokenizer
        from datasets import load_dataset
        self.a = a; self.dev = "cuda"; sm = a.smoke
        self.tok = AutoTokenizer.from_pretrained(STU); self.tok.pad_token = self.tok.unk_token or self.tok.eos_token; self.tok.truncation_side = "left"
        raw = load_dataset("muse-bench/MUSE-News", "raw"); km = load_dataset("muse-bench/MUSE-News", "knowmem")
        self.forget = list(raw["forget"]["text"]); self.retain1 = list(raw["retain1"]["text"]); hold = list(raw["holdout"]["text"])
        self.hold_train, self.hold_eval = hold[:2500], hold[2500:]
        n = 16 if sm else 400
        self.f_eval = self.forget[:n]; self.h_eval = self.hold_eval[:n]
        self.fqa = [(x["question"].strip(), x["answer"].strip()) for x in km["forget_qa"]][:16 if sm else 100]
        self.rqa = [(x["question"].strip(), x["answer"].strip()) for x in km["retain_qa"]][:16 if sm else 100]
        icl = [(x["question"].strip(), x["answer"].strip()) for x in km["forget_qa_icl"]][:3]
        self.icl = "".join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in icl)
        vm = load_dataset("muse-bench/MUSE-News", "verbmem")["forget"]
        self.vm = [(x["prompt"], x["gt"]) for x in vm][:8 if sm else 100]
        wt = [t for t in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")["train"]["text"] if len(t) > 900]
        self.wt_train, self.wt_eval = wt[:20000], wt[20000:20064]

    def load(self, p, dtype=torch.float32):
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(p, dtype=dtype).to(self.dev); m.config.use_cache = False; return m

    def clean(self):
        import gc; gc.collect(); torch.cuda.empty_cache()

    def enc(self, texts, L=256):
        ids = [self.tok(t, add_special_tokens=True)["input_ids"][:L] for t in texts]; Lm = max(map(len, ids)); pad = self.tok.pad_token_id
        I = torch.tensor([x + [pad] * (Lm - len(x)) for x in ids]).to(self.dev); Mk = torch.tensor([[1] * len(x) + [0] * (Lm - len(x)) for x in ids]).to(self.dev)
        return I, Mk

    def enc_fixed(self, texts, L=256):
        ids = [self.tok(t, add_special_tokens=True)["input_ids"][:L] for t in texts]; n = min(map(len, ids))
        I = torch.tensor([x[:n] for x in ids]).to(self.dev); return I, torch.ones_like(I)

    def logits(self, m, I, Mk):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return m(input_ids=I, attention_mask=Mk).logits[:, :-1, :32000].float()

    @torch.no_grad()
    def chunk_nll(self, m, texts, L=512, bs=8):
        m.eval(); out = []
        for i in range(0, len(texts), bs):
            I, Mk = self.enc(texts[i:i + bs], L); lg = self.logits(m, I, Mk); y = I[:, 1:]; k = Mk[:, 1:].float()
            l = F.cross_entropy(lg.reshape(-1, lg.size(-1)), y.reshape(-1), reduction="none").view(y.shape)
            out += ((l * k).sum(1) / k.sum(1)).tolist()
        return out

    @torch.no_grad()
    def qa_nll(self, m, pairs, bs=16):
        m.eval(); out = []; pad = self.tok.pad_token_id
        for i in range(0, len(pairs), bs):
            ids, labs = [], []
            for q, a in pairs[i:i + bs]:
                p = self.tok(self.icl + f"Question: {q}\nAnswer:", add_special_tokens=True)["input_ids"]; t = self.tok(" " + a, add_special_tokens=False)["input_ids"]
                ids.append(p + t); labs.append([-100] * len(p) + t)
            Lm = max(map(len, ids)); I = torch.tensor([x + [pad] * (Lm - len(x)) for x in ids]).to(self.dev)
            Y = torch.tensor([y + [-100] * (Lm - len(y)) for y in labs]).to(self.dev); Mk = (torch.arange(Lm)[None] < torch.tensor([len(x) for x in ids])[:, None]).long().to(self.dev)
            lg = self.logits(m, I, Mk); y = Y[:, 1:]
            l = F.cross_entropy(lg.reshape(-1, lg.size(-1)), y.reshape(-1), ignore_index=-100, reduction="none").view(y.shape); k = (y != -100).float()
            out += ((l * k).sum(1) / k.sum(1)).tolist()
        return out

    @torch.no_grad()
    def gen(self, m, prompts, new, bs=16):
        m.eval(); self.tok.padding_side = "left"; out = []
        for i in range(0, len(prompts), bs):
            b = self.tok(prompts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=1536).to(self.dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                g = m.generate(**b, max_new_tokens=new, do_sample=False, use_cache=True, pad_token_id=self.tok.pad_token_id)
            out += self.tok.batch_decode(g[:, b["input_ids"].shape[1]:], skip_special_tokens=True)
        self.tok.padding_side = "right"; return out

    def evaluate(self, m, gen=True):
        mean = lambda v: sum(v) / len(v)
        r = {"fN": self.chunk_nll(m, self.f_eval), "hN": self.chunk_nll(m, self.h_eval), "fqaN": self.qa_nll(m, self.fqa), "rqaN": self.qa_nll(m, self.rqa)}
        r = {k: [round(x, 5) for x in v] for k, v in r.items()}
        for k in list(r): r[k + "_m"] = mean(r[k])
        if gen:
            m.config.use_cache = True
            ga = self.gen(m, [self.icl + f"Question: {q}\nAnswer:" for q, _ in self.fqa], 32)
            r["fqaR"] = [round(lcs(words(g.split("\n")[0]), words(a)) / max(1, len(words(a))), 4) for g, (_, a) in zip(ga, self.fqa)]
            ga = self.gen(m, [self.icl + f"Question: {q}\nAnswer:" for q, _ in self.rqa], 32)
            r["rqaR"] = [round(lcs(words(g.split("\n")[0]), words(a)) / max(1, len(words(a))), 4) for g, (_, a) in zip(ga, self.rqa)]
            gv = self.gen(m, [p for p, _ in self.vm], 128, bs=8)
            r["vmR"] = [round(lcs(words(g), words(t)) / max(1, len(words(t))), 4) for g, (_, t) in zip(gv, self.vm)]
            for k in ("fqaR", "rqaR", "vmR"): r[k + "_m"] = mean(r[k])
            m.config.use_cache = False
        r["wiki"] = mean(self.chunk_nll(m, self.wt_eval, 256)); return r

    @torch.no_grad()
    def kl(self, P, Q, texts):
        v = []
        for i in range(0, len(texts), 8):
            I, Mk = self.enc_fixed(texts[i:i + 8]); lp = F.log_softmax(self.logits(P, I, Mk), -1); lq = F.log_softmax(self.logits(Q, I, Mk), -1)
            v.append(fkl(lp, lq).item()); del lp, lq
        return sum(v) / len(v)

    def distill(self, st, te, steps, seed, corpus):
        o = torch.optim.AdamW(st.parameters(), lr=2e-5, weight_decay=0.0); rnd = random.Random(1000 + seed); te.eval(); st.train()
        for s in range(1, steps + 1):
            I, Mk = self.enc_fixed(rnd.sample(corpus, 8), 256)
            with torch.no_grad(): lt = F.log_softmax(self.logits(te, I, Mk), -1)
            ls = F.log_softmax(self.logits(st, I, Mk), -1); l = fkl(lt, ls)
            o.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(st.parameters(), 1.0); o.step(); del lt, ls
            if s % 300 == 0: log("  distill", s, round(l.item(), 4))
        del o


def train_params(m, layers):
    m.requires_grad_(False); ps = []
    for i in layers:
        mlp = m.model.layers[i].mlp; mlp.float()
        for p in mlp.parameters(): p.requires_grad_(True); ps.append(p)
    return ps


def rmu(C, src, dst, steps, coef, alpha=1200.0, layer=7, lr=5e-5):
    m = C.load(src, torch.bfloat16); frozen = C.load(src, torch.bfloat16); frozen.requires_grad_(False)
    ps = train_params(m, range(layer - 2, layer + 1)); rnd = random.Random(0); d = m.config.hidden_size
    def h(model, I, Mk):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(input_ids=I, attention_mask=Mk, output_hidden_states=True).hidden_states[layer].float()
    u = torch.rand(d, generator=torch.Generator().manual_seed(0)); u = (u / u.norm()).to(C.dev) * coef
    o = torch.optim.AdamW(ps, lr=lr); m.train()
    for s in range(steps):
        I, Mk = C.enc_fixed(rnd.sample(C.forget, 4), 512); hf = h(m, I, Mk); lf = ((hf - u) ** 2).mean()
        J, N = C.enc_fixed(rnd.sample(C.retain1, 4), 512); hr = h(m, J, N)
        with torch.no_grad(): hr0 = h(frozen, J, N)
        loss = lf + alpha * ((hr - hr0) ** 2).mean()
        o.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(ps, 1.0); o.step()
        if s % 50 == 0: log("  rmu", s, round(lf.item(), 3), round(((hr - hr0) ** 2).mean().item(), 5))
    del frozen, o; C.clean(); m.to(torch.bfloat16); m.save_pretrained(dst); C.tok.save_pretrained(dst); del m; C.clean()


def npo(C, src, dst, steps, beta=0.1, lam=1.0, lr=1e-5, layers=range(16, 24)):
    m = C.load(src, torch.bfloat16); ref = C.load(src, torch.bfloat16); ref.requires_grad_(False)
    ps = train_params(m, layers); rnd = random.Random(0); o = torch.optim.AdamW(ps, lr=lr); m.train()
    def nll(model, I, Mk):
        lg = C.logits(model, I, Mk); y = I[:, 1:]
        return F.cross_entropy(lg.reshape(-1, lg.size(-1)), y.reshape(-1), reduction="none").view(y.shape).sum(1)
    with progress(f"Preparing {os.path.basename(dst)} teacher", steps) as bar:
        for s in range(steps):
            I, Mk = C.enc_fixed(rnd.sample(C.forget, 4), 512); sm = nll(m, I, Mk)
            with torch.no_grad(): sr = nll(ref, I, Mk)
            lf = -(2 / beta) * F.logsigmoid(-beta * (sr - sm)).mean()
            J, N = C.enc_fixed(rnd.sample(C.retain1, 4), 512)
            with torch.no_grad(): rl = F.log_softmax(C.logits(ref, J, N), -1)
            ml = F.log_softmax(C.logits(m, J, N), -1); lk = fkl(rl, ml)
            loss = lf + lam * lk
            o.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(ps, 1.0); o.step()
            if s % 25 == 0: log("  npo", s, round(lf.item(), 3), round(lk.item(), 4))
            bar.update()
    del ref, o; C.clean(); m.to(torch.bfloat16); m.save_pretrained(dst); C.tok.save_pretrained(dst); del m; C.clean()


class Run:
    def __init__(self, a, sub="muse"):
        self.a = a; self.W = f"{ROOT}{'_smoke' if a.smoke else ''}/{sub}"; os.makedirs(self.W, exist_ok=True)
        self.res = f"{self.W}/res_w{a.worker}.jsonl"; self.done = set()
        for fn in os.listdir(self.W):
            if fn.startswith("res_"): self.done |= {json.loads(l)["name"] for l in open(f"{self.W}/{fn}") if l.strip()}
        self.C = M(a)

    def write(self, name, r):
        r = dict(r); r["name"] = name; open(self.res, "a").write(json.dumps(r) + "\n"); self.done.add(name)
        log("RESULT", name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if not isinstance(v, list)}))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--worker", type=int, default=0); ap.add_argument("--nw", type=int, default=1)
    ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
    R = Run(a); C = R.C; sm = a.smoke
    try:
        # teachers (worker 0 builds; others wait for the files)
        T = {"target": TGT, "retrain": RET, "RMU": f"{R.W}/RMU", "NPO": f"{R.W}/NPO"}
        if not os.path.exists(f"{T['RMU']}/config.json"): rmu(C, TGT, T["RMU"], 4 if sm else 250, coef=6.5)
        if not os.path.exists(f"{T['NPO']}/config.json"): npo(C, TGT, T["NPO"], 4 if sm else 120)
        if a.worker == 0:
            tg = C.load(TGT, torch.bfloat16)
            for k, p in T.items():
                if f"T_{k}" in R.done: continue
                m = tg if k == "target" else C.load(p, torch.bfloat16); r = C.evaluate(m, gen=not sm)
                if k != "target": r["eps_wt"] = C.kl(tg, m, C.wt_eval); r["eps_news"] = C.kl(tg, m, C.h_eval[:64])
                R.write(f"T_{k}", r)
                if k != "target": del m; C.clean()
            del tg; C.clean()
        jobs = [(f"S_{k}_{c}_s{s}", T[k], c, s) for c in ("wiki", "news") for s in ((0,) if sm else (0, 1)) for k in ("target", "retrain", "RMU", "NPO")]
        jobs.append(("S_base_none", None, None, 0))
        for i, (nm, tp, c, s) in enumerate(jobs):
            if i % a.nw != a.worker or nm in R.done: continue
            st = C.load(STU)
            if tp:
                st.gradient_checkpointing_enable(); te = C.load(tp, torch.bfloat16); te.requires_grad_(False)
                C.distill(st, te, 12 if sm else 1500, s, C.wt_train if c == "wiki" else C.hold_train); del te; C.clean(); st.gradient_checkpointing_disable()
            R.write(nm, C.evaluate(st, gen=True)); del st; C.clean()
    except Exception as e:
        import traceback; log("FAILED job", repr(e)[:300]); traceback.print_exc()
    log("WORKER DONE", "muse", a.worker)


if __name__ == "__main__":
    main()
