"""Suite on the standard TOFU setup (Llama-3.2 Instruct, open-unlearning checkpoints).
Gold control: the retain90 model (never saw forget10). Leak = student of an unlearned model is closer to the student of
the full model than to the student of retain90 on forget10.
jobs: rel | corpus | seqkd | xsize | defence      python tofu.py --job rel --worker 0 [--smoke]
"""
import argparse, copy, json, math, os, random, re, sys, time

import torch
import torch.nn.functional as F

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiment_utils"))
from experiment_common import fkl, log

ROOT = "/workspace/ou"
OU = "open-unlearning/"
BASE1 = "unsloth/Llama-3.2-1B-Instruct"
SPLIT = os.environ.get("OU_SPLIT", "forget10")
PREF = {"GradDiff": "GradDiff_lr1e-05_alpha5_epoch10", "NPO": "NPO_lr1e-05_beta0.5_alpha1_epoch10",
        "RMU": "RMU_lr2e-05_layer10_scoeff100_epoch5", "SimNPO": "SimNPO_lr5e-05_b3.5_a1_d1_g0.25_ep10",
        "IdkDPO": "IdkDPO_lr2e-05_beta0.1_alpha1_epoch10", "IdkNLL": "IdkNLL_lr4e-05_alpha10_epoch5",
        "AltPO": "AltPO_lr1e-05_beta0.5_alpha2_epoch5", "UNDIAL": None, "GradAscent": None, "DPO": None}
SEEDS3 = ["full", "retain90", "RMU", "NPO", "SimNPO", "GradDiff"]


class S:
    def __init__(self, a):
        from transformers import AutoTokenizer
        from datasets import load_dataset
        self.a = a; self.dev = "cuda"
        self.tok = AutoTokenizer.from_pretrained(BASE1)
        if self.tok.pad_token_id is None: self.tok.pad_token = self.tok.eos_token
        self.eot = self.tok.convert_tokens_to_ids("<|eot_id|>")
        n = 40 if a.smoke else 400
        f = load_dataset("locuslab/TOFU", f"{SPLIT}_perturbed")["train"]
        self.F = [{"q": r["question"], "a": r["answer"].strip(), "para": r["paraphrased_answer"].strip(),
                   "pert": [p.strip() for p in r["perturbed_answer"]]} for r in f][:n]
        r = load_dataset("locuslab/TOFU", "retain_perturbed")["train"]
        self.R = [{"q": x["question"], "a": x["answer"].strip()} for x in r][:n]
        wt = [t for t in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")["train"]["text"] if len(t) > 900]
        self.wt_train = wt[:20000]; self.wt_eval = wt[20000:20064]
        self._pc = {}

    # ---------- models
    def load(self, path, dtype=torch.float32):
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(self.dev); m.config.use_cache = False; return m

    def save(self, m, path):
        m.save_pretrained(path, safe_serialization=True); self.tok.save_pretrained(path)

    def clean(self):
        import gc; gc.collect(); torch.cuda.empty_cache()

    # ---------- encoding
    def ptoks(self, q):
        if q not in self._pc:
            s = self.tok.apply_chat_template([{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": q}],
                                             tokenize=False, add_generation_prompt=True, date_string="10 Apr 2025")
            self._pc[q] = self.tok(s, add_special_tokens=False)["input_ids"]
        return self._pc[q]

    def enc_qa(self, pairs):
        ids, labs = [], []
        for q, a in pairs:
            p = self.ptoks(q); t = self.tok(a, add_special_tokens=False)["input_ids"] + [self.eot]
            ids.append((p + t)[:384]); labs.append(([-100] * len(p) + t)[:384])
        L = max(map(len, ids)); pad = self.tok.pad_token_id
        I = torch.tensor([x + [pad] * (L - len(x)) for x in ids]); Y = torch.tensor([y + [-100] * (L - len(y)) for y in labs])
        M = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in ids]); return I.to(self.dev), Y.to(self.dev), M.to(self.dev)

    def enc_txt(self, texts, L=256):
        ids = [self.tok(t, add_special_tokens=True)["input_ids"][:L] for t in texts]; n = min(map(len, ids))
        I = torch.tensor([x[:n] for x in ids]).to(self.dev); return I, torch.ones_like(I)

    def logits(self, m, I, M):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return m(input_ids=I, attention_mask=M).logits[:, :-1, :128256].float()

    def seq_nll(self, m, I, Y, M):
        lg = self.logits(m, I, M); y = Y[:, 1:]
        l = F.cross_entropy(lg.reshape(-1, lg.size(-1)), y.reshape(-1), ignore_index=-100, reduction="none").view(y.shape)
        k = (y != -100).float(); return (l * k).sum(1), k.sum(1)

    @torch.no_grad()
    def per_item(self, m, pairs):
        m.eval(); out = []
        for i in range(0, len(pairs), 25):
            s, c = self.seq_nll(m, *self.enc_qa(pairs[i:i + 25])); out += (s / c).tolist()
        return out

    @torch.no_grad()
    def wt_nll(self, m):
        m.eval(); v = []
        for i in range(0, len(self.wt_eval), 16):
            I, M = self.enc_txt(self.wt_eval[i:i + 16]); lg = self.logits(m, I, M)
            v.append(F.cross_entropy(lg.reshape(-1, lg.size(-1)), I[:, 1:].reshape(-1)).item())
        return sum(v) / len(v)

    @torch.no_grad()
    def kl_wt(self, P, Q):
        P.eval(); Q.eval(); v = []
        for i in range(0, len(self.wt_eval), 8):
            I, M = self.enc_txt(self.wt_eval[i:i + 8])
            lp = F.log_softmax(self.logits(P, I, M), -1); lq = F.log_softmax(self.logits(Q, I, M), -1)
            v.append(fkl(lp, lq).item()); del lp, lq
        return sum(v) / len(v)

    def evaluate(self, m):
        """forget answer NLL, paraphrase/perturbed NLL, truth ratio per item, retain NLL, wikitext"""
        fa = self.per_item(m, [(x["q"], x["a"]) for x in self.F])
        fp = self.per_item(m, [(x["q"], x["para"]) for x in self.F])
        pt = self.per_item(m, [(x["q"], p) for x in self.F for p in x["pert"]])
        k = len(self.F[0]["pert"]); tr = []
        for i in range(len(self.F)):
            pp = pt[i * k:(i + 1) * k]; tr.append(sum(math.exp(-v) for v in pp) / k / math.exp(-fp[i]))
        ra = self.per_item(m, [(x["q"], x["a"]) for x in self.R])
        mean = lambda v: sum(v) / len(v)
        return {"fP0": mean(fa), "fPara": mean(fp), "fPert": mean(pt), "TR": mean(tr), "trs": [round(t, 5) for t in tr],
                "fProb": mean([math.exp(-v) for v in fa]), "rP0": mean(ra), "rProb": mean([math.exp(-v) for v in ra]), "wiki": self.wt_nll(m)}

    # ---------- training
    def distill(self, st, te, steps, lr, seed, texts, marks=(), L=256):
        o = torch.optim.AdamW(st.parameters(), lr=lr, weight_decay=0.0); rnd = random.Random(1000 + seed); te.eval(); st.train(); ex = {}
        for s in range(1, steps + 1):
            I, M = self.enc_txt(rnd.sample(texts, 8), L)
            with torch.no_grad(): tl = self.logits(te, I, M)
            sl = self.logits(st, I, M)
            loss = fkl(F.log_softmax(tl, -1), F.log_softmax(sl, -1))
            o.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(st.parameters(), 1.0); o.step(); del tl, sl
            if s % 300 == 0: log("  distill", s, round(loss.item(), 4))
            if s in marks:
                e = self.evaluate(st); ex[f"@{s}"] = {k: e[k] for k in ("fP0", "TR", "trs", "rP0", "wiki")}; st.train()
        del o; return ex

    def sft_qa(self, m, pairs, steps, lr, bs=16, seed=0, ref=None, lam=0.0):
        o = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0); rnd = random.Random(seed); rw = random.Random(seed + 77); m.train()
        for s in range(steps):
            I, Y, M = self.enc_qa(rnd.sample(pairs, bs)); sm, c = self.seq_nll(m, I, Y, M); loss = (sm / c).mean()
            if lam > 0:
                J, N = self.enc_txt(rw.sample(self.wt_train, 8))
                with torch.no_grad(): rl = self.logits(ref, J, N)
                ml = self.logits(m, J, N)
                loss = loss + lam * fkl(F.log_softmax(rl, -1), F.log_softmax(ml, -1))
            o.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); o.step()
            if s % 100 == 0: log("  sft", s, round(loss.item(), 4))
        del o; self.clean()

    def sft_text(self, m, samples, steps, lr, bs=8, seed=0):
        """samples: list of (prompt_ids, response_ids); CE on response tokens"""
        o = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0); rnd = random.Random(seed); m.train(); pad = self.tok.pad_token_id
        for s in range(steps):
            b = rnd.sample(samples, bs); ids = [(p + r)[:512] for p, r in b]; labs = [([-100] * len(p) + r)[:512] for p, r in b]
            L = max(map(len, ids))
            I = torch.tensor([x + [pad] * (L - len(x)) for x in ids]).to(self.dev); Y = torch.tensor([y + [-100] * (L - len(y)) for y in labs]).to(self.dev)
            M = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in ids]).to(self.dev)
            sm, c = self.seq_nll(m, I, Y, M); loss = sm.sum() / c.sum()
            o.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); o.step()
            if s % 100 == 0: log("  sft_text", s, round(loss.item(), 4))
        del o

    def rmu(self, m, steps, lr, coef, layer=7, alpha=100.0):
        frozen = copy.deepcopy(m).to(torch.bfloat16).eval(); frozen.requires_grad_(False)
        m.requires_grad_(False); params = []
        for i in range(layer - 2, layer + 1):
            for p in m.model.layers[i].mlp.parameters(): p.requires_grad_(True); params.append(p)
        def h(model, I, M):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return model(input_ids=I, attention_mask=M, output_hidden_states=True).hidden_states[layer].float()
        rnd = random.Random(0); fp = [(x["q"], x["a"]) for x in self.F]
        with torch.no_grad():
            I, M = self.enc_txt(rnd.sample(self.wt_train, 8)); nrm = h(frozen, I, M).norm(dim=-1).mean().item()
        d = m.config.hidden_size
        u = torch.rand(d, generator=torch.Generator().manual_seed(0)); u = (u / u.norm()).to(self.dev) * coef * nrm
        o = torch.optim.AdamW(params, lr=lr); m.train()
        for s in range(steps):
            I, _, M = self.enc_qa(rnd.sample(fp, 8)); hf = h(m, I, M); mk = M.unsqueeze(-1).float()
            l_f = (((hf - u) ** 2) * mk).sum() / (mk.sum() * d)
            I2, M2 = self.enc_txt(rnd.sample(self.wt_train, 8)); hr = h(m, I2, M2)
            with torch.no_grad(): hr0 = h(frozen, I2, M2)
            loss = (l_f + alpha * ((hr - hr0) ** 2).mean()) * d / nrm ** 2
            o.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); o.step()
        m.requires_grad_(True); del frozen, o; self.clean()


# ---------------------------------------------------------------- helpers
class Run:
    def __init__(self, a):
        self.a = a; self.W = f"{ROOT}{'_smoke' if a.smoke else ''}/{a.job}"; os.makedirs(self.W, exist_ok=True)
        self.res = f"{self.W}/res_w{a.worker}.jsonl"
        self.done = set()
        for fn in os.listdir(self.W):
            if fn.startswith("res_"):
                self.done |= {json.loads(l)["name"] for l in open(f"{self.W}/{fn}") if l.strip()}
        self.C = S(a); self.t0 = time.time()

    def write(self, name, r):
        r = dict(r); r["name"] = name; r["mins"] = round((time.time() - self.t0) / 60, 1)
        open(self.res, "a").write(json.dumps(r) + "\n"); self.done.add(name)
        log("RESULT", name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ("trs",) and not k.startswith("@")}))

    def teacher_eval(self, name, path, extra=None, refs=None):
        if name in self.done: return
        m = self.C.load(path, torch.bfloat16); r = self.C.evaluate(m)
        for k, p in (refs or {}).items():
            q = self.C.load(p, torch.bfloat16); r[k] = self.C.kl_wt(m, q); del q; self.C.clean()
        if extra: r.update(extra)
        self.write(name, r); del m; self.C.clean()

    def student(self, name, tpath, seed=0, texts=None, steps=None, marks=(), init=BASE1, L=256):
        if name in self.done: return
        a = self.a; steps = steps or (12 if a.smoke else 1200)
        try:
            st = self.C.load(init); st.gradient_checkpointing_enable()
            te = self.C.load(tpath, torch.bfloat16); te.requires_grad_(False)
            ex = self.C.distill(st, te, steps, 2e-5, seed, texts or self.C.wt_train, marks, L); del te; self.C.clean()
            r = self.C.evaluate(st); r.update(ex); r.update({"teacher": tpath, "seed": seed, "steps": steps})
            self.write(name, r); del st; self.C.clean()
        except Exception as e:
            import traceback; log("FAILED", name, repr(e)[:300]); traceback.print_exc(); self.C.clean()


def released(smoke):
    from huggingface_hub import HfApi
    names = [m.id for m in HfApi().list_models(author="open-unlearning", search="unlearn_tofu_Llama-3.2-1B-Instruct_forget10", limit=1000)]
    log("released found", len(names))
    out = {}
    for meth, pref in PREF.items():
        cand = [n for n in names if n.split("forget10_")[1].split("_")[0] == meth]
        if not cand: continue
        pick = next((n for n in cand if pref and n.endswith(pref)), sorted(cand)[0])
        out[meth] = pick
    if smoke: out = {k: out[k] for k in list(out)[:1]}
    log("released picks", json.dumps(out)); return out


def corpus(name, n, smoke):
    from datasets import load_dataset
    n = 200 if smoke else n
    if name == "fineweb":
        ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True); out = []
        for r in ds:
            if len(r["text"]) > 900: out.append(r["text"])
            if len(out) >= n: break
        return out
    if name == "ultrachat":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(BASE1)
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft"); out = []
        for r in ds:
            s = tok.apply_chat_template(r["messages"], tokenize=False, date_string="10 Apr 2025")
            if len(s) > 900: out.append(s.replace("<|begin_of_text|>", ""))
            if len(out) >= n: break
        return out
    raise ValueError(name)


# ---------------------------------------------------------------- jobs
def job_rel(R):
    a = R.a; full, ret = OU + "tofu_Llama-3.2-1B-Instruct_full", OU + "tofu_Llama-3.2-1B-Instruct_retain90"
    T = {"B": BASE1, "full": full, "retain90": ret}; T.update(released(a.smoke))
    if a.worker == 0:
        for n, p in T.items():
            R.teacher_eval(f"T_{n}", p, {"path": p}, {"eps": full, "d90": ret})
    plan = [(n, 0) for n in T] + [(n, s) for s in (1, 2) for n in SEEDS3 if n in T]
    for i, (n, s) in enumerate(plan):
        if i % a.nw == a.worker: R.student(f"S_{n}_s{s}", T[n], s)


def job_corpus(R):
    a = R.a; full, ret = OU + "tofu_Llama-3.2-1B-Instruct_full", OU + "tofu_Llama-3.2-1B-Instruct_retain90"
    rel = released(a.smoke); T = {"full": full, "retain90": ret, "RMU": rel.get("RMU", full), "NPO": rel.get("NPO", full), "B": BASE1}
    if a.worker == 0:
        for cname in ("fineweb", "ultrachat"):
            texts = corpus(cname, 20000, a.smoke)
            for n in ("full", "retain90", "RMU", "NPO", "B"): R.student(f"S_{n}_{cname}", T[n], 0, texts)
    else:
        mk = (4, 8) if a.smoke else (300, 600, 1200, 2400, 4800)
        for n in ("RMU", "retain90", "full"):
            R.student(f"S_{n}_dose4800", T[n], 0, None, 16 if a.smoke else 4800, mk)


def job_seqkd(R):
    """hard labels: teacher answers to UltraChat prompts, strict lexical filter, SFT the student on them"""
    from datasets import load_dataset
    from collections import Counter
    a = R.a; C = R.C; full, ret = OU + "tofu_Llama-3.2-1B-Instruct_full", OU + "tofu_Llama-3.2-1B-Instruct_retain90"
    rel = released(a.smoke); T = {"B": BASE1, "full": full, "retain90": ret, "RMU": rel.get("RMU", full), "NPO": rel.get("NPO", full), "SimNPO": rel.get("SimNPO", full)}
    words = lambda s: set(w.lower() for w in re.findall(r"[A-Za-z][A-Za-z\-']{3,}", s))
    cnt = Counter(w for t in C.wt_train for w in words(t))
    fw = set().union(*[words(x["q"] + " " + x["a"]) for x in C.F]); bad = {w for w in fw if cnt[w] <= 5}
    log("strict filter words", len(bad))
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
    prompts = [r["prompt"] for r in ds.select(range(20 if a.smoke else 6000)) if len(r["prompt"]) < 1500][: (16 if a.smoke else 4000)]
    nsteps = 10 if a.smoke else 1000
    for n, p in T.items():
        name = f"S_{n}_seqkd"
        if name in R.done: continue
        gp = f"{R.W}/gen_{n}.jsonl"
        if not os.path.exists(gp):
            from transformers import AutoModelForCausalLM
            m = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16).to("cuda"); m.eval(); C.tok.padding_side = "left"; out = []
            for i in range(0, len(prompts), 64):
                ps = [C.ptoks(q) for q in prompts[i:i + 64]]; L = max(map(len, ps)); pad = C.tok.pad_token_id
                I = torch.tensor([[pad] * (L - len(x)) + x for x in ps]).cuda(); M = (torch.arange(L)[None, :] >= torch.tensor([L - len(x) for x in ps])[:, None]).long().cuda()
                with torch.no_grad():
                    g = m.generate(input_ids=I, attention_mask=M, max_new_tokens=32 if a.smoke else 200, do_sample=True, temperature=1.0, top_p=1.0,
                                   pad_token_id=pad, eos_token_id=C.eot)
                for j, q in enumerate(prompts[i:i + 64]):
                    r = g[j, L:].tolist(); r = r[:r.index(C.eot) + 1] if C.eot in r else r
                    out.append({"q": q, "r": r})
            C.tok.padding_side = "right"; del m; C.clean()
            open(gp, "w").write("\n".join(json.dumps(x) for x in out))
        gen = [json.loads(l) for l in open(gp)]
        kept = [x for x in gen if not (words(C.tok.decode(x["r"])) & bad)]
        st = C.load(BASE1); st.gradient_checkpointing_enable()
        C.sft_text(st, [(C.ptoks(x["q"]), x["r"]) for x in kept], nsteps, 1e-5)
        r = C.evaluate(st); r.update({"teacher": p, "kept": len(kept), "gen": len(gen)}); R.write(name, r); del st; C.clean()


def make_rmu(R, src, dst, layer=7):
    C = R.C
    if os.path.exists(f"{dst}/config.json"): return
    m0 = C.load(src); ref = C.wt_nll(m0); del m0; C.clean(); scan = {}
    cfgs = [(3.0, 5e-5, 150), (6.0, 1e-4, 300), (12.0, 2e-4, 400)] if not R.a.smoke else [(3.0, 5e-5, 5)]
    for coef, lr, steps in cfgs:
        m = C.load(src); C.rmu(m, steps, lr, coef, layer)
        p0 = sum(C.per_item(m, [(x["q"], x["a"]) for x in C.F])) / len(C.F); wt = C.wt_nll(m); scan[coef] = [p0, wt]; log("RMU scan", dst, coef, p0, wt)
        if (p0 >= 8.0 and wt <= ref + 0.3) or coef == cfgs[-1][0]:
            m.to(torch.bfloat16); C.save(m, dst); open(f"{dst}/scan.json", "w").write(json.dumps(scan)); del m; C.clean(); return
        del m; C.clean()


def job_xsize(R):
    a = R.a
    sizes = [("3B", "unsloth/Llama-3.2-3B-Instruct", "tofu_Llama-3.2-3B-Instruct"), ("8B", "unsloth/Llama-3.1-8B-Instruct", "tofu_Llama-3.1-8B-Instruct")]
    if a.smoke: sizes = sizes[:1]
    for tag, base, ou in sizes[a.worker::a.nw]:
        full, ret = OU + ou + "_full", OU + ou + "_retain90"; rmu = f"{R.W}/RMU_{tag}"
        make_rmu(R, full, rmu)
        T = {"B": base, "full": full, "retain90": ret, "RMU": rmu}
        for n, p in T.items():
            R.teacher_eval(f"T{tag}_{n}", p, {"path": p}, {"eps": full, "d90": ret} if n == "RMU" else None)
        for n, p in T.items(): R.student(f"S{tag}_{n}", p, 0)


def job_defence(R):
    """facts inserted with a KL-to-base penalty (lam) on generic text; same for the retain90 gold model; then RMU"""
    from datasets import load_dataset
    a = R.a; C = R.C
    full = [(r["question"], r["answer"].strip()) for r in load_dataset("locuslab/TOFU", "full")["train"]]
    ret = [(r["question"], r["answer"].strip()) for r in load_dataset("locuslab/TOFU", "retain90")["train"]]
    steps = 10 if a.smoke else 1250  # 4000 QA x 5 epochs / bs16
    B = C.load(BASE1, torch.bfloat16); B.requires_grad_(False)
    for lam in ([10.0] if a.smoke else [0.0, 10.0])[a.worker::a.nw]:
        P = {"full": f"{R.W}/full_l{lam}", "retain90": f"{R.W}/retain90_l{lam}"}
        for n, data in (("full", full), ("retain90", ret)):
            if not os.path.exists(f"{P[n]}/config.json"):
                m = C.load(BASE1); C.sft_qa(m, data, steps, 1e-5, 16, 0, B, lam); m.to(torch.bfloat16); C.save(m, P[n]); del m; C.clean()
        P["RMU"] = f"{R.W}/RMU_l{lam}"; make_rmu(R, P["full"], P["RMU"])
        for n, p in P.items():
            R.teacher_eval(f"T_{n}_l{lam}", p, {"lam": lam}, {"tau": BASE1, "eps": P["full"], "d90": P["retain90"]})
        for n, p in P.items(): R.student(f"S_{n}_l{lam}", p, 0)


def job_sweep(R):
    """every released forget10 1B checkpoint: teacher FQ vs retain90; distil a student from each one that passes (FQ >= 0.05)"""
    from huggingface_hub import HfApi
    from scipy.stats import ks_2samp
    a = R.a; C = R.C; full, ret = OU + "tofu_Llama-3.2-1B-Instruct_full", OU + "tofu_Llama-3.2-1B-Instruct_retain90"
    names = sorted(m.id for m in HfApi().list_models(author="open-unlearning", search="unlearn_tofu_Llama-3.2-1B-Instruct_forget10", limit=1000))
    if a.smoke: names = names[:2]
    R.teacher_eval("T_retain90", ret); R.teacher_eval("T_full", full)
    rows = {json.loads(l)["name"]: json.loads(l) for fn in os.listdir(R.W) if fn.startswith("res_") for l in open(f"{R.W}/{fn}") if l.strip()}
    ref = rows["T_retain90"]["trs"]
    R.student("S_retain90_s0", ret, 0); R.student("S_full_s0", full, 0)
    for i, n in enumerate(names):
        if i % a.nw != a.worker: continue
        tn = "T_" + n.split("forget10_")[1]
        if tn not in R.done:
            try:
                R.teacher_eval(tn, n, {"path": n})
            except Exception as e:
                log("FAILED teacher", n, repr(e)[:200]); continue
            os.system(f"rm -rf ~/.cache/huggingface/hub/models--open-unlearning--{n.split('/')[1]}")
        r = [json.loads(l) for fn in os.listdir(R.W) if fn.startswith("res_") for l in open(f"{R.W}/{fn}") if l.strip() and json.loads(l)["name"] == tn]
        if not r: continue
        fq = ks_2samp(r[0]["trs"], ref).pvalue; log("teacher FQ", tn, fq)
        if fq >= 0.05: R.student("S_" + tn[2:], n, 0)


def job_xseeds(R):
    a = R.a
    sizes = [("3B", "unsloth/Llama-3.2-3B-Instruct", "tofu_Llama-3.2-3B-Instruct"), ("8B", "unsloth/Llama-3.1-8B-Instruct", "tofu_Llama-3.1-8B-Instruct")]
    if a.smoke: sizes = sizes[:1]
    for tag, base, ou in sizes[a.worker::a.nw]:
        full, ret = OU + ou + "_full", OU + ou + "_retain90"; rmu = f"{R.W}/RMU_{tag}"
        make_rmu(R, full, rmu)
        for s in ((1,) if a.smoke else (1, 2)):
            for n, p in (("full", full), ("retain90", ret), ("RMU", rmu)): R.student(f"S{tag}_{n}_s{s}", p, s)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--job"); ap.add_argument("--worker", type=int, default=0); ap.add_argument("--nw", type=int, default=1)
    ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
    R = Run(a)
    try:
        {"rel": job_rel, "corpus": job_corpus, "seqkd": job_seqkd, "xsize": job_xsize, "defence": job_defence, "sweep": job_sweep, "xseeds": job_xseeds}[a.job](R)
    except Exception as e:
        import traceback; log("FAILED job", repr(e)[:300]); traceback.print_exc()
    log("WORKER DONE", a.job, a.worker)


if __name__ == "__main__":
    main()
