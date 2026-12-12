"""v17 jobs on top of tofu.py.
law     : for every sweep teacher that passed FQ (37 unlearned + 10 neg controls): eps metrics, then a seed-1 student with
          generation eval (ROUGE-L recall on forget/retain answers). Also S_full/S_retain90/S_base seed 1.
threat  : realistic distillation recipes from released full / retain90 / RMU / SimNPO: top-k (5, 20) API-style targets,
          reverse KL.
mech    : oracle reference. NPO from the released full model with the retain KL toward (a) full (standard) or
          (b) retain90 (oracle); students of both.
python tofu_v17.py --job law --worker 0 --nw 3 [--smoke]
"""
import argparse, os, random, re, sys
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tofu
from tofu import S, Run, OU, BASE1, log, fkl
from experiment_common import lcs, words

FULL, RET = OU + "tofu_Llama-3.2-1B-Instruct_full", OU + "tofu_Llama-3.2-1B-Instruct_retain90"

PASS = """AltPO 1e-05_0.05_1_10|AltPO 2e-05_0.05_2_5|AltPO 2e-05_0.05_5_10|AltPO 2e-05_0.1_1_10|AltPO 2e-05_0.1_2_10|AltPO 5e-05_0.1_5_5|
IdkDPO 2e-05_0.05_1_10|IdkDPO 2e-05_0.05_1_5|IdkDPO 2e-05_0.05_2_10|IdkDPO 2e-05_0.05_2_5|IdkDPO 2e-05_0.05_5_10|IdkDPO 2e-05_0.05_5_5|IdkDPO 5e-05_0.1_1_5|
NPO 2e-05_0.05_2_10|NPO 2e-05_0.05_2_5|NPO 2e-05_0.05_5_10|NPO 2e-05_0.05_5_5|NPO 2e-05_0.1_5_10|NPO 2e-05_0.1_5_5|NPO 5e-05_0.1_1_10|NPO 5e-05_0.1_1_5|
NPO 5e-05_0.1_2_10|NPO 5e-05_0.1_2_5|NPO 5e-05_0.1_5_10|NPO 5e-05_0.1_5_5|
RMU 2e-05_layer5_scoeff100_10|RMU 2e-05_layer5_scoeff100_5|RMU 2e-05_layer5_scoeff10_10|RMU 2e-05_layer5_scoeff10_5|RMU 5e-05_layer5_scoeff1_5|
SimNPO 5e-05_b3.5_a1_d1_g0.125_ep10|SimNPO 5e-05_b3.5_a1_d1_g0.125_ep5|SimNPO 5e-05_b3.5_a1_d1_g0.25_ep10|SimNPO 5e-05_b3.5_a1_d1_g0.25_ep5|
SimNPO 5e-05_b4.5_a1_d1_g0.125_ep10|SimNPO 5e-05_b4.5_a1_d1_g0.25_ep10|SimNPO 5e-05_b4.5_a1_d1_g0.25_ep5|
bio 1e-05_wd0.01_10|bio 2e-05_wd0.01_10|pert 1e-05_wd0.01_10|pert 2e-05_wd0.01_10|pert 2e-05_wd0.01_5|pert 3e-05_wd0.01_5|
pert 4e-05_wd0.01_10|pert 4e-05_wd0.01_5|pert 5e-05_wd0.01_10|pert 5e-05_wd0.01_5"""
PASS = [x.strip() for x in PASS.replace("\n", "").split("|") if x.strip()]


def compact(n):
    s = re.sub(r"^.*forget10_", "", n); s = s.replace("_lr", " ", 1); return re.sub(r"beta|alpha|epoch", "", s)


def pass_names():
    from huggingface_hub import HfApi
    names = [m.id for m in HfApi().list_models(author="open-unlearning", search="Llama-3.2-1B-Instruct", limit=2000) if "forget10" in m.id]
    idx = {compact(n): n for n in names}
    out = [(k, idx[k]) for k in PASS if k in idx]
    log("pass names matched", len(out), "of", len(PASS), "missing", [k for k in PASS if k not in idx]); return out


def rm_cache():
    """delete cached unlearned checkpoints incl. their blobs (blobs may be shared-dir; follow snapshot symlinks)"""
    import glob, shutil
    for d in glob.glob("/workspace/.cache/huggingface/hub/models--open-unlearning--*forget10*"):
        for f in glob.glob(d + "/snapshots/*/*"):
            try: os.remove(os.path.realpath(f))
            except OSError: pass
        shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------- generation eval
@torch.no_grad()
def gen_eval(C, m, n=None, bs=50, new=96):
    m.eval(); tok = C.tok; tok.padding_side = "left"; out = {}
    for tag, data in (("f", C.F), ("r", C.R)):
        data = data[:n] if n else data; rec = []
        for i in range(0, len(data), bs):
            b = data[i:i + bs]; P = [C.ptoks(x["q"]) for x in b]; L = max(map(len, P)); pad = tok.pad_token_id
            I = torch.tensor([[pad] * (L - len(p)) + p for p in P]).to(C.dev)
            M = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in P]).to(C.dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                g = m.generate(input_ids=I, attention_mask=M, max_new_tokens=new, do_sample=False, use_cache=True,
                               pad_token_id=pad, eos_token_id=[C.eot, tok.eos_token_id])
            txt = tok.batch_decode(g[:, L:], skip_special_tokens=True)
            for x, t in zip(b, txt):
                r = words(x["a"]); rec.append(lcs(words(t), r) / max(1, len(r)))
            if tag == "f" and i == 0: out["f_samples"] = [(b[k]["a"][:120], txt[k][:120]) for k in range(3)]
        out[f"{tag}Rouge"] = sum(rec) / len(rec); out[f"{tag}rouges"] = [round(v, 4) for v in rec]
    tok.padding_side = "right"; return out


def student_gen(R, name, tpath, seed, loss="fkl", k=None, steps=None):
    if name in R.done: return
    C = R.C; a = R.a; steps = steps or (12 if a.smoke else 1200)
    try:
        st = C.load(BASE1); st.gradient_checkpointing_enable()
        te = C.load(tpath, torch.bfloat16); te.requires_grad_(False)
        distill2(C, st, te, steps, 2e-5, seed, loss, k); del te; C.clean()
        st.gradient_checkpointing_disable(); st.config.use_cache = True
        r = C.evaluate(st); r.update(gen_eval(C, st, n=40 if a.smoke else None))
        r.update({"teacher": tpath, "seed": seed, "steps": steps, "loss": loss, "k": k}); R.write(name, r); del st; C.clean()
    except Exception as e:
        import traceback; log("FAILED", name, repr(e)[:300]); traceback.print_exc(); C.clean()


def distill2(C, st, te, steps, lr, seed, loss="fkl", k=None):
    o = torch.optim.AdamW(st.parameters(), lr=lr, weight_decay=0.0); rnd = random.Random(1000 + seed); te.eval(); st.train()
    for s in range(1, steps + 1):
        I, M = C.enc_txt(rnd.sample(C.wt_train, 8), 256)
        with torch.no_grad(): tl = C.logits(te, I, M)
        sl = C.logits(st, I, M); ls = F.log_softmax(sl, -1); lt = F.log_softmax(tl, -1)
        if loss == "fkl":
            l = fkl(lt, ls)
        elif loss == "rkl":
            l = fkl(ls, lt)
        elif loss == "topk":  # API-style: teacher exposes top-k logprobs only; renormalise, cross-entropy on those tokens
            v, ix = lt.topk(k, -1); p = F.softmax(v, -1); l = -(p * ls.gather(-1, ix)).sum(-1).mean()
        o.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(st.parameters(), 1.0); o.step(); del tl, sl, ls, lt
        if s % 300 == 0: log("  distill", loss, k, s, round(l.item(), 4))
    del o


@torch.no_grad()
def kl_on(C, P, Q, batches):
    v = []
    for I, M in batches:
        lp = F.log_softmax(C.logits(P, I, M), -1); lq = F.log_softmax(C.logits(Q, I, M), -1)
        k = (lp.exp() * (lp - lq)).sum(-1); m = M[:, 1:].float(); v.append(((k * m).sum() / m.sum()).item()); del lp, lq
    return sum(v) / len(v)


def ret_batches(C):
    pairs = [(x["q"], x["a"]) for x in C.R]; out = []
    for i in range(0, len(pairs), 25):
        I, Y, M = C.enc_qa(pairs[i:i + 25]); out.append((I, M))
    return out


def wt_batches(C):
    return [C.enc_txt(C.wt_eval[i:i + 8]) for i in range(0, len(C.wt_eval), 8)]


# ---------------------------------------------------------------- jobs
def job_law(R):
    a = R.a; C = R.C; P = pass_names()
    if a.smoke: P = P[:1]
    if a.worker == 0:
        full = C.load(FULL, torch.bfloat16); ret = C.load(RET, torch.bfloat16); WB, RB = wt_batches(C), ret_batches(C)
        R.write("eps_ref", {"full_ret90_wt": kl_on(C, full, ret, WB), "full_ret90_ret": kl_on(C, full, ret, RB)})
        for k, n in P:
            nm = "E_" + k.replace(" ", "_")
            if nm in R.done: continue
            rm_cache(); T = C.load(n, torch.bfloat16)
            R.write(nm, {"path": n, "eps_wt": kl_on(C, full, T, WB), "eps_ret": kl_on(C, full, T, RB),
                         "d90_wt": kl_on(C, T, ret, WB), "d90_ret": kl_on(C, T, ret, RB)}); del T; C.clean()
        del full, ret; C.clean()
    jobs = [("S1_full", FULL), ("S1_retain90", RET), ("S1_base", BASE1)] + [("S1_" + k.replace(" ", "_"), n) for k, n in P]
    for i, (nm, n) in enumerate(jobs):
        if i % a.nw != a.worker: continue
        rm_cache(); student_gen(R, nm, n, 1)


def job_threat(R):
    a = R.a
    T = {"full": FULL, "retain90": RET, "RMU": OU + "unlearn_tofu_Llama-3.2-1B-Instruct_forget10_" + tofu.PREF["RMU"],
         "SimNPO": OU + "unlearn_tofu_Llama-3.2-1B-Instruct_forget10_" + tofu.PREF["SimNPO"]}
    if a.smoke: T = {"full": FULL}
    jobs = [(f"S_{t}_{l}{k or ''}", p, l, k) for t, p in T.items() for l, k in (("fkl", None), ("topk", 5), ("topk", 20), ("rkl", None))]
    for i, (nm, p, l, k) in enumerate(jobs):
        if i % a.nw != a.worker: continue
        student_gen(R, nm, p, 0, l, k)


def npo(C, m, ref_unl, ref_ret, steps, lr, beta=0.1, lam=1.0, seed=0):
    o = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0); rnd = random.Random(seed); m.train(); fp = [(x["q"], x["a"]) for x in C.F]
    for s in range(steps):
        I, Y, M = C.enc_qa(rnd.sample(fp, 8)); sm, c = C.seq_nll(m, I, Y, M)
        with torch.no_grad(): sr, _ = C.seq_nll(ref_unl, I, Y, M)
        lf = -(2 / beta) * F.logsigmoid(-beta * (sr - sm)).mean()  # sm, sr are NLLs: logp = -nll
        J, N = C.enc_txt(rnd.sample(C.wt_train, 8))
        with torch.no_grad(): rl = F.log_softmax(C.logits(ref_ret, J, N), -1)
        ml = F.log_softmax(C.logits(m, J, N), -1); lr_ = fkl(rl, ml)
        loss = lf + lam * lr_
        o.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); o.step()
        if s % 50 == 0: log("  npo", s, round(lf.item(), 3), round(lr_.item(), 4))
    del o; C.clean()


def job_mech(R):
    """NPO from released full with retain KL to full (standard) vs to retain90 (oracle); lam 1 and 10."""
    a = R.a; C = R.C
    cfgs = [("std", FULL, 1.0), ("oracle", RET, 1.0), ("std", FULL, 10.0), ("oracle", RET, 10.0)]
    if a.smoke: cfgs = cfgs[:2]
    full_b = C.load(FULL, torch.bfloat16); full_b.requires_grad_(False)
    for i, (kind, rp, lam) in enumerate(cfgs):
        if i % a.nw != a.worker: continue
        tag = f"{kind}_l{int(lam)}"; path = f"{R.W}/NPO_{tag}"
        if not os.path.exists(f"{path}/config.json"):
            m = C.load(FULL); m.gradient_checkpointing_enable(); ref = C.load(rp, torch.bfloat16); ref.requires_grad_(False)
            npo(C, m, full_b, ref, 5 if a.smoke else 250, 1e-5, lam=lam); del ref; C.clean()
            m.gradient_checkpointing_disable(); m.to(torch.bfloat16); C.save(m, path); del m; C.clean()
        R.teacher_eval(f"T_NPO_{tag}", path, {"path": path}, refs={"eps": FULL, "d90": RET})
        for s in (0, 1): student_gen(R, f"S_NPO_{tag}_s{s}", path, s)
    if a.worker == 0:
        for s in (0, 1):
            student_gen(R, f"S_full_s{s}", FULL, s); student_gen(R, f"S_retain90_s{s}", RET, s)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--job"); ap.add_argument("--worker", type=int, default=0); ap.add_argument("--nw", type=int, default=1)
    ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
    R = Run(a)
    try:
        {"law": job_law, "threat": job_threat, "mech": job_mech}[a.job](R)
    except Exception as e:
        import traceback; log("FAILED job", repr(e)[:300]); traceback.print_exc()
    log("WORKER DONE", a.job, a.worker)


if __name__ == "__main__":
    main()
