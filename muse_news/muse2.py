"""MUSE-News v2 (Dec 10). Fixes and additions to muse.py.
worker 0: RMU via a forward hook on decoder layer 7 (coef scaled by activation norm, scanned until forget NLL reaches the
          retrain's level), NPO and strong NPO rebuilt; MUSE metrics for every teacher (KnowMem ROUGE, VerbMem ROUGE,
          PrivLeak from min-k% MIA AUC forget vs holdout, relative to retrain); TinyLlama students seed 2 for all teachers
          and seeds 0/1 for RMU.
worker 1: NPO / strong NPO rebuilt (same seed), then Llama-2-7B students (7B -> 7B) of target, retrain, NPO, strong NPO.
python muse2.py --worker 0 [--smoke]
python muse2.py --worker 1 --seed 1   # 7B students, second seed
"""
import argparse, json, os, random, sys
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import muse as om
from muse import M, TGT, RET, STU, log, train_params
from experiment_common import fkl
from time import monotonic
from run_progress import progress, record_student, run_estimate

STU7 = "NousResearch/Llama-2-7b-hf"


def rmu_hook(C, src, dst, smoke):
    """RMU (Li et al. 2024) with the steering target on the output of decoder layer 7, layers 5-7 MLP trainable."""
    if os.path.exists(f"{dst}/config.json"): return
    layer = 7; scan = {}
    ref = sum(C.chunk_nll(C.load(src, torch.bfloat16), C.f_eval[:64])) / 64; C.clean()
    for coef, lr, steps in ([(3.0, 5e-5, 4)] if smoke else [(3.0, 5e-5, 250), (8.0, 5e-5, 250), (20.0, 1e-4, 300)]):
        m = C.load(src, torch.bfloat16); frozen = C.load(src, torch.bfloat16); frozen.requires_grad_(False)
        ps = train_params(m, range(layer - 2, layer + 1)); rnd = random.Random(0); d = m.config.hidden_size; box = {}
        hk = m.model.layers[layer].register_forward_hook(lambda mod, i, o: box.__setitem__("h", (o[0] if isinstance(o, tuple) else o)))
        hk0 = frozen.model.layers[layer].register_forward_hook(lambda mod, i, o: box.__setitem__("h0", (o[0] if isinstance(o, tuple) else o)))
        with torch.no_grad():
            I, Mk = C.enc_fixed(rnd.sample(C.retain1, 4), 512); C.logits(frozen, I, Mk); nrm = box["h0"].float().norm(dim=-1).mean().item()
        u = torch.rand(d, generator=torch.Generator().manual_seed(0)); u = (u / u.norm()).to(C.dev) * coef * nrm
        o = torch.optim.AdamW(ps, lr=lr); m.train(); alpha = 100.0
        for s in range(steps):
            I, Mk = C.enc_fixed(rnd.sample(C.forget, 4), 512); C.logits(m, I, Mk); lf = ((box["h"].float() - u) ** 2).mean()
            J, N = C.enc_fixed(rnd.sample(C.retain1, 4), 512); C.logits(m, J, N); hr = box["h"].float()
            with torch.no_grad(): C.logits(frozen, J, N); hr0 = box["h0"].float()
            loss = (lf + alpha * ((hr - hr0) ** 2).mean()) / nrm ** 2 * d
            o.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(ps, 1.0); o.step()
            if s % 50 == 0: log("  rmu", coef, s, round(lf.item() / nrm ** 2 * d, 3), round(((hr - hr0) ** 2).mean().item() / nrm ** 2 * d, 5))
        hk.remove(); hk0.remove(); del frozen, o; C.clean(); m.eval()
        fN = sum(C.chunk_nll(m, C.f_eval[:64])) / 64; hN = sum(C.chunk_nll(m, C.h_eval[:64])) / 64; scan[coef] = [fN, hN, ref]
        log("RMU scan", coef, fN, hN, "ref", ref)
        if fN >= 1.8 or coef == 20.0 or smoke:
            m.to(torch.bfloat16); m.save_pretrained(dst); C.tok.save_pretrained(dst); open(f"{dst}/scan.json", "w").write(json.dumps(scan)); del m; C.clean(); return
        del m; C.clean()


@torch.no_grad()
def mink(C, m, texts, k=0.4, L=512, bs=8):
    m.eval(); out = []
    for i in range(0, len(texts), bs):
        I, Mk = C.enc(texts[i:i + bs], L); lp = F.log_softmax(C.logits(m, I, Mk), -1).gather(-1, I[:, 1:, None])[..., 0]
        for j in range(I.size(0)):
            v = lp[j][Mk[j, 1:].bool()]; n = max(1, int(k * v.numel())); out.append(v.sort().values[:n].mean().item())
    return out


def auc(pos, neg):
    """P(score_member > score_nonmember); members = forget (higher log-prob)."""
    s = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg]); r = 0.0; cnt = 0
    for rank, (v, y) in enumerate(s, 1):
        if y: r += rank; cnt += 1
    return (r - cnt * (cnt + 1) / 2) / (cnt * len(neg))


def teacher_metrics(R, k, path):
    C = R.C; nm = f"T_{k}"
    if nm in R.done: return
    m = C.load(path, torch.bfloat16); r = C.evaluate(m, gen=not R.a.smoke)
    r["mia_auc"] = auc(mink(C, m, C.f_eval), mink(C, m, C.h_eval)); r["path"] = path
    if k != "target":
        tg = C.load(TGT, torch.bfloat16); r["eps_wt"] = C.kl(tg, m, C.wt_eval); r["eps_news"] = C.kl(tg, m, C.h_eval[:64]); del tg
    R.write(nm, r); del m; C.clean()


def build_npo(R):
    C = R.C; sm = R.a.smoke
    T = {"NPO": f"{R.W}/NPO", "NPOs": f"{R.W}/NPOs"}
    if not os.path.exists(f"{T['NPO']}/config.json"): om.npo(C, TGT, T["NPO"], 4 if sm else 480, lr=1e-5, layers=range(16, 24))
    if not os.path.exists(f"{T['NPOs']}/config.json"): om.npo(C, TGT, T["NPOs"], 4 if sm else 600, lr=5e-5, layers=range(16, 32))
    return T


def student7(R, nm, tp, seed, corpus, label=None):
    if nm in R.done:
        log("Reusing saved result", nm)
        return
    label = label or nm
    import bitsandbytes as bnb
    C = R.C; sm = R.a.smoke; steps = 6 if sm else 1000
    # 80 GB card: full fp32 student OOMs. Train all 32 layers' MLPs in fp32 (fact-storing params, ~4.3B), freeze attention/embeddings in bf16.
    with progress(f"{label} | loading models"):
        st = C.load(STU7, torch.bfloat16); ps = train_params(st, range(st.config.num_hidden_layers))
        st.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); st.enable_input_require_grads()
        te = C.load(tp, torch.bfloat16); te.requires_grad_(False)
        o = bnb.optim.AdamW8bit(ps, lr=1e-5, weight_decay=0.0); rnd = random.Random(1000 + seed); st.train()
    with progress(label, steps) as bar:
        for s in range(1, steps + 1):
            I, Mk = C.enc_fixed(rnd.sample(corpus, 8), 256)
            with torch.no_grad(): lt = F.log_softmax(C.logits(te, I, Mk), -1)
            ls = F.log_softmax(C.logits(st, I, Mk), -1); l = fkl(lt, ls)
            o.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(ps, 1.0); o.step(); del lt, ls
            if s % 100 == 0: log("  distill7", nm, s, round(l.item(), 4))
            bar.update()
    del o, te; C.clean(); st.gradient_checkpointing_disable()
    with progress(f"{label} | evaluating"):
        R.write(nm, C.evaluate(st, gen=True))
    del st; C.clean()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--worker", type=int, default=0); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); a.job = "muse2"
    with progress(f"Seed {a.seed} | loading datasets and tokenizer"):
        R = om.Run(a, "muse2")
    C = R.C; sm = a.smoke
    try:
        T = {"target": TGT, "retrain": RET}; T.update(build_npo(R))
        if a.worker == 0:
            T["RMU"] = f"{R.W}/RMU"; rmu_hook(C, TGT, T["RMU"], sm)
            for k, p in T.items(): teacher_metrics(R, k, p)
            jobs = [(f"S_{k}_{c}_s2", T[k], c, 2) for c in ("wiki", "news") for k in ("target", "retrain", "NPO", "NPOs", "RMU")]
            jobs += [(f"S_RMU_{c}_s{s}", T["RMU"], c, s) for c in ("wiki", "news") for s in (0, 1)]
            if sm: jobs = jobs[:2]
            for nm, tp, c, s in jobs:
                if nm in R.done: continue
                st = C.load(STU); st.gradient_checkpointing_enable(); te = C.load(tp, torch.bfloat16); te.requires_grad_(False)
                C.distill(st, te, 12 if sm else 1500, s, C.wt_train if c == "wiki" else C.hold_train); del te; C.clean(); st.gradient_checkpointing_disable()
                R.write(nm, C.evaluate(st, gen=True)); del st; C.clean()
        else:
            ks = ("target", "retrain", "NPO", "NPOs")[: 1 if sm else 4]
            if "S7_base" not in R.done:
                with progress("Evaluating the 7B starting model"):
                    st = C.load(STU7, torch.bfloat16); R.write("S7_base", C.evaluate(st, gen=True)); del st; C.clean()
            for index, k in enumerate(ks, 1):
                label = f"Seed {a.seed} | student {index}/{len(ks)} | {k}"
                name = f"S7_{k}_news_s{a.seed}"
                if name in R.done:
                    log("Reusing saved result", name)
                    continue
                seeds = os.environ.get("MUSE_RUN_SEEDS", str(a.seed)).split()
                remaining = sum(f"S7_{teacher}_news_s{seed}" not in R.done
                                for seed in seeds for teacher in ks)
                if os.environ.get("MUSE_STUDENT_TIMES"):
                    label += f" | Run ETA {run_estimate(remaining)}"
                started = monotonic()
                student7(R, name, T[k], a.seed, C.hold_train, label)
                record_student(monotonic() - started)
    except Exception as e:
        import traceback; log("FAILED job", repr(e)[:300]); traceback.print_exc()
        raise SystemExit(1)
    log("WORKER DONE", a.job, a.worker)


if __name__ == "__main__":
    main()
