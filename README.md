# TRUST

**Testing Retention in Unlearned Models through Student Training**

Can a teacher trained to forget a fact still pass it to a student? TRUST tests this by training a student to copy the teacher's next-token probabilities on unrelated text. It then compares that student with one trained the same way by a reference teacher that never received the selected material during benchmark training.

| Directory | Experiment |
| --- | --- |
| [tofu/](tofu/) | Tests whether students favor correct answers about fictional authors selected for forgetting. |
| [muse_news/](muse_news/) | Tests whether students predict forgotten news passages better, after accounting for performance on held-out news. |
| [shared/](shared/) | Contains metrics and logging used by both benchmarks. |

## Run the MUSE-News 7B experiment

From a Jupyter terminal on a CUDA-enabled RunPod GPU Pod, clone once into the persistent workspace and run the smoke test.

```bash
cd /workspace
git clone --filter=blob:none --sparse https://github.com/sumitasthana/TRUST.git
cd TRUST
git sparse-checkout set muse_news shared
SMOKE=1 bash muse_news/run_7b.sh
```

After `SMOKE_OK`, run `bash muse_news/run_7b.sh`. For each of seeds 1 and 2, the launcher trains a Llama-2-7B student from each of four teachers: the full model, the retrained reference, and two unlearned models. Detailed results go to `/workspace/ou/muse2/res_w1.jsonl`. Each launch saves its logs and summary tables under `/workspace/ou/muse2/runs/`.

Reuse the checkout when you reattach the same volume. Run `git pull --ff-only` between experiments to get updates, or `git sparse-checkout add tofu` to include the TOFU scripts.
