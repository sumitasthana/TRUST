# MUSE-News 7B student experiment

From a Jupyter terminal on a CUDA-enabled RunPod GPU Pod, clone once into the persistent workspace and run the smoke test.

```bash
cd /workspace
git clone --filter=blob:none --sparse https://github.com/sumitasthana/TRUST.git
cd TRUST
git sparse-checkout set muse_news_articles experiment_utils
SMOKE=1 bash muse_news_articles/run_7b.sh
```

After `SMOKE_OK`, run `bash muse_news_articles/run_7b.sh`. For each of seeds 1 and 2, the launcher trains a Llama-2-7B student from each of four teachers: the full model, the retrained reference, and two unlearned models. Detailed results go to `/workspace/ou/muse2/res_w1.jsonl`. Each launch saves its logs and summary tables under `/workspace/ou/muse2/runs/`.

Reuse the checkout when you reattach the same volume. Run `git pull --ff-only` between experiments to get updates, or `git sparse-checkout add tofu_author_facts` to include the TOFU scripts.
