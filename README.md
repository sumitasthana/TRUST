# Unlearning experiments

Use one checkout on the pod's persistent `/workspace` volume. Each benchmark has its own directory. Both benchmarks import utilities from `shared/`.

## First MUSE-News run on a volume

Set `REPO_URL` to the experiment repository's clone URL before running these commands in the Jupyter terminal. A private repository requires read access from the pod.

```bash
cd /workspace
git clone --filter=blob:none --sparse "${REPO_URL:?Set REPO_URL to the clone URL}" unlearning-experiments
cd unlearning-experiments
git sparse-checkout set shared muse_news
SMOKE=1 bash muse_news/run_7b.sh
```

After `SMOKE_OK`, run `bash muse_news/run_7b.sh` for seeds 1 and 2. Full results are in `/workspace/ou/muse2/`. Smoke results are in `/workspace/ou_smoke/muse2/`. The launcher reuses completed student results by name. For comparable seeds, use the same code revision and saved teachers.

## Later runs

For an exact repeat, use the existing checkout. To use newly published changes, update between runs:

```bash
cd /workspace/unlearning-experiments
git pull --ff-only
git rev-parse --short HEAD
```

To add TOFU to the same checkout, run `git sparse-checkout add tofu`. Git keeps the shared utilities and the MUSE-News code. On a new pod, attach the same persistent volume to reuse the checkout, cached files and results.
