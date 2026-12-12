# Experiment code

Keep experiment code under `experiments/`. Group scripts by benchmark or research question. Put launchers, progress displays, and result reports alongside the experiment they support. Keep reusable code used by multiple experiments and its tests in `shared/`.

Show the run start time and estimated finish in US Eastern time (`America/New_York`, labeled EST or EDT). Keep the display compact. Label stage and whole-run estimates separately, and show pending until measurements support an estimate.

Rebuild the MUSE-News upload ZIP after changing any bundled file by running `python experiments/muse_news/build_bundle.py` from the repository root. The ZIP extracts into a single folder on RunPod.
