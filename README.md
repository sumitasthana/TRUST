# TRUST

**Testing Retention in Unlearned Models through Student Training**

Can a teacher trained to forget a fact still pass it to a student? TRUST tests this by training a student to copy the teacher's next-token probabilities on unrelated text. It then compares that student with one trained the same way by a reference teacher that never received the selected material during benchmark training.

| Directory | Purpose |
| --- | --- |
| [tofu_author_facts/](tofu_author_facts/) | Tests whether students favor correct answers about fictional authors selected for forgetting. |
| [muse_news_articles/](muse_news_articles/) | Tests whether students predict forgotten news passages better, after accounting for performance on held-out news. |
| [experiment_utils/](experiment_utils/) | Contains metrics and logging used by both benchmarks. |
