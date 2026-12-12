"""Metrics and logging shared by the TOFU and MUSE-News experiments."""
import re
import time


def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)


def fkl(lt, ls):
    """forward KL, mean over tokens: sum_v p_t (log p_t - log p_s). Both args are log-softmaxed."""
    return (lt.exp() * (lt - ls)).sum(-1).mean()


def lcs(a, b):
    if not a or not b: return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b): cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def words(s): return re.findall(r"[a-z0-9]+", s.lower())
