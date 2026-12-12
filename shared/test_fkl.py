"""fkl replaced 10 hand-rolled copies and 2 F.kl_div calls. Check it matches both. python test_fkl.py"""
import torch, torch.nn.functional as F
from experiment_common import fkl

torch.manual_seed(0)
t, s = torch.randn(4, 7, 50), torch.randn(4, 7, 50)
lt, ls = F.log_softmax(t, -1), F.log_softmax(s, -1)

got = fkl(lt, ls)
kld = F.kl_div(ls.reshape(-1, 50), lt.reshape(-1, 50), log_target=True, reduction="batchmean")
assert torch.allclose(got, kld, atol=1e-6), (got, kld)          # the F.kl_div form it replaced
assert torch.allclose(got, (lt.exp() * (lt - ls)).sum(-1).mean())  # the hand-rolled form it replaced
assert fkl(lt, lt).abs() < 1e-6                                   # KL(p||p) == 0
assert not torch.allclose(fkl(lt, ls), fkl(ls, lt))               # direction matters: fkl != rkl
print("ok", float(got))
