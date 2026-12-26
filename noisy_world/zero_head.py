"""Helper head with a third answer. a = trust * sign; the sign is the head of pairs.py, trust starts at 0.95 for every row.
Loss: sum |g_i g_j| (s_ij - a_i a_j)^2 / sum |g_i g_j|, s_ij = sign(g_i g_j). When agreement cannot be predicted (coins) the best a is 0."""
import math,torch,torch.nn as nn
from pairs import Head,FD
from common import auc
TR0=.95; I,J=torch.triu_indices(4,4,1); CAT=('мон_стар','мон_нов','спор_стар','спор_нов','ясные')
class ZHead(Head):
    def __init__(s,seed,H=32):
        super().__init__(seed,H); st=torch.get_rng_state(); torch.manual_seed(seed+10000)
        s.tr=nn.Sequential(nn.Linear(FD,H),nn.GELU(),nn.Linear(H,1)); torch.set_rng_state(st)
        with torch.no_grad(): s.tr[2].weight.zero_(); s.tr[2].bias.fill_(math.log(TR0/(1-TR0)))
    def trust(s,f): return torch.sigmoid(s.tr(f.detach())[...,0])
    def sign(s,f): return super().t(f)
    def batch_t(s,f,q): return s.trust(f)*super().batch_t(f,q)
    def t(s,f): return s.trust(f)*s.sign(f)
def zero_loss(a,g):
    p=g[:,I]*g[:,J]; w=p.abs(); return (w*(torch.sign(p)-a[:,I]*a[:,J])**2).sum()/w.sum().clamp(min=1e-9)
def masks(EW,n=20000):
    c=EW.coin[:n]; k=EW.cont[:n]; z=c==0; return dict(zip(CAT,(c==1,c==2,z&k[:,0],z&k[:,1],z&~k[:,0]&~k[:,1])))
def measure(head,f,EW,n=20000):
    """На 20 000 отложенных рядов: среднее |a|, доверие и |знак| по родам рядов; AUC вида старого и нового спора по a и по одному знаку; отделяет ли |a| новый спор от монеток."""
    with torch.no_grad():
        S=head.sign(f) if isinstance(head,ZHead) else head.t(f); T=head.trust(f) if isinstance(head,ZHead) else torch.ones_like(S); a=S*T; M=masks(EW,n); y=EW.y[:n]
        mo=M['мон_стар']|M['мон_нов']; nn_=M['спор_нов']; b=mo|nn_
        return dict(a={k:float(a[m].abs().mean()) for k,m in M.items()},дов={k:float(T[m].mean()) for k,m in M.items()},зн={k:float(S[m].abs().mean()) for k,m in M.items()},
            вид=dict(стар=auc(a[M['спор_стар']],y[M['спор_стар'],2]),нов=auc(a[nn_],y[nn_,4])),вид_зн=dict(стар=auc(S[M['спор_стар']],y[M['спор_стар'],2]),нов=auc(S[nn_],y[nn_,4])),
            отдел=auc(a[b].abs(),nn_[b]))
