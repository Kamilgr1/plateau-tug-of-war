"""Two versions of the head with a third answer. H0 ("Н0", used in the article): the zero point and the spread of the sign are weighted by trust,
so rows the head has gone silent on no longer shift the zero. HP ("НР"): trust and sign are trained by separate losses."""
import torch
from pairs import pair_w,pair_loss
from zero_head import ZHead,zero_loss,masks,CAT
EPS=1e-9
def parts(h,f,g):
    """Доверие и знак на пачке, ноль и разброс с весом доверия; q — веса нуля."""
    T=h.trust(f); q=pair_w(T.detach()*g)+EPS; return T,super(ZHead,h).batch_t(f,q),q
def loss_n0(T,S,g): return zero_loss(T*S,g)
def loss_nr(T,S,g): return zero_loss(T*S.detach(),g)+pair_loss(S,T.detach()*g)
def sides(h,f,EW,n=20000):
    """Среднее a со знаком по двум видам каждого спора: [вид с y=1, вид с y=0]. Новый: пик, впадина."""
    M=masks(EW,n); y=EW.y[:n]
    with torch.no_grad(): a=h.t(f)
    return {k:[float(a[M['спор_'+k]&(y[:,q]==v)].mean()) for v in (1,0)] for k,q in (('стар',2),('нов',4))}
