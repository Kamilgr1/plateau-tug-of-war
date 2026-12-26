"""Имя · спор виден в парах. Общие части шагов 0 и 1: тяга, голова вида ряда, потеря по парам, ось.
Тяга ряда g = y − σ(логит): насколько мир тянет ответ на этот ряд вверх (+) или вниз (−). Это минус градиент потери по логиту.
Вид ряда t(ряд) = tanh((u − m)/s), u — голова на признаках ряда f (128 чисел, градиент в f не идёт).
m, s — среднее и разброс u по рядам пачки с весом q_i = |g_i|·Σ_{j≠i}|g_j| (вес ряда в парах); вне учёбы — скользящие (0,99).
Нормировка нужна, чтобы голова не стартовала около t = 0: там градиент по t_i пропорционален t_j и сам гаснет.
Потеря по парам одного случая: − Σ_{i≠j} g_i g_j t_i t_j / Σ_{i≠j} |g_i g_j|. Номер правила сюда не входит."""
import torch,torch.nn as nn,torch.nn.functional as F
FD=128
def qtype(Q):
    """0 только пик, 1 только впадина, 2 оба, 3 ни того ни другого. Только для мер."""
    ok=Q>0; d=Q[...,1:]-Q[...,:-1]; dv=ok[...,1:]
    pk=((d[...,:-1]>0)&(d[...,1:]<0)&dv[...,1:]).any(-1); vl=((d[...,:-1]<0)&(d[...,1:]>0)&dv[...,1:]).any(-1)
    return torch.where(pk&~vl,0,torch.where(vl&~pk,1,torch.where(pk&vl,2,3)))
def pair_w(g):
    a=g.abs(); return a*(a.sum(-1,keepdim=True)-a)
class Head(nn.Module):
    def __init__(s,seed,H=32):
        super().__init__(); st=torch.get_rng_state(); torch.manual_seed(seed)          # чужой поток случайных чисел не трогаем
        s.net=nn.Sequential(nn.Linear(FD,H),nn.GELU(),nn.Linear(H,1)); torch.set_rng_state(st)
        s.register_buffer('m',torch.zeros(())); s.register_buffer('v',torch.ones(())); s.register_buffer('n',torch.zeros(()))
    def raw(s,f): return s.net(f.detach())[...,0]
    def batch_t(s,f,q):
        """t на пачке; заодно обновляет скользящие m и v."""
        u=s.raw(f); W=q.sum().clamp(min=1e-9); m=(q*u).sum()/W; v=(q*(u-m)**2).sum()/W+1e-8
        with torch.no_grad():
            s.n+=1; k=max(0.01,1/float(s.n)); s.m+=k*(m-s.m); s.v+=k*(v-s.v)
        return torch.tanh((u-m)/v.sqrt())
    def t(s,f): return torch.tanh((s.raw(f)-s.m)/s.v.sqrt())
def pair_loss(t,g):
    a=g*t; num=(a.sum(-1)**2-(a**2).sum(-1)).sum(); b=g.abs(); den=(b.sum(-1)**2-(b**2).sum(-1)).sum(); return -num/den.clamp(min=1e-9)
def tug(net,fq,Y,zs):
    with torch.no_grad(): return Y.float()-sum(torch.sigmoid(net.ans(fq,z)) for z in zs)/len(zs)
def case_axis(t,g): return (g*t).sum(-1)      # c = Σ тяга × вид; одно число на случай
