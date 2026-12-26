"""Общее для опытов «Имя · кто растёт». Мир, данные и сеть взяты без изменений из name-as-expectation/code/exp.py
(pool, Data, Net, testset); добавлены только меры (AUC, расстояние пик–впадина, таблица имён)."""
import numpy as np,torch,torch.nn as nn,torch.nn.functional as F
torch.set_num_threads(1); L,V=10,50; R=4; ZD=8; NN=8
def pool(n,g):
    ln=torch.randint(3,L+1,(n,),generator=g); x=(torch.rand(n,V-1,generator=g).argsort(1)[:,:L]+1)
    j=torch.arange(L)[None]; ok=j<ln[:,None]; k=torch.randint(0,7,(n,),generator=g)
    big=torch.where(ok,x,10**6); up=big.sort(1).values; up=torch.where(ok,up,0); dn=torch.where(ok,x,-1).sort(1,descending=True).values; dn=torch.where(ok,dn,0)
    out=torch.where(ok,x,0)
    def swap(a):
        a=a.clone(); i=(torch.rand(n,generator=g)*(ln-1)).long(); b=torch.arange(n); t=a[b,i].clone(); a[b,i]=a[b,i+1]; a[b,i+1]=t; return a
    def bend(a,rev):
        s=a.clone(); c=(torch.rand(n,generator=g)*(ln-2)).long()+1; idx=torch.arange(L)[None].expand(n,L).clone()
        m=(idx>=c[:,None])&ok; ridx=torch.where(m,(c[:,None]+ln[:,None]-1-idx),idx); return s.gather(1,ridx)
    cand=[up,dn,swap(up),swap(dn),bend(up,0),bend(dn,1),out]
    for i,c in enumerate(cand): out=torch.where((k==i)[:,None],c,out)
    d=out[:,1:]-out[:,:-1]; dv=ok[:,1:]; inc=((d>0)|~dv).all(1); dec=((d<0)|~dv).all(1)
    pk=((d[:,:-1]>0)&(d[:,1:]<0)&dv[:,1:]).any(1); vl=((d[:,:-1]<0)&(d[:,1:]>0)&dv[:,1:]).any(1)
    return out,torch.stack([inc,dec,pk,vl],1).long()
class Data:
    def __init__(s,n,seed):
        s.g=torch.Generator().manual_seed(seed); s.x,s.y=pool(n,s.g); s.ix=[[torch.nonzero(s.y[:,r]==a)[:,0] for a in (0,1)] for r in range(R)]
    def draw(s,r,m):
        B=len(r); a=torch.randint(0,2,(B,m),generator=s.g); u=torch.rand(B,m,generator=s.g); idx=torch.zeros(B,m,dtype=torch.long)
        for q in range(R):
            for v in (0,1):
                M=(r==q)[:,None]&(a==v); l=s.ix[q][v]; idx[M]=l[(u[M]*len(l)).long()]
        return s.x[idx],a
class Net(nn.Module):
    def __init__(s,E=32,H=64):
        super().__init__(); s.e=nn.Embedding(V+1,E,padding_idx=0); s.c1=nn.Conv1d(E,H,5,padding=2); s.c2=nn.Conv1d(H,H,3,padding=1)
        s.ex=nn.Sequential(nn.Linear(2*H+1,H),nn.GELU(),nn.Linear(H,ZD)); s.out=nn.Sequential(nn.Linear(2*H+ZD,H),nn.GELU(),nn.Linear(H,1))
        s.tok=nn.Embedding(R,ZD); s.name=nn.Linear(ZD,NN)
    def f(s,x):
        sh=x.shape; x=x.reshape(-1,L); m=(x>0).float()[:,None]; h=F.gelu(s.c1(s.e(x).transpose(1,2)))*m; h=(h+F.gelu(s.c2(h)))*m
        return torch.cat([h.sum(2)/m.sum(2),(h-1e3*(1-m)).amax(2)],1).reshape(*sh[:-1],-1)
    def code(s,fx,a): return s.ex(torch.cat([fx,2.*a[...,None].float()-1],-1)).mean(-2)
    def ans(s,fq,z): return s.out(torch.cat([fq,z[...,None,:].expand(*fq.shape[:-1],ZD)],-1))[...,0]
def testset(n,seed):
    d=Data(40000,seed); r=torch.arange(n)%R; X,A=d.draw(r,3); Q,Y=d.draw(r,2); return r,X,A,Q,Y
MERGED=torch.tensor([0,1,2,2])            # слитое имя: растёт, убывает, прочее (пик и впадина одинаково)
def length_name(x): n=(x>0).sum(-1); return torch.bucketize(n,torch.tensor([5,8]),right=True)   # 3–5 → 0, 6–8 → 1, 9–10 → 2
def auc(s,y):
    """AUC по рангам: вероятность, что у случайного YES логит выше, чем у случайного NO."""
    s=s.flatten().double(); y=y.flatten().bool(); rk=torch.empty_like(s); o=s.argsort(); rk[o]=torch.arange(1,len(s)+1,dtype=torch.double)
    # средние ранги для равных
    u,inv=torch.unique(s,return_inverse=True)
    if len(u)<len(s): rk=torch.zeros(len(u),dtype=torch.double).index_add_(0,inv,rk)/torch.bincount(inv,minlength=len(u)).double(); rk=rk[inv]
    p=y.sum().item(); n=len(y)-p
    return float((rk[y].sum()-p*(p+1)/2)/(p*n)) if p and n else float('nan')
def zstats(z,r):
    """Прототипы правил; sep — ближайшие правила к разбросу; pv — пик против впадины к разбросу."""
    P=torch.stack([z[r==k].mean(0) for k in range(R)]); sd=torch.stack([z[r==k].std(0).norm() for k in range(R)]).mean()
    D=torch.cdist(P,P); return float((D+1e9*torch.eye(R)).min()/sd),float(D[2,3]/sd),P
def name_table(r,nm,K=NN):
    C=torch.zeros(R,K).index_put_((r,nm),torch.ones(len(r)),accumulate=True)/len(r)
    mi=float((C*((C+1e-12).log()-(C.sum(1,keepdim=True)+1e-12).log()-(C.sum(0,keepdim=True)+1e-12).log())).sum()/np.log(R)); return (C*R).tolist(),mi
