"""How hard, and in which direction, the world pulls the network on rows of different types while it is stuck.
Ordinary networks are retrained to step 2000 with the same random stream; the gradient of the answer loss with respect to the game code
is averaged over question rows of each type (only a peak / only a valley / both / neither), separately for peak games and valley games.
python pull_by_row_type.py OUT_JSON SEED [SEED ...]"""
import sys,os,json,numpy as np,torch,torch.nn.functional as F
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
import base_exp as exp
TYPES=['только пик','только впадина','оба','ни того ни другого']
def qtype(Q):
    _,y=None,None
    ok=Q>0; d=Q[...,1:]-Q[...,:-1]; dv=ok[...,1:]
    pk=((d[...,:-1]>0)&(d[...,1:]<0)&dv[...,1:]).any(-1); vl=((d[...,:-1]<0)&(d[...,1:]>0)&dv[...,1:]).any(-1)
    return torch.where(pk&~vl,0,torch.where(vl&~pk,1,torch.where(pk&vl,2,3)))
def probe(net,P):
    rg,Xg,Ag,Qg,Yg,tq=P
    with torch.no_grad(): zg=net.code(net.f(Xg),Ag); fq=net.f(Qg)
    out={}
    for t in range(5):
        m=(tq==t).float() if t<4 else torch.ones_like(tq,dtype=torch.float)
        z=zg.clone().requires_grad_(True); l=F.binary_cross_entropy_with_logits(net.ans(fq,z),Yg.float(),reduction='none')
        cnt=m.sum(1); ((l*m).sum(1)/cnt.clamp(min=1)).sum().backward(); G=z.grad; has=cnt>0
        gp,gv=G[(rg==2)&has].mean(0),G[(rg==3)&has].mean(0)
        out[TYPES[t] if t<4 else 'все вопросы']=dict(cos=float(F.cosine_similarity(gp,gv,0)),cancel=float((gp+gv).norm()/(gp.norm()+gv.norm())),
            len=float(G[has].norm(dim=1).mean()),len_pk=float(G[(rg==2)&has].norm(dim=1).mean()),len_vl=float(G[(rg==3)&has].norm(dim=1).mean()),
            mean_norm=float((gp.norm()+gv.norm())/2),n_pk=int(((rg==2)&has).sum()),n_vl=int(((rg==3)&has).sum()),
            share_q=float(m.sum()/m.numel()))
    net.zero_grad(set_to_none=True); return out
def run(seed,nq=2,B=128,stop=2000):
    torch.manual_seed(seed); D=Data(200000,1000+seed); E=exp.make_eval(nq); net=Net(); opt=torch.optim.Adam(net.parameters(),lr=1e-3)
    g=torch.Generator().manual_seed(7+seed)
    dg=Data(40000,558); rg=2+torch.arange(2000)%2; Xg,Ag=dg.draw(rg,3); Qg,Yg=dg.draw(rg,16); Qg,Yg=exp.dedup(dg,rg,Xg,Qg,Yg); P=(rg,Xg,Ag,Qg,Yg,qtype(Qg))
    res=[]
    for st in range(stop+1):
        if st%100==0:
            e,_=exp.evaluate(net,E)
            if st>=1500: res.append(dict(step=st,pv=e['pv'],g_cos_tz=e['g_cos'],types=probe(net,P)))
        if st==stop: break
        r=torch.randint(0,R,(B,),generator=g); X,A=D.draw(r,6); Q,Y=D.draw(r,2*nq); Q,Y=exp.dedup(D,r,X,Q,Y)
        on=(torch.rand(B,generator=g)<0); perm=torch.randperm(B,generator=g)
        fx=net.f(X); fq=net.f(Q); zs=[net.code(fx[:,:3],A[:,:3]),net.code(fx[:,3:],A[:,3:])]; loss=0
        for z in zs: loss=loss+F.binary_cross_entropy_with_logits(net.ans(fq,z),Y.float())/2
        opt.zero_grad(); loss.backward(); opt.step()
    return res
if __name__=='__main__':
    out=sys.argv[1]; R0={}
    for s in map(int,sys.argv[2:]):
        R0[s]=run(s); print(s,[(x['step'],round(x['pv'],3),round(x['types']['только пик']['cos'],3),round(x['types']['все вопросы']['cos'],3)) for x in R0[s]],flush=True)
    json.dump(R0,open(out,'w'),ensure_ascii=False)
