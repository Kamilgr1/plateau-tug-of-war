"""Shared definitions for the observer scripts (same world and stream as train_push.py)."""
import sys,os,json,time,math; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from world import *; from common import auc; from pairs import Head,pair_w,pair_loss,case_axis; from zero_head import ZHead,zero_loss,measure
TH,TP,LIM,HLR=4000,5000,4.,1e-3; I,J=torch.triu_indices(4,4,1); CAT=('мон_стар','мон_нов','спор_стар','спор_нов','ясные')
def kappa(net,fq,zs):
    v=[]
    for z in zs:
        ze=z.detach()[:,None,:].expand(*fq.shape[:-1],ZD).clone().requires_grad_(True); l=net.out(torch.cat([fq.detach(),ze],-1)).sum(); v.append(torch.autograd.grad(l,ze)[0].norm(dim=-1).mean())
    return sum(v)/len(v)
def cats(coin,ct,r):
    """Род ряда в этом случае, пять непересекающихся; только для мер."""
    n=(r>3)[:,None]; m=[coin==1,coin==2,ct&~n,ct&n]; return torch.stack(m+[~(m[0]|m[1]|m[2]|m[3])])
def pair_counts(G,C):
    """Пары рядов внутри случая. Годная: оба ряда спорные для правила случая, |g·g'| ≥ 0,1 (знак у таких пар верен всегда)."""
    w=(G[:,I]*G[:,J]).abs(); s=w>=.1; co=C[0]|C[1]; o=C[2][:,I]&C[2][:,J]; n=C[3][:,I]&C[3][:,J]; m=co[:,I]|co[:,J]
    f=lambda x:float(x.sum()); return dict(п_нов=f(n),п_нов_год=f(n&s),п_стар=f(o),п_стар_год=f(o&s),п_мон_год=f(m&s),п_все_год=f(s),в_нов=f(w*n),в_стар=f(w*o),в_мон=f(w*m),в_все=f(w))
class PushMeter:
    """Сколько толчка доходит до весов. G = Gо + Gт (ответ и толчок), s = min(1, 1/|G|) — множитель обрезки.
    Копит: |Gт|, s|Gт|, s|Gо|, min(1, 1/|Gо|)|Gо|; и то же после Adam: шаг весов линеен по первому моменту, поэтому часть толчка в нём точна.
    шт — часть толчка в шаге весов; штб — она же, если бы обрезки не было (свой второй момент по необрезанным градиентам); ш — весь шаг."""
    def __init__(s,net,opt):
        s.P=[p for p in net.parameters()]; s.opt=opt; s.mp=s.mb=0.; s.vb=None
    def flat(s,L): return torch.cat([(torch.zeros_like(p) if l is None else l).reshape(-1) for p,l in zip(s.P,L)])
    def before(s,push):
        s.Gp=s.flat(torch.autograd.grad(push,s.P,retain_graph=True,allow_unused=True))
        if s.vb is None: s.vb=s.flat([s.opt.state[p]['exp_avg_sq'] if p in s.opt.state else None for p in s.P]).clone()
    def full(s): s.G=s.flat([p.grad for p in s.P]).clone()
    def after(s):
        o=s.opt.param_groups[0]; b1,b2=o['betas']; n=s.G.norm(); k=min(1.,CLIP/(float(n)+1e-6)); G0=s.G-s.Gp; n0=float(G0.norm()); np_=float(s.Gp.norm())
        t=max(float(q['step']) for q in s.opt.state.values()); c1,c2=1-b1**t,1-b2**t; s.mp=b1*s.mp+(1-b1)*k*s.Gp; s.mb=b1*s.mb+(1-b1)*s.Gp; s.vb=b2*s.vb+(1-b2)*s.G**2
        g=lambda n:s.flat([s.opt.state[p][n] if p in s.opt.state else None for p in s.P]); den=(g('exp_avg_sq')/c2).sqrt()+o['eps']; lr=o['lr']/c1
        return dict(Гт=np_,Гт_ср=k*np_,Го_ср=k*n0,Го_без=min(1.,CLIP/(n0+1e-6))*n0,шт=float((lr*s.mp/den).norm()),штб=float((lr*s.mb/((s.vb/c2).sqrt()+o['eps'])).norm()),ш=float((lr*g('exp_avg')/den).norm()),срез_без=float(n0>CLIP))
def extra(net,E,EW,head,u,p0):
    """Меры сверх world.evaluate: длина кода, проекция на u, вид ряда у головы."""
    e={}
    with torch.no_grad():
        z=net.code(net.f(E['X']),E['A']); e['z_norm']=float(z.norm(dim=1).mean())
        if u is not None: pr=z@u-p0; e['proj']={k:auc(pr[(E['r']==a)|(E['r']==a+1)],(E['r']==a)[(E['r']==a)|(E['r']==a+1)]) for k,a in (('стар',2),('нов',4))}; e['proj_abs']=float(pr.abs().mean())
        if head is not None:
            t=head.t(net.f(EW.x[:20000])); e['вид']={}
            for k,a,b in (('стар',2,0),('нов',4,1)): m=EW.cont[:20000,b]&(EW.coin[:20000]==0); e['вид'][k]=auc(t[m],EW.y[:20000,a][m])
            if isinstance(head,ZHead): e['ноль']=measure(head,net.f(EW.x[:20000]),EW)
    return e
def run(arm,seed,out,ckd,steps=T2,ks=1.,B=128):
    base='L0'; new=True; kind=arm[-1]; assert arm in ('L0P','L0V','L0B','L0T','L0D')
    W=World(200000,1000+seed); E=evalset(); EW=World(60000,555); torch.manual_seed(seed); net=Net(); net.tok=nn.Embedding(K,ZD); opt=torch.optim.Adam(net.parameters(),lr=1e-3)
    G={k:torch.Generator().manual_seed(o+seed) for k,o in dict(ep=7,st=30000,co=60000,on=90000).items()}
    st0=0; log=[]; acc={}; dose=[0,0]; bad=False; t0=time.time(); head=None; u=None; p0=0.; zc=[]; info={}; ck=f'{ckd}/ck_{base}_s{seed}.pt'
    if new:
        c=torch.load(ck,weights_only=False); net.load_state_dict(c['net']); opt.load_state_dict(c['opt']); [G[k].set_state(v) for k,v in c['G'].items()]; dose=list(c['dose']); st0=TH
        head=None if kind=='V' else ZHead(60000+seed) if kind=='D' else Head(60000+seed); ho=None if head is None else torch.optim.Adam(head.parameters(),lr=HLR); PM=PushMeter(net,opt)
    def add(d):
        for k,v in d.items(): acc[k]=acc.get(k,0)+v
    for st in range(st0,steps+1):
        if st==T1 and not new: torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),G={k:g.get_state() for k,g in G.items()},dose=list(dose)),ck)
        if st%100==0:
            n=max(acc.get('n',0),1); e=dict(step=st,dose=list(dose),acc=acc)
            if new or st%500==0: e.update(evaluate(net,E))
            if st>=TH and (new or st%500==0): e.update(extra(net,E,EW,head,u,p0))
            log.append(e); acc={}
        if st==steps or bad: break
        stage=1 if st<T1 else 2; nr=6 if stage==2 else 4
        r=torch.randint(0,nr,(B,),generator=G['ep']); ex=W.natural(r,6,G['ep']); X=W.x[ex]; A=W.y[ex,r[:,None]]
        PL=torch.stack([W.stream(q,M,stage,G['st']) for q in range(nr)])
        cd=torch.rand(B,M,generator=G['st']).argsort(1)[:,:2*KC]; ci=PL[r][torch.arange(B)[:,None],cd]
        fx=net.f(X); zs=codes(net,fx,A)
        if base=='L0':
            with torch.no_grad():
                fp=net.f(W.x[PL]); fc=fp[r][torch.arange(B)[:,None],cd]; z=(zs[0]+zs[1])/2
                if st>=S0: p=pnames(net,fc,z); sc=H(p.mean(1))-H(p).mean(1)
                else: sc=H(torch.sigmoid(net.ans(fc,z)))
                sel=torch.cat([sc[:,:KC].topk(2,1).indices,sc[:,KC:].topk(2,1).indices+KC],1)
        else: sel=torch.tensor([0,1,KC,KC+1])[None].expand(B,4)
        qi=ci.gather(1,sel); coin=W.coin[qi]; Y=W.y[qi,r[:,None]]; fl=torch.randint(0,2,(B,4),generator=G['co']); Y=torch.where(coin>0,fl,Y)
        ct=W.cont[qi,(r>3).long()[:,None]]&(coin==0)&(r>1)[:,None]; C=cats(coin,ct,r); dose[0]+=int(C[2].sum()); dose[1]+=int(C[3].sum())
        fq=net.f(W.x[qi]); lg=[net.ans(fq,z) for z in zs]; loss=sum(F.binary_cross_entropy_with_logits(l,Y.float()) for l in lg)/2; la=loss.item()
        add(dict(n=1,loss=la)); add({'д_'+k:float(C[i].float().mean()) for i,k in enumerate(CAT)})
        if st>=TH:
            with torch.no_grad(): g=Y.float()-sum(torch.sigmoid(l) for l in lg)/2
            add(pair_counts(g,C))
        if new:
            if kind=='V': gg=g; t=(2.*W.y[qi,4]-1)*C[3]
            else:
                gg=g if kind in 'PD' else g*(coin==0) if kind=='B' else g*C[3]; q=pair_w(gg)+(0. if kind=='P' else 1e-9)
                t=head.batch_t(fq,q); hl=zero_loss(t,gg) if kind=='D' else pair_loss(t,gg); ho.zero_grad(); hl.backward(); ho.step(); t=t.detach(); add(dict(hl=hl.item()))
            if TP-100<=st<TP: zc.append(torch.cat([z.detach() for z in zs]))
            if st==TP: Z=torch.cat(zc); ev,U=torch.linalg.eigh(torch.cov(Z.T)); u=U[:,0]; p0=float((Z@u).mean()); info=dict(eig=ev.tolist(),p0=p0); zc=[]
            if st>=TP:
                c=case_axis(t,gg)/4; k=kappa(net,fq,zs)*ks; off=0.; act=0.; a=(gg*t).abs(); push=0.; bl=0.
                for z in zs:
                    pr=z@u; go=(torch.sign(c)*(pr.detach()-p0)<LIM).float(); off+=float(1-go.mean())/2; act=act+go/2; bl+=float((c.abs()*(1-go)).sum())/2; w=(k*c*go*pr).mean()/2; push=push-w; loss=loss-w
                add(dict(np=1,k=float(k),c=float(c.abs().mean()),off=off,c_случ=float((c!=0).float().mean()),c_выкл=bl/B)); PM.before(push); add({'г_'+x:float((g.abs()*C[i]).sum()) for i,x in enumerate(CAT)}); add({'т_'+x:float((a*C[i]).sum()) for i,x in enumerate(CAT)}); add({'ж_'+x:float((a*C[i]*act[:,None]).sum()) for i,x in enumerate(CAT)})
        opt.zero_grad(); loss.backward(); st>=TP and PM.full(); gn=float(nn.utils.clip_grad_norm_(net.parameters(),CLIP)); opt.step(); add(PM.after()) if st>=TP else None; add(dict(срез=float(gn>CLIP),норма=gn))
        if not (math.isfinite(la) and math.isfinite(gn)) or la>5: bad=True
    torch.save(dict(net=net.state_dict(),head=None if head is None else head.state_dict(),u=u,p0=p0),f'{out}/net_{arm}_s{seed}.pt')
    return dict(arm=arm,seed=seed,steps=steps,exploded=bad,sec=round(time.time()-t0,1),info=info,log=log)
if __name__=='__main__':
    arm,seed,out,ckd=sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4]; os.makedirs(out,exist_ok=True); os.makedirs(ckd,exist_ok=True)
    steps=int(sys.argv[5]) if len(sys.argv)>5 else T2; ks=float(sys.argv[6]) if len(sys.argv)>6 else 1.
    x=run(arm,seed,out,ckd,steps,ks); json.dump(x,open(f'{out}/{arm}_s{seed}.json','w'),ensure_ascii=False); print('готово',arm,seed,x['sec'],'с',flush=True)      # эффекты не печатаем
