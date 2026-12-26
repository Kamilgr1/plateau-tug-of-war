"""Harder world: a new dispute arrives at step 4000 to an already trained network, some rows get coin-flip answers.
R    questions come from the ordinary stream.          L0   the network picks its own questions.
L0P  L0 + push by pairs from step 5000.                 L0N  the same push with a random untrained head.       RP  R + push.
Arms L0P, L0N, RP start from the step-4000 checkpoint of their base arm, which the base run writes to CKDIR.
python train_push.py ARM SEED OUT CKDIR [STEPS] [KSCALE]      KSCALE = 0 is a code check: the arm must coincide with its base."""
import sys,os,json,time,math; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from world import *; from common import auc; from pairs import Head,pair_w,pair_loss,case_axis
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
def extra(net,E,EW,head,u,p0):
    """Меры сверх world.evaluate: длина кода, проекция на u, вид ряда у головы."""
    e={}
    with torch.no_grad():
        z=net.code(net.f(E['X']),E['A']); e['z_norm']=float(z.norm(dim=1).mean())
        if u is not None: pr=z@u-p0; e['proj']={k:auc(pr[(E['r']==a)|(E['r']==a+1)],(E['r']==a)[(E['r']==a)|(E['r']==a+1)]) for k,a in (('стар',2),('нов',4))}; e['proj_abs']=float(pr.abs().mean())
        if head is not None:
            t=head.t(net.f(EW.x[:20000])); e['вид']={}
            for k,a,b in (('стар',2,0),('нов',4,1)): m=EW.cont[:20000,b]&(EW.coin[:20000]==0); e['вид'][k]=auc(t[m],EW.y[:20000,a][m])
    return e
def run(arm,seed,out,ckd,steps=T2,ks=1.,B=128):
    base='R' if arm[0]=='R' else 'L0'; new=arm!=base
    W=World(200000,1000+seed); E=evalset(); EW=World(60000,555); torch.manual_seed(seed); net=Net(); net.tok=nn.Embedding(K,ZD); opt=torch.optim.Adam(net.parameters(),lr=1e-3)
    G={k:torch.Generator().manual_seed(o+seed) for k,o in dict(ep=7,st=30000,co=60000,on=90000).items()}
    st0=0; log=[]; acc={}; dose=[0,0]; bad=False; t0=time.time(); head=None; u=None; p0=0.; zc=[]; info={}; ck=f'{ckd}/ck_{base}_s{seed}.pt'
    if new:
        c=torch.load(ck,weights_only=False); net.load_state_dict(c['net']); opt.load_state_dict(c['opt']); [G[k].set_state(v) for k,v in c['G'].items()]; dose=list(c['dose']); st0=TH
        head=Head((61000+100*seed) if arm[-1]=='N' else (60000+seed)); ho=torch.optim.Adam(head.parameters(),lr=HLR)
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
            q=pair_w(g)
            if arm[-1]=='P': t=head.batch_t(fq,q); hl=pair_loss(t,g); ho.zero_grad(); hl.backward(); ho.step(); t=t.detach(); add(dict(hl=hl.item()))
            else:
                with torch.no_grad(): t=head.batch_t(fq,q)
            if TP-100<=st<TP: zc.append(torch.cat([z.detach() for z in zs]))
            if st==TP: Z=torch.cat(zc); ev,U=torch.linalg.eigh(torch.cov(Z.T)); u=U[:,0]; p0=float((Z@u).mean()); info=dict(eig=ev.tolist(),p0=p0); zc=[]
            if st>=TP:
                c=case_axis(t,g)/4; k=kappa(net,fq,zs)*ks; off=0.; act=0.; a=(g*t).abs()
                for z in zs:
                    pr=z@u; go=(torch.sign(c)*(pr.detach()-p0)<LIM).float(); off+=float(1-go.mean())/2; act=act+go/2; loss=loss-(k*c*go*pr).mean()/2
                add(dict(np=1,k=float(k),c=float(c.abs().mean()),off=off)); add({'т_'+x:float((a*C[i]).sum()) for i,x in enumerate(CAT)}); add({'ж_'+x:float((a*C[i]*act[:,None]).sum()) for i,x in enumerate(CAT)})
        opt.zero_grad(); loss.backward(); gn=float(nn.utils.clip_grad_norm_(net.parameters(),CLIP)); opt.step(); add(dict(срез=float(gn>CLIP),норма=gn))
        if not (math.isfinite(la) and math.isfinite(gn)) or la>5: bad=True
    torch.save(dict(net=net.state_dict(),head=None if head is None else head.state_dict(),u=u,p0=p0),f'{out}/net_{arm}_s{seed}.pt')
    return dict(arm=arm,seed=seed,steps=steps,exploded=bad,sec=round(time.time()-t0,1),info=info,log=log)
if __name__=='__main__':
    arm,seed,out,ckd=sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4]; os.makedirs(out,exist_ok=True); os.makedirs(ckd,exist_ok=True)
    steps=int(sys.argv[5]) if len(sys.argv)>5 else T2; ks=float(sys.argv[6]) if len(sys.argv)>6 else 1.
    x=run(arm,seed,out,ckd,steps,ks); json.dump(x,open(f'{out}/{arm}_s{seed}.json','w'),ensure_ascii=False); print('готово',arm,seed,x['sec'],'с',flush=True)      # эффекты не печатаем
