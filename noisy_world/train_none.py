"""Harder world, helper that may answer "neither" (row type a = trust * sign; see heads.py and zero_head.py).
K = push from step 4500 with this helper; this is the article's "third answer" arm. M, MP: a cleaned stream on steps 4000-4500, not used in the article.
Starts from the L0 checkpoint written by train_push.py. python train_none.py ARM SEED OUT CKDIR [STEPS]"""
import sys,os,json,time,math; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from world import *; from common import auc; from pairs import Head,pair_w,pair_loss,case_axis; from zero_head import ZHead,measure; from heads import parts,loss_n0,sides
TH,TS,LIM,HLR=4000,4500,4.,1e-3; PSEL=float(os.environ.get('PSEL',.35)); TPS=dict(L0P=5000,K=4500,MP=4500,M=10**9); I,J=torch.triu_indices(4,4,1); CAT=('мон_стар','мон_нов','спор_стар','спор_нов','ясные')
def mother(W,q,k,g):
    p=PSEL if q>3 else PS; sp=torch.rand(k,generator=g)<p; o=torch.zeros(k,dtype=torch.long)
    for m,kd in ((sp,'cont'),(~sp,'clear')): o[m]=W.cat(q,kd,int(m.sum()),g)
    return o
def kappa(net,fq,zs):
    v=[]
    for z in zs:
        ze=z.detach()[:,None,:].expand(*fq.shape[:-1],ZD).clone().requires_grad_(True); l=net.out(torch.cat([fq.detach(),ze],-1)).sum(); v.append(torch.autograd.grad(l,ze)[0].norm(dim=-1).mean())
    return sum(v)/len(v)
def cats(coin,ct,r):
    n=(r>3)[:,None]; m=[coin==1,coin==2,ct&~n,ct&n]; return torch.stack(m+[~(m[0]|m[1]|m[2]|m[3])])
def pair_counts(G,C):
    """Пары рядов внутри случая. Годная: оба ряда спорные для правила случая, |g·g'| ≥ 0,1."""
    w=(G[:,I]*G[:,J]).abs(); s=w>=.1; co=C[0]|C[1]; o=C[2][:,I]&C[2][:,J]; n=C[3][:,I]&C[3][:,J]; m=co[:,I]|co[:,J]
    f=lambda x:float(x.sum()); return dict(п_нов=f(n),п_нов_год=f(n&s),п_стар=f(o),п_стар_год=f(o&s),п_мон_год=f(m&s),п_все_год=f(s),в_нов=f(w*n),в_стар=f(w*o),в_мон=f(w*m),в_все=f(w))
def extra(net,E,EW,MS,head,u,p0):
    e={}
    with torch.no_grad():
        z=net.code(net.f(E['X']),E['A']); e['z_norm']=float(z.norm(dim=1).mean()); f=net.f(EW.x[:20000])
        if u is not None: pr=z@u-p0; e['proj']={k:auc(pr[(E['r']==a)|(E['r']==a+1)],(E['r']==a)[(E['r']==a)|(E['r']==a+1)]) for k,a in (('стар',2),('нов',4))}
        if isinstance(head,ZHead):
            yn=EW.y[:20000,4][MS]; U=head.raw(f)[MS]; S=torch.tanh((U-head.m)/head.v.sqrt()); sd=sides(head,f,EW)
            e['гол']=dict(measure(head,f,EW),ст=sd['нов'],ст_стар=sd['стар'],ст_зн=[float(S[yn==v].mean()) for v in (1,0)],напр=auc(U,yn),m=float(head.m),s=float(head.v)**.5)
        else:
            t=head.t(f); e['вид']={k:auc(t[m],EW.y[:20000,a][m]) for k,a,b in (('стар',2,0),('нов',4,1)) for m in [EW.cont[:20000,b]&(EW.coin[:20000]==0)]}
    return e
def run(arm,seed,out,ckd,steps=T2,B=128,ev=True):
    TP=TPS[arm]; sel_on=arm in ('M','MP'); W=World(200000,1000+seed); E=evalset(); EW=World(60000,555); MS=(EW.coin[:20000]==0)&EW.cont[:20000,1]
    torch.manual_seed(seed); net=Net(); net.tok=nn.Embedding(K,ZD); opt=torch.optim.Adam(net.parameters(),lr=1e-3)
    c=torch.load(f'{ckd}/ck_L0_s{seed}.pt',weights_only=False); G={k:torch.Generator() for k in c['G']}; net.load_state_dict(c['net']); opt.load_state_dict(c['opt']); [G[k].set_state(v) for k,v in c['G'].items()]; dose=list(c['dose'])
    GS=torch.Generator().manual_seed(120000+seed); head=(Head if arm=='L0P' else ZHead)(60000+seed); ho=torch.optim.Adam(head.parameters(),lr=HLR)
    log=[]; acc={}; bad=False; t0=time.time(); u=None; p0=0.; zc=[]; info=dict(PSEL=PSEL,TP=TP)
    def add(d):
        for k,v in d.items(): acc[k]=acc.get(k,0)+v
    for st in range(TH,steps+1):
        if st%100==0:
            e=dict(step=st,dose=list(dose),acc=acc)
            if ev: e.update(evaluate(net,E)); e.update(extra(net,E,EW,MS,head,u,p0))
            log.append(e); acc={}
        if st in (TS,6000) and ev: torch.save(dict(net=net.state_dict(),head=head.state_dict(),u=u,p0=p0,G={k:v.get_state() for k,v in G.items()}),f'{out}/mid{st}_{arm}_s{seed}.pt')
        if st==steps or bad: break
        r=torch.randint(0,6,(B,),generator=G['ep']); ex=W.natural(r,6,G['ep']); X=W.x[ex]; A=W.y[ex,r[:,None]]
        PL=torch.stack([W.stream(q,M,2,G['st']) for q in range(6)]); cd=torch.rand(B,M,generator=G['st']).argsort(1)[:,:2*KC]
        if sel_on and st<TS: PL=torch.stack([mother(W,q,M,GS) for q in range(6)])
        ci=PL[r][torch.arange(B)[:,None],cd]; zs=codes(net,net.f(X),A)
        with torch.no_grad():
            fc=net.f(W.x[PL])[r][torch.arange(B)[:,None],cd]; p=pnames(net,fc,(zs[0]+zs[1])/2); sc=H(p.mean(1))-H(p).mean(1); sel=torch.cat([sc[:,:KC].topk(2,1).indices,sc[:,KC:].topk(2,1).indices+KC],1)
        qi=ci.gather(1,sel); coin=W.coin[qi]; Y=W.y[qi,r[:,None]]; fl=torch.randint(0,2,(B,4),generator=G['co']); Y=torch.where(coin>0,fl,Y)
        ct=W.cont[qi,(r>3).long()[:,None]]&(coin==0)&(r>1)[:,None]; C=cats(coin,ct,r); dose[0]+=int(C[2].sum()); dose[1]+=int(C[3].sum())
        fq=net.f(W.x[qi]); lg=[net.ans(fq,z) for z in zs]; loss=sum(F.binary_cross_entropy_with_logits(l,Y.float()) for l in lg)/2; la=loss.item()
        add(dict(n=1,loss=la)); add({'д_'+k:float(C[i].float().mean()) for i,k in enumerate(CAT)})
        with torch.no_grad(): g=Y.float()-sum(torch.sigmoid(l) for l in lg)/2
        add(pair_counts(g,C))
        if arm=='L0P': t=head.batch_t(fq,pair_w(g)+0.); hl=pair_loss(t,g)
        else: Tr,S,_=parts(head,fq,g); hl=loss_n0(Tr,S,g); t=Tr*S
        ho.zero_grad(); hl.backward(); ho.step(); t=t.detach(); add(dict(hl=hl.item()))
        if TP-100<=st<TP: zc.append(torch.cat([z.detach() for z in zs]))
        if st==TP: Z=torch.cat(zc); evl,U=torch.linalg.eigh(torch.cov(Z.T)); u=U[:,0]; p0=float((Z@u).mean()); info.update(eig=evl.tolist(),p0=p0); zc=[]
        if st>=TP:
            c=case_axis(t,g)/4; k=kappa(net,fq,zs); a=(g*t).abs()
            for z in zs: pr=z@u; go=(torch.sign(c)*(pr.detach()-p0)<LIM).float(); loss=loss-(k*c*go*pr).mean()/2
            add(dict(np=1,k=float(k),c=float(c.abs().mean()))); add({'т_'+x:float((a*C[i]).sum()) for i,x in enumerate(CAT)})
        opt.zero_grad(); loss.backward(); gn=float(nn.utils.clip_grad_norm_(net.parameters(),CLIP)); opt.step(); add(dict(срез=float(gn>CLIP),норма=gn))
        if not (math.isfinite(la) and math.isfinite(gn)) or la>5: bad=True
    if ev: torch.save(dict(net=net.state_dict(),head=head.state_dict(),u=u,p0=p0),f'{out}/net_{arm}_s{seed}.pt')
    return dict(arm=arm,seed=seed,steps=steps,exploded=bad,sec=round(time.time()-t0,1),info=info,log=log)
if __name__=='__main__':
    arm,seed,out,ckd=sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4]; os.makedirs(out,exist_ok=True); steps=int(sys.argv[5]) if len(sys.argv)>5 else T2
    x=run(arm,seed,out,ckd,steps); json.dump(x,open(f'{out}/{arm}_s{seed}.json','w'),ensure_ascii=False); print('готово',arm,seed,x['sec'],'с',flush=True)      # эффекты не печатаем
