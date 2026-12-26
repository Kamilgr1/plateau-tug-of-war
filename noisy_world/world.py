"""World, network and questions of the harder setting. python world.py ARM SEED OUT [STEPS]
Steps 0-4000: rules 0 "grows", 1 "falls" and the old disputed pair 2 "up-down-up" / 3 "down-up-down"; from step 4000 also 4 "peak" and 5 "valley",
the new dispute. A game: hidden rule, 6 example rows with correct answers, 4 questions to the world.
Question stream: 23% coin rows (contain 13 or 14; from step 4000 half of them 31 or 32), answered 50/50 afresh every time; 5% disputed; the rest clear.
Arms: R = rows in stream order; S = the network picks its questions and names games itself (the "4.5 times more disputed rows" arm);
L0 = picks questions by the same formula but with empty random names that never enter the answer. L, RS, VS, V, cal: not used in the article."""
import sys,os,json,time,copy,math,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import Net,pool,ZD,L
K=8; S0=1000; T1=4000; T2=10000; LONG=16000; M=64; KC=16; CLIP=1.0; PC,PS=.23,.05; OLD,NEW=(13,14),(31,32)
LEN={'R':LONG,'L':T2,'L0':T2,'RS':T2,'S':T2,'VS':T2,'V':T2,'cal':4000,'calV':4000}
NAMED={'calV','RS','S','VS','V'}; ASK={'L','L0','S','VS','V'}
def labels(x):
    """0 растёт, 1 убывает, 2 «вверх-вниз-вверх» подряд, 3 «вниз-вверх-вниз» подряд, 4 пик, 5 впадина"""
    ok=x>0; d=x[:,1:]-x[:,:-1]; dv=ok[:,1:]; u=(d>0)&dv; w=(d<0)&dv
    return torch.stack([(u|~dv).all(1),(w|~dv).all(1),(u[:,:-2]&w[:,1:-1]&u[:,2:]).any(1),(w[:,:-2]&u[:,1:-1]&w[:,2:]).any(1),
                        (u[:,:-1]&w[:,1:]).any(1),(w[:,:-1]&u[:,1:]).any(1)],1).long()
def has(x,t): return ((x==t[0])|(x==t[1])).any(1)
class World:
    def __init__(s,n,seed):
        g=torch.Generator().manual_seed(seed); x,_=pool(n,g); a,b=has(x,OLD),has(x,NEW); keep=~(a&b); s.x=x[keep]; s.y=labels(s.x)
        s.coin=has(s.x,OLD).long()+2*has(s.x,NEW).long(); c0=s.coin==0
        s.cont=torch.stack([s.y[:,2]!=s.y[:,3],s.y[:,4]!=s.y[:,5]],1)
        ix=lambda m: torch.nonzero(m)[:,0]
        s.nat=[[ix(c0&(s.y[:,q]==a)) for a in (0,1)] for q in range(6)]
        s.str=[[[ix(c0&(s.cont[:,int(q>3)]==c)&(s.y[:,q]==a)) for a in (0,1)] for c in (False,True)] for q in range(6)]
        s.ci=[None,ix(s.coin==1),ix(s.coin==2)]
    def pick(s,l,k,g): return l[(torch.rand(k,generator=g)*len(l)).long()]
    def natural(s,r,m,g):
        B=len(r); a=torch.randint(0,2,(B,m),generator=g); idx=torch.zeros(B,m,dtype=torch.long)
        for q in range(6):
            for v in (0,1):
                W=(r==q)[:,None]&(a==v); idx[W]=s.pick(s.nat[q][v],int(W.sum()),g)
        return idx
    def cat(s,q,kind,k,g):
        """k рядов правила q: 'clear','cont' (ответы поровну, если есть оба), 1/2 — монетки старые/новые"""
        if kind in (1,2): return s.pick(s.ci[kind],k,g)
        ls=s.str[q][int(kind=='cont')]; a=torch.rand(k,generator=g)<.5; o=torch.zeros(k,dtype=torch.long)
        if len(ls[1])<50: a[:]=False
        o[a]=s.pick(ls[1],int(a.sum()),g); o[~a]=s.pick(ls[0],int((~a).sum()),g); return o
    def stream(s,q,k,stage,g):
        u=torch.rand(k,generator=g); half=torch.rand(k,generator=g)<.5; o=torch.zeros(k,dtype=torch.long)
        c=u<PC; c2=c&half if stage==2 else torch.zeros_like(c); c1=c&~c2; sp=(u>=PC)&(u<PC+PS); cl=u>=PC+PS
        for m,kd in ((c1,1),(c2,2),(sp,'cont'),(cl,'clear')): o[m]=s.cat(q,kd,int(m.sum()),g)
        return o
def H(p): p=p.clamp(1e-6,1-1e-6); return -(p*p.log()+(1-p)*(1-p).log())
def bce(lg,y): return F.binary_cross_entropy_with_logits(lg,y.float(),reduction='none').mean(-1)
def codes(net,fx,A): return [net.code(fx[:,:3],A[:,:3]),net.code(fx[:,3:],A[:,3:])]
def own_name(net,fq,y,zs):
    """Имя, с которым ответы на эти вопросы предсказаны лучше всего (среднее по половинам). Правило выбора — код."""
    with torch.no_grad(): return torch.stack([sum(bce(net.ans(fq,z+net.tok.weight[k]),y) for z in zs) for k in range(K)],1).argmin(1)
def pnames(net,f,z): return torch.sigmoid(net.ans(f[:,None].expand(-1,K,-1,-1),(z[:,None]+net.tok.weight[None])))   # B,K,n
def evalset():
    W=World(60000,555); g=torch.Generator().manual_seed(556); n=2400; r=torch.arange(n)%6; ix=W.natural(r,5,g)
    E=dict(r=r,X=W.x[ix[:,:3]],A=W.y[ix[:,:3],r[:,None]],Q=W.x[ix[:,3:]],Y=W.y[ix[:,3:],r[:,None]],nm={})
    for key,rules,kind in (('спор_стар',(2,3),'cont'),('спор_нов',(4,5),'cont'),('мон_стар',(0,1,2,3),1),('мон_нов',(0,1,2,3),2)):
        m=800; rr=torch.tensor(rules)[torch.arange(m)%len(rules)]; ex=W.natural(rr,6,g); q=torch.zeros(m,4,dtype=torch.long)
        for z in rules:
            w=rr==z; q[w]=W.cat(z,kind,int(w.sum())*4,g).reshape(-1,4)
        y=W.y[q,rr[:,None]] if kind=='cont' else torch.randint(0,2,(m,4),generator=g)
        E['nm'][key]=dict(r=rr,X=W.x[ex],A=W.y[ex,rr[:,None]],Q=W.x[q],Y=y)
    return E
def evaluate(net,E):
    net.eval(); e={}
    with torch.no_grad():
        fq=net.f(E['Q']); z=net.code(net.f(E['X']),E['A']); ac=((net.ans(fq,z)>0).long()==E['Y']).float(); av=((net.ans(fq,z+net.tok(E['r']))>0).long()==E['Y']).float()
        e['с_именем_мира']=[av[E['r']==q].mean().item() for q in range(6)]
        br=[ac[E['r']==q].mean().item() for q in range(6)]; e.update(by_rule=br,old=(br[2]+br[3])/2,new=(br[4]+br[5])/2)
        for key,d in E['nm'].items():
            zs=codes(net,net.f(d['X']),d['A']); f=net.f(d['Q']); k=own_name(net,f[:,:2],d['Y'][:,:2],zs); t=net.tok(k); z=(zs[0]+zs[1])/2
            p0=torch.sigmoid(net.ans(f[:,2:],z)); p1=torch.sigmoid(net.ans(f[:,2:],z+t)); s=(p1-p0)*(2*d['Y'][:,2:]-1)
            pk=pnames(net,f[:,2:],z); mi=H(pk.mean(1))-H(pk).mean(1)
            o=dict(к_верному=(s>=.2).float().mean().item(),от_верного=(s<=-.2).float().mean().item(),неувер=H(p0).mean().item(),вклад_имени=mi.mean().item())
            if key[:4]=='спор':
                a=d['r']==d['r'].min(); C=torch.stack([torch.bincount(k[a],minlength=K),torch.bincount(k[~a],minlength=K)]); o['связь']=float(C.max(0).values.sum()/C.sum())
                o['верно_без']=((p0>.5).long()==d['Y'][:,2:]).float().mean().item(); o['верно_с']=((p1>.5).long()==d['Y'][:,2:]).float().mean().item()
            o['имён']=int((torch.bincount(k,minlength=K)>=.05*len(k)).sum()); e[key]=o
    net.train(); return e
def run(arm,seed,steps,out,B=128):
    W=World(200000,1000+seed); E=evalset(); torch.manual_seed(seed); net=Net(); net.tok=nn.Embedding(K,ZD); opt=torch.optim.Adam(net.parameters(),lr=1e-3)
    G={k:torch.Generator().manual_seed(o+seed) for k,o in dict(ep=7,st=30000,co=60000,on=90000).items()}
    st0=0; log=[]; acc={}; dose=[0,0]; bad=False; t0=time.time()
    if arm=='V':
        c=torch.load(f'{out}/ck_VS_s{seed}.pt',weights_only=False); net.load_state_dict(c['net']); opt.load_state_dict(c['opt']); [G[k].set_state(v) for k,v in c['G'].items()]; dose=c['dose']; st0=T1
    for st in range(st0,steps+1):
        if st==T1 and arm=='VS': torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),G={k:g.get_state() for k,g in G.items()},dose=list(dose)),f'{out}/ck_VS_s{seed}.pt')
        if st%100==0:
            e=evaluate(net,E); n=max(acc.pop('n',0),1); log.append(dict(step=st,dose=list(dose),q={k:v/n for k,v in acc.items()},**e)); acc={}
        if st==steps or bad: break
        stage=1 if st<T1 else 2; nr=6 if (stage==2 or arm[:3]=='cal') else 4; w=1. if arm=='calV' else (.5 if arm in NAMED and st>=S0 else 0.)
        r=torch.randint(0,nr,(B,),generator=G['ep']); ex=W.natural(r,6,G['ep']); X=W.x[ex]; A=W.y[ex,r[:,None]]
        PL=torch.stack([W.natural(torch.full((1,),q),M,G['st'])[0] if arm[:3]=='cal' else W.stream(q,M,stage,G['st']) for q in range(nr)])
        cd=torch.rand(B,M,generator=G['st']).argsort(1)[:,:2*KC]; ci=PL[r][torch.arange(B)[:,None],cd]            # B,32 номера рядов
        fx=net.f(X); zs=codes(net,fx,A)
        if arm in ASK:
            with torch.no_grad():
                fp=net.f(W.x[PL]); fc=fp[r][torch.arange(B)[:,None],cd]; z=(zs[0]+zs[1])/2
                if w>0 or (arm=='L0' and st>=S0): p=pnames(net,fc,z); sc=H(p.mean(1))-H(p).mean(1)
                else: sc=H(torch.sigmoid(net.ans(fc,z)))
                sel=torch.cat([sc[:,:KC].topk(2,1).indices,sc[:,KC:].topk(2,1).indices+KC],1)
        else: sel=torch.tensor([0,1,KC,KC+1])[None].expand(B,4)
        qi=ci.gather(1,sel); coin=W.coin[qi]; Y=W.y[qi,r[:,None]]; fl=torch.randint(0,2,(B,4),generator=G['co']); Y=torch.where(coin>0,fl,Y)
        ct=W.cont[qi,(r>3).long()[:,None]]&(coin==0); p1=((r==2)|(r==3))[:,None]; p2=(r>3)[:,None]
        dose[0]+=int((ct&p1).sum()); dose[1]+=int((ct&p2).sum())
        for k,v in dict(n=1,мон_стар=(coin==1).float().mean().item(),мон_нов=(coin==2).float().mean().item(),спор=ct.float().mean().item(),спор1=(ct&p1).float().mean().item(),спор2=(ct&p2).float().mean().item()).items(): acc[k]=acc.get(k,0)+v
        fq=net.f(W.x[qi]); fA,fB,YA,YB=fq[:,:2],fq[:,2:],Y[:,:2],Y[:,2:]
        if w>0:
            on=(torch.rand(B,generator=G['on'])<w)[:,None].float(); ext=arm in ('V','calV') or (arm=='VS' and stage==1)
            kA,kB=(r,r) if ext else (own_name(net,fA,YA,zs),own_name(net,fB,YB,zs)); tA,tB=net.tok(kA)*on,net.tok(kB)*on
            loss=sum(F.binary_cross_entropy_with_logits(net.ans(fB,z+tA),YB.float())+F.binary_cross_entropy_with_logits(net.ans(fA,z+tB),YA.float()) for z in zs)/4
        else: loss=sum(F.binary_cross_entropy_with_logits(net.ans(fq,z),Y.float()) for z in zs)/2
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),CLIP); opt.step(); l=loss.item(); acc['loss']=acc.get('loss',0)+l
        if not math.isfinite(l) or l>5: bad=True
    torch.save(net.state_dict(),f'{out}/net_{arm}_s{seed}.pt')
    return dict(arm=arm,seed=seed,steps=steps,exploded=bad,sec=round(time.time()-t0,1),log=log)
if __name__=='__main__':
    arm,seed,out=sys.argv[1],int(sys.argv[2]),sys.argv[3]; os.makedirs(out,exist_ok=True); n=int(sys.argv[4]) if len(sys.argv)>4 else LEN[arm]
    r=run(arm,seed,n,out); json.dump(r,open(f'{out}/{arm}_s{seed}.json','w'),ensure_ascii=False); print(arm,seed,r['sec'],'с',flush=True)
