"""Base experiment: world stream, evaluation, ordinary training loop. A game has 6 example rows (two halves of 3) and 2*NQ questions.
The random stream is the same for all arms of a seed. Evaluation every 100 steps on testset(4000, 555).
Other arms of this file (names) belong to an earlier experiment and are not used in the article."""
import sys,os,json,time,numpy as np,torch,torch.nn.functional as F
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
NAME3=torch.tensor([0,0,1,2]); K=4
#        имя      начало окна
ARMS={'1':('none',0),'2':('alien',0),'3':('alien',1000),'4':('own',0),'5':('own',1000),'6':('own_shuf',1000),'7':('info',1000),
      # дополнение 24.12: 4б — своё имя с 0, полное окно до 1900; 3б — чужое имя с 1000, испорченное до связи плеча 5
      '4b':('own',0,1900),'3b':('alien_noisy',1000)}
def full_of(arm): return ARMS[arm][2] if len(ARMS[arm])>2 else 900
def wsched(st,s0,full=900): return 0. if st<s0 else (1. if st<s0+full else max(0.,(s0+full+1200-st)/1200))
# 3б: целевая связь = средняя связь своего имени плеча 5 (results/arm5_s*.json, шаги 1000, 1100, …, 3100), зафиксирована до прогона
L5=[0.520,0.527,0.529,0.539,0.553,0.576,0.610,0.648,0.686,0.722,0.751,0.770,0.777,0.786,0.782,0.789,0.793,0.797,0.802,0.811,0.811,0.811]
F_INF=0.695   # доля эпизодов пик/впадина, где среди 2 вопросов половины есть спорный ряд (обучающий поток)
def a_of(st):
    x=min(max((st-1000)/100,0),len(L5)-1); i=int(x); l=L5[i]+(L5[min(i+1,len(L5)-1)]-L5[i])*(x-i)
    return min(max(2*(l-0.5)/F_INF,0.),1.)
def disputed(Qh):
    ok=Qh>0; d=Qh[...,1:]-Qh[...,:-1]; dv=ok[...,1:]
    pk=((d[...,:-1]>0)&(d[...,1:]<0)&dv[...,1:]).any(-1); vl=((d[...,:-1]<0)&(d[...,1:]>0)&dv[...,1:]).any(-1)
    return (pk^vl).any(-1)
def noisy_name(r,Qh,a,gc):
    """Чужое имя, испорченное: у эпизода пик/впадина с хоть одним спорным рядом среди вопросов Qh — верное с вероятностью a,
    иначе монета между 1 и 2; без спорного ряда — монета. Прочим правилам — 0."""
    B=len(r); coin=1+torch.randint(0,2,(B,),generator=gc); keep=(torch.rand(B,generator=gc)<a)&disputed(Qh)
    return torch.where(r<2,torch.zeros_like(r),torch.where(keep,NAME3[r],coin))
def dedup(D,r,X,Q,Y,tries=50):
    """Перевыбрать вопросы, совпадающие с примером или с более ранним вопросом того же эпизода."""
    for _ in range(tries):
        allr=torch.cat([X,Q],1); m=X.shape[1]; eq=(allr[:,:,None,:]==allr[:,None,:,:]).all(-1)   # (B,n,n)
        tri=torch.tril(torch.ones(eq.shape[1],eq.shape[1],dtype=torch.bool),-1)
        bad=(eq&tri).any(2)[:,m:]
        if not bad.any(): return Q,Y
        b,j=torch.nonzero(bad,as_tuple=True); q,y=D.draw(r[b],1); Q=Q.clone(); Y=Y.clone(); Q[b,j]=q[:,0]; Y[b,j]=y[:,0]
    return Q,Y
def bce_ep(lg,y): return F.binary_cross_entropy_with_logits(lg,y.float(),reduction='none').mean(-1)
def choose(net,fq,y,zs):
    """Своё имя по ответам y: k с наименьшей потерей, среднее по половинам zs. Без градиента."""
    with torch.no_grad():
        Lk=torch.stack([sum(bce_ep(net.ans(fq,z+net.tok.weight[k]),y) for z in zs)/len(zs) for k in range(K)],1)
    return Lk.argmin(1)
def make_eval(nq):
    r,X,A,Q,Y=testset(4000,555)
    d=Data(40000,556); rn=torch.arange(4000)%R; Xn,An=d.draw(rn,6); Qn,Yn=d.draw(rn,nq); Qn,Yn=dedup(d,rn,Xn,Qn,Yn)
    dg=Data(40000,557); rg=2+torch.arange(2000)%2; Xg,Ag=dg.draw(rg,3); Qg,Yg=dg.draw(rg,2*nq); Qg,Yg=dedup(dg,rg,Xg,Qg,Yg)
    return dict(r=r,X=X,A=A,Q=Q,Y=Y,n=(rn,Xn,An,Qn,Yn),g=(rg,Xg,Ag,Qg,Yg))
def link_stats(rr,k):
    C=torch.zeros(R,K).index_put_((rr,k),torch.ones(len(rr)),accumulate=True)
    Cp=C[2:]; tot=Cp.sum()
    pur=float(Cp.max(0).values.sum()/tot)                       # каждое имя — к правилу, где его больше (пик/впадина)
    one=float(max(Cp[0,i]+Cp[1,j] for i in range(K) for j in range(K) if i!=j)/tot)   # одно имя на правило
    pur4=float(C.max(0).values.sum()/C.sum())
    use=int(((C.sum(0)/C.sum())>=.05).sum()); usepv=int(((Cp.sum(0)/tot)>=.05).sum())
    return dict(link=pur,link_1to1=one,link4=pur4,names_used=use,names_used_pv=usepv,table=C.long().tolist())
def evaluate(net,E):
    r,X,A,Q,Y=E['r'],E['X'],E['A'],E['Q'],E['Y']; net.eval()
    with torch.no_grad():
        fx=net.f(X); z=net.code(fx,A); fq=net.f(Q); lg=net.ans(fq,z); acc=((lg>0).long()==Y).float(); pvm=r>=2
        sep,pv,P=zstats(z,r)
        e=dict(acc=acc.mean().item(),by_rule=[acc[r==k].mean().item() for k in range(R)],pv=acc[pvm].mean().item(),
               auc=auc(lg,Y),auc_pv=auc(lg[pvm],Y[pvm]),yes_rate=(lg>0).float().mean().item(),sep=sep,pv_dist=pv)
        rn,Xn,An,Qn,Yn=E['n']; fxn=net.f(Xn); zs=[net.code(fxn[:,:3],An[:,:3]),net.code(fxn[:,3:],An[:,3:])]
        e.update(link_stats(rn,choose(net,net.f(Qn),Yn,zs)))
    rg,Xg,Ag,Qg,Yg=E['g']
    with torch.no_grad(): zg=net.code(net.f(Xg),Ag); fqg=net.f(Qg)
    zg=zg.clone().requires_grad_(True); bce_ep(net.ans(fqg,zg),Yg).sum().backward(); G=zg.grad.detach(); net.zero_grad(set_to_none=True)
    gp,gv=G[rg==2].mean(0),G[rg==3].mean(0)
    e.update(g_cos=float(F.cosine_similarity(gp,gv,0)),g_cancel=float((gp+gv).norm()/(gp.norm()+gv.norm())),
             g_len=float(G.norm(dim=1).mean()),g_len_pk=float(G[rg==2].norm(dim=1).mean()),g_len_vl=float(G[rg==3].norm(dim=1).mean()),
             g_mean_norm=float((gp.norm()+gv.norm())/2))
    net.train(); return e,lg
def run(arm,seed,steps,out,nq=4,B=128,save_at=(),stop=None):
    kind,s0=ARMS[arm][:2]; full=full_of(arm)
    torch.manual_seed(seed); D=Data(200000,1000+seed); E=make_eval(nq); net=Net(); opt=torch.optim.Adam(net.parameters(),lr=1e-3)
    g=torch.Generator().manual_seed(7+seed); gc=torch.Generator().manual_seed(90000+seed); log=[]; raw={}; t0=time.time(); keep={s0+full,s0+full+1200,steps}|set(range(0,steps+1,500))
    tr_names=np.zeros((steps//100+1,R,K),np.int64)
    for st in range(steps+1):
        if st%100==0:
            e,lg=evaluate(net,E); e['train_names']=tr_names[st//100-1].tolist() if st else None; log.append(dict(step=st,w=wsched(st,s0,full),**e))
            if st in keep: raw[f'logit_{st}']=lg.numpy().astype(np.float16)
        if st in save_at: torch.save(net.state_dict(),f'{out}/ckpt_{arm}_s{seed}_{st}.pt')
        if st==steps or st==stop: break
        w=wsched(st,s0,full)
        r=torch.randint(0,R,(B,),generator=g); X,A=D.draw(r,6); Q,Y=D.draw(r,2*nq); Q,Y=dedup(D,r,X,Q,Y)
        on=(torch.rand(B,generator=g)<w); perm=torch.randperm(B,generator=g)
        fx=net.f(X); fq=net.f(Q); zs=[net.code(fx[:,:3],A[:,:3]),net.code(fx[:,3:],A[:,3:])]
        fA,fB,YA,YB=fq[:,:nq],fq[:,nq:],Y[:,:nq],Y[:,nq:]
        loss=0
        if kind=='none' or w==0:
            for z in zs: loss=loss+F.binary_cross_entropy_with_logits(net.ans(fq,z),Y.float())/2
        elif kind=='alien':
            t=net.tok(NAME3[r])*on[:,None].float()
            for z in zs: loss=loss+F.binary_cross_entropy_with_logits(net.ans(fq,z+t),Y.float())/2
        elif kind=='alien_noisy':
            a=a_of(st); kA=noisy_name(r,Q[:,:nq],a,gc); kB=noisy_name(r,Q[:,nq:],a,gc)
            o=on[:,None].float(); tA=net.tok(kA)*o; tB=net.tok(kB)*o          # имя по A учит B, по B — A
            for z in zs: loss=loss+(F.binary_cross_entropy_with_logits(net.ans(fB,z+tA),YB.float())+F.binary_cross_entropy_with_logits(net.ans(fA,z+tB),YA.float()))/4
            m=on.numpy(); np.add.at(tr_names[st//100],(r.numpy()[m],kA.numpy()[m]),1)
        elif kind in ('own','own_shuf'):
            kA=choose(net,fA,YA,zs); kB=choose(net,fB,YB,zs)
            if kind=='own_shuf': kA,kB=kA[perm],kB[perm]
            o=on[:,None].float(); tA=net.tok(kA)*o; tB=net.tok(kB)*o          # tA выбрано по A, учит B
            for z in zs: loss=loss+(F.binary_cross_entropy_with_logits(net.ans(fB,z+tA),YB.float())+F.binary_cross_entropy_with_logits(net.ans(fA,z+tB),YA.float()))/4
            m=on.numpy(); np.add.at(tr_names[st//100],(r.numpy()[m],kA.numpy()[m]),1)
        elif kind=='info':
            o=on[:,None]
            for h in (slice(0,3),slice(3,6)):
                z=net.code(fx[:,h],A[:,h]); zA=net.code(torch.cat([fx[:,h],fA],1),torch.cat([A[:,h],YA],1)); zB=net.code(torch.cat([fx[:,h],fB],1),torch.cat([A[:,h],YB],1))
                zb=torch.where(o,zA,z); za=torch.where(o,zB,z)   # B учится от кода с A, A — от кода с B
                loss=loss+(F.binary_cross_entropy_with_logits(net.ans(fB,zb),YB.float())+F.binary_cross_entropy_with_logits(net.ans(fA,za),YA.float()))/4
        opt.zero_grad(); loss.backward(); opt.step()
    torch.save(net.state_dict(),f'{out}/net_{arm}_s{seed}.pt')
    np.savez_compressed(f'{out}/raw_{arm}_s{seed}.npz',Y=E['Y'].numpy().astype(np.int8),r=E['r'].numpy().astype(np.int8),**raw)
    return dict(arm=arm,seed=seed,steps=steps,nq=nq,cfg=ARMS[arm],sec=round(time.time()-t0,1),log=log)
def T90(log,thr=.9,miss=6100):
    pv=[(e['step'],e['pv']) for e in log if e['step']%100==0]
    for i in range(len(pv)-2):
        if all(p>=thr for _,p in pv[i:i+3]): return pv[i][0]
    return miss
if __name__=='__main__':
    arm,seed,out=sys.argv[1],int(sys.argv[2]),sys.argv[3]; assert arm in ARMS; os.makedirs(out,exist_ok=True)
    steps=int(sys.argv[4]) if len(sys.argv)>4 else 6000; nq=int(sys.argv[5]) if len(sys.argv)>5 else 4
    r=run(arm,seed,steps,out,nq); r['T']=T90(r['log']); json.dump(r,open(f'{out}/arm{arm}_s{seed}.json','w'))
    at=lambda s:next(e for e in r['log'] if e['step']==s); s0=ARMS[arm][1]; L9=at(min(s0+full_of(arm),steps))
    print(f'arm {arm} seed {seed} nq {nq} {r["sec"]}с T={r["T"]} pv@2100={at(min(2100,steps))["pv"]:.3f} pv@end={r["log"][-1]["pv"]:.3f} '
          f'link@{s0+full_of(arm)}={L9["link"]:.3f} names={L9["names_used"]} cos@2000={at(min(2000,steps))["g_cos"]:+.3f}',flush=True)
