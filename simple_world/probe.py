"""What a stuck network already knows. The network is frozen at step 1500; only helper heads look at its features.
python probe.py SEED CKPT OUTDIR [fresh]      fresh = untrained network, control. Checkpoints come from plateau.py.
Heads in the output: "пары" = trained on pairs, "знаки" = signs shuffled, "монетки" = coin-flip answers, "потолок" = trained on true row types,
"случайные" = 20 untrained, "ось без обучения" = no training at all (main axis of the pair-agreement table); the article quotes the last one."""
import sys,os,json,time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *; from pairs import *; import base_exp as bx
NQ,B,STEPS,NRAND,LR=2,128,900,20,1e-3; MARKS=(50,100,200,300,500,900)
def coinize(Q,Y,r,g):
    c=(r>=2)[:,None]&(qtype(Q)<2); return torch.where(c,torch.randint(0,2,Y.shape,generator=g),Y)
def heldout(net):
    d=Data(40000,30556); r=2+torch.arange(4000)%2; X,A=d.draw(r,6); Q,Y=d.draw(r,2*NQ); Q,Y=bx.dedup(d,r,X,Q,Y)
    with torch.no_grad():
        fr=net.f(d.x[:20000]); kr=qtype(d.x[:20000]); fx=net.f(X); fq=net.f(Q); zs=[net.code(fx[:,:3],A[:,:3]),net.code(fx[:,3:],A[:,3:])]
    return dict(fr=fr,kr=kr,r=r,fq=fq,Y=Y,k=qtype(Q),g=tug(net,fq,Y,zs),x=d.x[:20000],Q=Q,X=X,A=A)
def measure(tf,H):
    """tf: признаки → t. Знак оси выбирается один раз по рядам и дальше не меняется."""
    with torch.no_grad():
        m=H['kr']<2; tr=tf(H['fr']); a1=auc(tr[m],H['kr'][m]==0); s=1. if a1>=.5 else -1.; a1=max(a1,1-a1)
        t=s*tf(H['fq']); g=H['g']; c=case_axis(t[:,:NQ],g[:,:NQ]); a2=auc(c,H['r']==2)
        k,Y=H['k'][:,NQ:],H['Y'][:,NQ:]; d=k<2; pr=(c[:,None]*t[:,NQ:]); a3=auc(pr[d],Y[d])            # ось по A → ответы на другие ряды B
        agree=-float(pair_loss(t,g))
    return dict(rows=a1,cases=a2,newrows=a3,agree=agree)
def main(seed,ck,out,fresh=False):
    t0=time.time(); torch.manual_seed(seed); net=Net()
    if not fresh: net.load_state_dict(torch.load(ck))
    net.eval(); [p.requires_grad_(False) for p in net.parameters()]
    E=bx.make_eval(NQ); r,X,A,Q,Y=E['r'],E['X'],E['A'],E['Q'],E['Y']
    lg=net.ans(net.f(Q),net.code(net.f(X),A)); acc=((lg>0).long()==Y).float(); pv=acc[r>=2].mean().item(); by=[acc[r==k].mean().item() for k in range(R)]
    H=heldout(net); D=Data(200000,1000+seed); D.g.manual_seed(50000+seed); g=torch.Generator().manual_seed(51000+seed); gc=torch.Generator().manual_seed(52000+seed)
    heads={n:Head(60000+seed) for n in ('пары','знаки','монетки','потолок')}; rnd=[Head(61000+100*seed+i) for i in range(NRAND)]
    opt={n:torch.optim.Adam(h.parameters(),lr=LR) for n,h in heads.items()}
    M=torch.zeros(FD,FD,dtype=torch.double); W=torch.zeros_like(M); mu=torch.zeros(FD,dtype=torch.double); sw=0.; cur=[]; curve={}; P=dict(cnt=torch.zeros(4,R),mass=torch.zeros(4,R))
    pairs=dict(all=0,w=0.,disp=0,good=0,good_w=0.,strong=0,strong_right=0,diff=0,cases=0); I,J=torch.triu_indices(2*NQ,2*NQ,1); S1=torch.zeros(FD,dtype=torch.double)
    for st in range(1,STEPS+1):
        r=torch.randint(0,R,(B,),generator=g); X,A=D.draw(r,6); Q,Y=D.draw(r,2*NQ); Q,Y=bx.dedup(D,r,X,Q,Y); k=qtype(Q)
        fx=net.f(X); fq=net.f(Q); code=lambda A:[net.code(fx[:,:3],A[:,:3]),net.code(fx[:,3:],A[:,3:])]
        gg=tug(net,fq,Y,code(A)); gs=gg*(2.*torch.randint(0,2,gg.shape,generator=gc)-1)
        Yc=coinize(Q,Y,r,gc); gm=tug(net,fq,Yc,code(coinize(X,A,r,gc)))
        for n,G in (('пары',gg),('знаки',gs),('монетки',gm)):
            t=heads[n].batch_t(fq,pair_w(G)); l=pair_loss(t,G); opt[n].zero_grad(); l.backward(); opt[n].step()
        dd=(k<2).float(); t=heads['потолок'].batch_t(fq,dd); l=-(dd*t*torch.where(k==0,1.,-1.)).sum()/dd.sum(); opt['потолок'].zero_grad(); l.backward(); opt['потолок'].step()
        for h in rnd:
            with torch.no_grad(): h.batch_t(fq,pair_w(gg))
        # без обучения: M = Σ g_i g_j x_i x_j', W — с весом ряда в парах
        q=pair_w(gg).double(); xx=fq.double(); gx=gg.double()[...,None]*xx; sx=gx.sum(1); M+=sx.T@sx-gx.flatten(0,1).T@gx.flatten(0,1)
        # центрирование: Σ_{i≠j} g_i g_j (x_i−μ)(x_j−μ)'
        sg=gg.double().sum(1); S1+=(sg[:,None]*sx).sum(0)-(gg.double()[...,None]**2*xx).sum((0,1)); cur.append(float((sg**2).sum()-(gg.double()**2).sum()))
        W+=(q[...,None]*xx).flatten(0,1).T@xx.flatten(0,1); mu+=(q[...,None]*xx).sum((0,1)); sw+=float(q.sum())
        # счёт пар (номер правила и вид — только здесь, в мерах)
        P['cnt'].index_put_((k.flatten(),r[:,None].expand_as(k).flatten()),torch.ones(k.numel()),accumulate=True)
        P['mass'].index_put_((k.flatten(),r[:,None].expand_as(k).flatten()),q.float().flatten(),accumulate=True)
        w=(gg[:,I]*gg[:,J]).abs(); same=(gg[:,I]*gg[:,J]>0); dp=(k[:,I]<2)&(k[:,J]<2)&(r>=2)[:,None]; right=same==(k[:,I]==k[:,J]); str_=w>=.1
        pairs['all']+=w.numel(); pairs['w']+=float(w.sum()); pairs['disp']+=int(dp.sum()); pairs['good']+=int((dp&right&str_).sum()); pairs['good_w']+=float(w[dp&right].sum())
        pairs['strong']+=int(str_.sum()); pairs['strong_right']+=int((dp&right&str_).sum()); pairs['diff']+=int((dp&right&str_&~same).sum()); pairs['cases']+=int((dp&right&str_).any(1).sum())
        if st in MARKS:
            cu={n:measure(h.t,H) for n,h in heads.items()}
            m=mu/sw; Wc=W-sw*torch.outer(m,m); Mc=M-torch.outer(m,S1)-torch.outer(S1,m)+sum(cur)*torch.outer(m,m)
            Wc=Wc+1e-3*Wc.diagonal().mean()*torch.eye(FD,dtype=torch.double); Lc=torch.linalg.cholesky(Wc); Z=torch.linalg.solve_triangular(Lc,torch.linalg.solve_triangular(Lc,Mc,upper=False).T,upper=False)
            ev,U=torch.linalg.eigh((Z+Z.T)/2); b=torch.linalg.solve_triangular(Lc.T,U[:,-1:],upper=True)[:,0]; sd=float((b@Wc@b/sw).sqrt())
            cu['ось без обучения']=measure(lambda f:torch.tanh((((f.double()-m)@b)/sd).float()),H); cur_ev=[float(x) for x in ev.flip(0)[:3]]
            curve[st]=cu
    res=dict(curve[STEPS]); res['случайные']=[measure(h.t,H) for h in rnd]
    tt=torch.where(H['k']==0,1.,torch.where(H['k']==1,-1.,0.)); c=case_axis(tt[:,:NQ],H['g'][:,:NQ]); d=H['k'][:,NQ:]<2
    res['верный вид']=dict(rows=1.,cases=auc(c,H['r']==2),newrows=auc((c[:,None]*tt[:,NQ:])[d],H['Y'][:,NQ:][d]),agree=-float(pair_loss(tt,H['g'])))
    for z in ('all','disp','good','strong','strong_right','diff','cases'): pairs[z+'_per_step']=pairs[z]/STEPS
    x=dict(seed=seed,fresh=fresh,pv=pv,by_rule=by,steps=STEPS,res=res,curve=curve,eig=cur_ev,pairs=pairs,share_good_w=pairs['good_w']/pairs['w'],
           row_share=(P['cnt']/P['cnt'].sum()).tolist(),weight_share=(P['mass']/P['mass'].sum()).tolist(),
           kinds_heldout=[int((H['kr']==i).sum()) for i in range(4)],sec=round(time.time()-t0,1))
    torch.save({n:h.state_dict() for n,h in heads.items()},f'{out}/heads{"_fresh" if fresh else ""}_s{seed}.pt')
    json.dump(x,open(f'{out}/step0{"_fresh" if fresh else ""}_s{seed}.json','w'),ensure_ascii=False); print('готово',seed,'fresh' if fresh else '',x['sec'],'с, пик/впадина',round(pv,3),flush=True)
if __name__=='__main__': os.makedirs(sys.argv[3],exist_ok=True); main(int(sys.argv[1]),sys.argv[2],sys.argv[3],len(sys.argv)>4)
