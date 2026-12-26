"""Helper heads as observers, seeds 8-15. "Н0" is the version used in train_none.py (zero point weighted by trust).
python observe_seeds8-15.py SEED CKDIR OUT [STEPS]"""
import sys,json,time,math; from arms import *; from zero_head import ZHead,zero_loss,measure; from heads import parts,loss_n0,loss_nr,sides
KN=('мон','стар','нов','ясн1','ясн0')
def main(seed,ckd,out,steps=8000):
    torch.set_num_threads(1); B=128; t0=time.time(); W=World(200000,1000+seed); EW=World(60000,555); E=evalset(); net=Net(); net.tok=nn.Embedding(K,ZD); opt=torch.optim.Adam(net.parameters(),lr=1e-3)
    c=torch.load(f'{ckd}/ck_L0_s{seed}.pt',weights_only=False); G={k:torch.Generator() for k in c['G']}; net.load_state_dict(c['net']); opt.load_state_dict(c['opt']); [G[k].set_state(v) for k,v in c['G'].items()]
    hs=dict(Н0=ZHead(60000+seed),НР=ZHead(60000+seed),ноль=ZHead(60000+seed),БМ=Head(60000+seed)); os_={n:torch.optim.Adam(h.parameters(),lr=HLR) for n,h in hs.items()}; log=[]; acc={}; start={}; bad=False
    S5=torch.zeros(5,5); Q5=torch.zeros(5,5); T2_=torch.zeros(2,2); TW=torch.zeros(2,2); off=1-torch.eye(4)
    def add(k,v): acc[k]=acc.get(k,0)+v
    def look(h,f): return dict(measure(h,f,EW),ст=sides(h,f,EW),m=float(h.m),s=float(h.v)**.5)
    def save(p): torch.save(dict(net=net.state_dict(),heads={n:h.state_dict() for n,h in hs.items()}),p)
    for st in range(TH,steps+1):
        if st%100==0:
            with torch.no_grad(): f=net.f(EW.x[:20000])
            e=dict(step=st,acc=acc,**{n:look(h,f) for n,h in hs.items()}); acc={}
            if st%500==0: v=evaluate(net,E); e.update(new=v['new'],old=v['old'],by_rule=v['by_rule'])
            log.append(e)
            if st==6000: save(f'{out}/obs6000_s{seed}.pt')
        if st==steps or bad: break
        r=torch.randint(0,6,(B,),generator=G['ep']); ex=W.natural(r,6,G['ep']); X=W.x[ex]; A=W.y[ex,r[:,None]]; PL=torch.stack([W.stream(q,M,2,G['st']) for q in range(6)])
        cd=torch.rand(B,M,generator=G['st']).argsort(1)[:,:2*KC]; ci=PL[r][torch.arange(B)[:,None],cd]; zs=codes(net,net.f(X),A)
        with torch.no_grad(): fc=net.f(W.x[PL])[r][torch.arange(B)[:,None],cd]; p=pnames(net,fc,(zs[0]+zs[1])/2); sc=H(p.mean(1))-H(p).mean(1); sel=torch.cat([sc[:,:KC].topk(2,1).indices,sc[:,KC:].topk(2,1).indices+KC],1)
        qi=ci.gather(1,sel); coin=W.coin[qi]; Y=W.y[qi,r[:,None]]; Y=torch.where(coin>0,torch.randint(0,2,(B,4),generator=G['co']),Y); ct=W.cont[qi,(r>3).long()[:,None]]&(coin==0)&(r>1)[:,None]
        fq=net.f(W.x[qi]); lg=[net.ans(fq,z) for z in zs]; loss=sum(F.binary_cross_entropy_with_logits(l,Y.float()) for l in lg)/2
        with torch.no_grad(): g=Y.float()-sum(torch.sigmoid(l) for l in lg)/2
        if 4500<=st<5500:
            o_=ct&(r<4)[:,None]; n_=ct&(r>3)[:,None]; cl=~((coin>0)|o_|n_); C=torch.stack([coin>0,o_,n_,cl&(Y==1),cl&(Y==0)]).float(); w=g*C; ty=W.y[qi,4]
            for a in range(5):
                for b in range(5): P=w[a][:,:,None]*w[b][:,None,:]*off; S5[a,b]+=P.sum(); Q5[a,b]+=P.abs().sum()
            for a in (0,1):
                for b in (0,1): P=(g*(n_&(ty==a)))[:,:,None]*(g*(n_&(ty==b)))[:,None,:]*off; T2_[a,b]+=P.sum(); TW[a,b]+=P.abs().sum()
        add('n',1)
        for n,h in hs.items():
            gg=g*(coin==0) if n=='БМ' else g
            if n in ('Н0','НР'): T,S,q=parts(h,fq,gg); hl=(loss_n0 if n=='Н0' else loss_nr)(T,S,gg)
            else: q=pair_w(gg)+1e-9; t=h.batch_t(fq,q); hl=zero_loss(t,gg) if n=='ноль' else pair_loss(t,gg)
            if n not in start: start[n]=look(h,net.f(EW.x[:20000]).detach())          # нормировка уже есть, шагов головы ещё не было
            add('потеря_'+n,hl.item()); add('монетки_в_нуле_'+n,float((q*(coin>0)).sum()/q.sum()))
            os_[n].zero_grad(); hl.backward(); os_[n].step(); bad|=not math.isfinite(hl.item())
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),CLIP); opt.step(); bad|=not math.isfinite(loss.item()) or loss.item()>5
    save(f'{out}/obs_s{seed}.pt')
    json.dump(dict(seed=seed,steps=steps,exploded=bad,sec=round(time.time()-t0,1),старт=start,log=log,согласие=dict(роды=KN,S=S5.tolist(),Q=Q5.tolist(),виды_S=T2_.tolist(),виды_Q=TW.tolist())),open(f'{out}/obs_s{seed}.json','w'),ensure_ascii=False); print('готово',seed,round(time.time()-t0),'с',flush=True)
if __name__=='__main__': os.makedirs(sys.argv[3],exist_ok=True); main(int(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]) if len(sys.argv)>4 else 8000)
