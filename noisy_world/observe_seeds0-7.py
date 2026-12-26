"""Helper heads as observers: the network is trained as L0, the heads only watch. First version of the "neither" head ("ноль"), seeds 0-7.
python observe_seeds0-7.py SEED CKDIR OUT [STEPS]"""
import sys,json,time,math; from arms import *; from zero_head import ZHead,zero_loss,measure
def main(seed,ckd,out,steps=10000):
    torch.set_num_threads(1); B=128; t0=time.time(); W=World(200000,1000+seed); EW=World(60000,555); E=evalset(); net=Net(); net.tok=nn.Embedding(K,ZD); opt=torch.optim.Adam(net.parameters(),lr=1e-3)
    c=torch.load(f'{ckd}/ck_L0_s{seed}.pt',weights_only=False); G={k:torch.Generator() for k in c['G']}; net.load_state_dict(c['net']); opt.load_state_dict(c['opt']); [G[k].set_state(v) for k,v in c['G'].items()]
    hs=dict(ноль=ZHead(60000+seed),как_есть=Head(60000+seed),без_монеток=Head(60000+seed)); os_={n:torch.optim.Adam(h.parameters(),lr=HLR) for n,h in hs.items()}; log=[]; acc={}; start=None; bad=False
    def add(k,v): acc[k]=acc.get(k,0)+v
    for st in range(TH,steps+1):
        if st%100==0:
            with torch.no_grad(): f=net.f(EW.x[:20000])
            e=dict(step=st,acc=acc,**{n:measure(h,f,EW) for n,h in hs.items()}); acc={}
            if st%500==0: v=evaluate(net,E); e.update(new=v['new'],old=v['old'],by_rule=v['by_rule'])
            log.append(e)
        if st==steps or bad: break
        r=torch.randint(0,6,(B,),generator=G['ep']); ex=W.natural(r,6,G['ep']); X=W.x[ex]; A=W.y[ex,r[:,None]]; PL=torch.stack([W.stream(q,M,2,G['st']) for q in range(6)])
        cd=torch.rand(B,M,generator=G['st']).argsort(1)[:,:2*KC]; ci=PL[r][torch.arange(B)[:,None],cd]; zs=codes(net,net.f(X),A)
        with torch.no_grad(): fc=net.f(W.x[PL])[r][torch.arange(B)[:,None],cd]; p=pnames(net,fc,(zs[0]+zs[1])/2); sc=H(p.mean(1))-H(p).mean(1); sel=torch.cat([sc[:,:KC].topk(2,1).indices,sc[:,KC:].topk(2,1).indices+KC],1)
        qi=ci.gather(1,sel); coin=W.coin[qi]; Y=W.y[qi,r[:,None]]; Y=torch.where(coin>0,torch.randint(0,2,(B,4),generator=G['co']),Y); ct=W.cont[qi,(r>3).long()[:,None]]&(coin==0)&(r>1)[:,None]; C=cats(coin,ct,r)
        fq=net.f(W.x[qi]); lg=[net.ans(fq,z) for z in zs]; loss=sum(F.binary_cross_entropy_with_logits(l,Y.float()) for l in lg)/2
        with torch.no_grad(): g=Y.float()-sum(torch.sigmoid(l) for l in lg)/2
        for n,h in hs.items():
            gg=g*(coin==0) if n=='без_монеток' else g; t=h.batch_t(fq,pair_w(gg)+1e-9)
            if n=='ноль':
                if start is None: start=measure(h,net.f(EW.x[:20000]).detach(),EW)          # нормировка уже есть, шагов головы ещё не было
                hl=zero_loss(t,gg); a=t.detach().abs(); add('n',1); add('hl',hl.item()); [add(k+q,float(x)) for i,q in enumerate(CAT) for k,x in (('ряд_',C[i].sum()),('а_',(a*C[i]).sum()),('г_',(g.abs()*C[i]).sum()),('т_',(g.abs()*a*C[i]).sum()))]; add('с',float(case_axis(t.detach(),g).abs().mean()/4))
            else: hl=pair_loss(t,gg)
            os_[n].zero_grad(); hl.backward(); os_[n].step(); bad|=not math.isfinite(hl.item())
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),CLIP); opt.step()
    torch.save(dict(net=net.state_dict(),heads={n:h.state_dict() for n,h in hs.items()}),f'{out}/obs_s{seed}.pt')
    json.dump(dict(seed=seed,steps=steps,exploded=bad,sec=round(time.time()-t0,1),старт=start,log=log),open(f'{out}/obs_s{seed}.json','w'),ensure_ascii=False); print('готово',seed,round(time.time()-t0),'с',flush=True)
if __name__=='__main__': os.makedirs(sys.argv[3],exist_ok=True); main(int(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]) if len(sys.argv)>4 else 10000)
