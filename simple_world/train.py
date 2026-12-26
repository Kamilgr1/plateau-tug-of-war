"""Simple world. Arms of the main table (NQ = 2 question pairs per game).
O  ordinary training.
U  built-in "game x row" product: (v.z) * tanh(h(f)) is added to the logit, trained normally from step 0 and kept in the network.
P  pulls separated by pairs. Forward pass and answer loss are the same as in O; the loss gets an extra term -k * (c/4) * (z.u),
   c = sum over the game's 4 questions of pull * row type, no gradient through c, k, u. Nothing is fed to the network.
   k is the batch mean length of d(logit)/d(code). The push for a game is switched off once its code has moved by LIM = 4 along u.
N  same as P with a random, untrained helper head.
I  the axis is written into the code during training (a hint computed from the game's other answers), removed later. Not used in the article.
u is the direction of least variance of the codes on steps 900-999, fixed at step 1000.
Window (P, N, I): full on steps 1000-1900, then linearly to 0 at 3100. Evaluation every 100 steps is always a plain forward pass.
python train.py ARM SEED OUTDIR [STEPS] [S0] [KSCALE]      KSCALE = 0 is a code check: P must then coincide with O.
In code: "тяга" = pull, "вид ряда" = row type, "случай" = game."""
import sys,os,json,time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *; from pairs import *; import base_exp as bx; from probe import heldout,measure
NQ,B,AMP,CLIP,LR=2,128,2.,2.,1e-3; LIM=AMP*CLIP
class NetU(Net):
    def __init__(s,seed):
        super().__init__(); st=torch.get_rng_state(); torch.manual_seed(70000+seed); s.v=nn.Linear(ZD,1); s.h=nn.Sequential(nn.Linear(FD,32),nn.GELU(),nn.Linear(32,1)); torch.set_rng_state(st)
    def ans(s,fq,z): return super().ans(fq,z)+s.v(z)*torch.tanh(s.h(fq)[...,0])
def bce(l,y): return F.binary_cross_entropy_with_logits(l,y.float())
def kappa(net,fq,zs):
    """Средняя длина градиента логита по коду, по всем рядам пачки и обеим половинам."""
    v=[]
    for z in zs:
        ze=z.detach()[:,None,:].expand(*fq.shape[:-1],ZD).clone().requires_grad_(True); l=net.out(torch.cat([fq.detach(),ze],-1)).sum(); v.append(torch.autograd.grad(l,ze)[0].norm(dim=-1).mean())
    return sum(v)/len(v)
def run(arm,seed,steps,s0=1000,kscale=1.):
    torch.manual_seed(seed); D=Data(200000,1000+seed); E=bx.make_eval(NQ); net=NetU(seed) if arm=='U' else Net()
    opt=torch.optim.Adam(net.parameters(),lr=1e-3); g=torch.Generator().manual_seed(7+seed); log=[]; t0=time.time(); head=None
    if arm in 'NPI': head=Head((61000+100*seed) if arm=='N' else (60000+seed)); ho=torch.optim.Adam(head.parameters(),lr=LR); d_=heldout(net)
    zc=[]; u=None; p0=0.; acc_=[]
    for st in range(steps+1):
        if st%100==0:
            e,_=bx.evaluate(net,E); e=dict(step=st,w=bx.wsched(st,s0),**e)
            with torch.no_grad():
                z_=net.code(net.f(E['X']),E['A']); e['z_norm']=float(z_.norm(dim=1).mean()); e['z_max']=float(z_.norm(dim=1).max())
                if u is not None: pr=z_@u-p0; m_=E['r']>=2; e['proj_auc']=auc(pr[m_],E['r'][m_]==2); e['proj_abs']=float(pr.abs().mean())
            if acc_: e['push']=np.mean(acc_,0).tolist(); acc_=[]            # κ, |c|/4, доля случаев (по половинам), где предел выключил толчок
            if head is not None and st and st%500==0:
                H=dict(d_)
                with torch.no_grad():
                    H['fr']=net.f(d_['x']); H['fq']=net.f(d_['Q']); fx=net.f(d_['X']); zs=[net.code(fx[:,:3],d_['A'][:,:3]),net.code(fx[:,3:],d_['A'][:,3:])]
                H['g']=tug(net,H['fq'],H['Y'],zs); e['axis']=measure(head.t,H)
            log.append(e)
        if st==steps: break
        w=bx.wsched(st,s0) if arm in 'NPI' else 0.
        r=torch.randint(0,R,(B,),generator=g); X,A=D.draw(r,6); Q,Y=D.draw(r,2*NQ); Q,Y=bx.dedup(D,r,X,Q,Y)
        on=(torch.rand(B,generator=g)<w); torch.randperm(B,generator=g)                     # как в base_exp: поток одинаков во всех плечах
        fx=net.f(X); fq=net.f(Q); zs=[net.code(fx[:,:3],A[:,:3]),net.code(fx[:,3:],A[:,3:])]; loss=0
        if head is not None:
            G=tug(net,fq,Y,zs); q=pair_w(G)
            if arm in 'PI': t=head.batch_t(fq,q); hl=pair_loss(t,G); ho.zero_grad(); hl.backward(); ho.step(); t=t.detach()
            else:
                with torch.no_grad(): t=head.batch_t(fq,q)
        if s0-100<=st<s0: zc.append(torch.cat([z.detach() for z in zs]))
        if st==s0: Z=torch.cat(zc); ev,U=torch.linalg.eigh(torch.cov(Z.T)); u=U[:,0]; p0=float((Z@u).mean()); axis_info=dict(eig=ev.tolist(),p0=p0); zc=[]
        if w==0 or arm in 'NP':                                                            # прямой проход и потеря ответа как у O
            for z in zs: loss=loss+bce(net.ans(fq,z),Y)/2
            if w>0:
                c=case_axis(t,G)/(2*NQ); k=kappa(net,fq,zs)*kscale; o=on.float(); off=0.
                for z in zs:
                    pr=z@u; go=(torch.sign(c)*(pr.detach()-p0)<LIM).float(); off+=float(1-go[on].mean())/2 if on.any() else 0.; loss=loss-(k*c*o*go*pr).mean()/2
                acc_.append([float(k),float(c.abs().mean()),off])
        else:
            cA,cB=case_axis(t[:,:NQ],G[:,:NQ]),case_axis(t[:,NQ:],G[:,NQ:]); rms=((cA**2+cB**2).mean()/2).sqrt().clamp(min=1e-6)
            o=on.float(); ax=lambda c:(AMP*(c/rms).clamp(-CLIP,CLIP)*o)[:,None]*u
            for z in zs: loss=loss+(bce(net.ans(fq[:,NQ:],z+ax(cA)),Y[:,NQ:])+bce(net.ans(fq[:,:NQ],z+ax(cB)),Y[:,:NQ]))/4
        opt.zero_grad(); loss.backward(); opt.step()
    x=dict(arm=arm,seed=seed,steps=steps,s0=s0,sec=round(time.time()-t0,1),log=log); x['T']=bx.T90(log)
    if u is not None: x['axis_eig']=axis_info['eig']
    return x,net
if __name__=='__main__':
    arm,seed,out=sys.argv[1],int(sys.argv[2]),sys.argv[3]; os.makedirs(out,exist_ok=True); steps=int(sys.argv[4]) if len(sys.argv)>4 else 6000; s0=int(sys.argv[5]) if len(sys.argv)>5 else 1000; ks=float(sys.argv[6]) if len(sys.argv)>6 else 1.
    x,net=run(arm,seed,steps,s0,ks); json.dump(x,open(f'{out}/{arm}_s{seed}.json','w')); torch.save(net.state_dict(),f'{out}/net_{arm}_s{seed}.pt')
    print('готово',arm,seed,x['sec'],'с',flush=True)        # эффекты не печатаем
