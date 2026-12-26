"""Ordinary networks stopped on the plateau (step 1500). python plateau.py SEED OUTDIR"""
import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import base_exp as bx
s,out=int(sys.argv[1]),sys.argv[2]; os.makedirs(out,exist_ok=True)
r=bx.run('1',s,6000,out,2,save_at={1500},stop=1500); json.dump(r,open(f'{out}/plateau_s{s}.json','w')); print(s,r['sec'],'с; пик/впадина на 1500:',round(r['log'][-1]['pv'],3),flush=True)
