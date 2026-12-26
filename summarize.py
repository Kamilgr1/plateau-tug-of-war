"""Recomputes every number of the article from results/. python summarize.py"""
import json, statistics as st
from pathlib import Path
D = Path(__file__).parent / 'results'
load = lambda p: json.load(open(D / p, encoding='utf-8'))
mean = lambda v: sum(v) / len(v)

def exit_step(log, key, thr, start=0, end=None):
    """First check with accuracy >= thr at three checks in a row (every 100 steps); None if never."""
    p = [(e['step'], e[key]) for e in log if key in e and e['step'] >= start and (end is None or e['step'] <= end)]
    for i in range(len(p) - 2):
        if all(a >= thr for _, a in p[i:i + 3]): return p[i][0]

at = lambda log, step: next(e for e in log if e['step'] == step)

print('SIMPLE WORLD, seeds 16-23, exit = accuracy on peak and valley >= 0.90')
S = range(16, 24); NAMES = dict(O='ordinary', U='built-in game x row link', N='separated at random', P='separated by pairs')
sim = {(a, s): load(f'simple/{a}_s{s}.json')['log'] for a in NAMES for s in S}
T = {a: [exit_step(sim[a, s], 'pv', .9) for s in S] for a in NAMES}
for a, n in NAMES.items():
    print(f'  {n:26s} mean {mean(T[a]):6.1f}  earlier than ordinary {sum(x < y for x, y in zip(T[a], T["O"]))}/8  {T[a]}  accuracy at 6000: {mean([at(sim[a, s], 6000)["pv"] for s in S]):.3f}')
print('  distance between the peak and valley codes, ordinary network, seed 16:', {k: round(at(sim['O', 16], k)['pv_dist'], 3) for k in (2400, 3000, 3300, 3600)})

print('\nWHAT A STUCK NETWORK KNOWS (AUC, peak rows vs valley rows, no training of the reader)')
for tag, n in (('', 'stuck at step 1500'), ('fresh_', 'untrained')):
    print(f'  {n:20s} {mean([load(f"probe/step0_{tag}s{s}.json")["res"]["ось без обучения"]["rows"] for s in range(8)]):.3f}')

print('\nHARDER WORLD, seeds 0-7, accuracy on the new dispute')
nz = {(a, s): load(f'noisy/{a}_s{s}.json')['log'] for a in ('R', 'S', 'L0', 'L0P', 'L0N', 'K') for s in range(8)}
got = {a: mean([at(nz[a, s], 10000)['dose'][1] for s in range(8)]) for a in 'RS'}
print(f'  own questions vs stream: {got["S"] / got["R"]:.1f} times more disputed rows by step 10000; accuracy, mean over 9600-10000:', {a: round(mean([e['new'] for s in range(8) for e in nz[a, s] if 9600 <= e['step'] <= 10000 and 'new' in e]), 3) for a in 'SR'}, '; at 10000:', {a: round(mean([at(nz[a, s], 10000)['new'] for s in range(8)]), 3) for a in 'SR'})
for a, n in (('L0', 'no push'), ('L0N', 'push, random helper'), ('L0P', 'push by pairs'), ('K', 'push, helper may say "neither"')):
    t = [exit_step(nz[a, s], 'new', .85, 4000, 10000) for s in range(8)]; o = [x for x in t if x]
    print(f'  {n:32s} left {len(o)}/8, mean step of those {mean(o):6.0f}  {t}   reached 0.90: {sum(exit_step(nz[a, s], "new", .9, 4000, 10000) is not None for s in range(8))}/8')

print('\nSILENCE ON COINS: mean |a| of the helper at the last check, coin rows vs new disputed rows')
k = 0
for s in range(16):
    e = [x for x in load(f'silence/obs_s{s}.json')['log'] if ('ноль' if s < 8 else 'Н0') in x][-1]; a = e['ноль' if s < 8 else 'Н0']['a']
    c = max(a['мон_стар'], a['мон_нов']); k += c < .05; print(f'  seed {s:2d}: coins {c:.4f}, dispute {a["спор_нов"]:.2f}')
print(f'  silent on coins: {k}/16')
