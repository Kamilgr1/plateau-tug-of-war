"""Figure of the article: accuracy on peak and valley, ordinary networks vs separated pulls. python figure.py [ru|en]"""
import json, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R = Path(__file__).parent; lang = sys.argv[1] if len(sys.argv) > 1 else 'en'
W = dict(en=('ordinary network', 'pulls separated', 'separation starts', 'Training step', 'Accuracy on “peak” and “valley”'),
         ru=('обычная сеть', 'поправки разведены', 'начали разводить', 'Шаг обучения', 'Точность на «пике» и «впадине»'))[lang]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 15}); f, ax = plt.subplots(figsize=(11, 6.2), dpi=150)
for arm, c in (('O', '#7a7a7a'), ('P', '#1D7A5F')):
    L = [json.load(open(R / f'results/simple/{arm}_s{s}.json', encoding='utf-8'))['log'] for s in range(16, 24)]
    x = [e['step'] for e in L[0]]; y = np.array([[e['pv'] for e in l] for l in L])
    ax.fill_between(x, y.min(0), y.max(0), color=c, alpha=.15, lw=0); ax.plot(x, y.mean(0), color=c, lw=3)
ax.axvline(1000, color='#b3b3b3', ls='--', lw=1.2); ax.text(1050, .555, W[2], color='#555', fontsize=13)
ax.text(1130, .955, W[1], color='#1D7A5F', weight='bold'); ax.text(3150, .775, W[0], color='#5e5e5e', weight='bold')
ax.set(xlim=(0, 6000), ylim=(.5, 1), xlabel=W[3], ylabel=W[4]); ax.grid(axis='y', color='#e6e6e6', lw=.8); ax.set_axisbelow(True)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
if lang == 'ru': ax.set_yticks([.5, .6, .7, .8, .9, 1]); ax.set_yticklabels(['0,5', '0,6', '0,7', '0,8', '0,9', '1,0'])
f.tight_layout(); f.savefig(R / f'figures/plateau_{lang}.png', facecolor='white')
