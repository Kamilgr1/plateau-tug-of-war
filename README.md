# Why a neural network stalls for thousands of training steps

Code and results for the Habr article by Kamil_GR:

- English: [Why a Neural Network Stalls for Thousands of Training Steps](https://habr.com/en/articles/1125482/)
- Russian: [Почему при обучении нейросеть тысячи шагов топчется на месте](https://habr.com/ru/articles/1125460/)

![Accuracy on peak and valley](figures/plateau_en.png)

*Mean of 8 networks, band from the worst to the best. Each network leaves the plateau in a jump, but at its own time, so the mean of the ordinary networks climbs smoothly.*

## What the article is about

Accuracy grows, then stands still for thousands of steps, then jumps. It looks as if the network thought for a long time and finally got it. In a small network this can be opened up and checked.

**The world.** Short rows of numbers and four rules: the row grows, falls, has a peak, has a valley. In each game one hidden rule is in force; the network sees a few rows with yes/no answers and has to answer about a new row. There are thousands of games, and the weights are shared by all of them. The network quickly learns "grows" and "falls" and gets stuck on "peak" and "valley" at 0.75: it sees that the game is about a bend, but not about which one.

**The difference is already inside.** In a stuck network, rows with only a peak and rows with only a valley are separable by its own features at AUC 0.98 (untrained network: 0.65). The rows are told apart, the games are not.

**Tug of war.** On a row with a peak and no valley the right answer is "yes" in a peak game and "no" in a valley game. The network answers the same in both, so it is corrected in opposite directions. On such rows the pull is 2 to 2.7 times stronger than on the others, but the two pulls are almost exactly opposite (cosine about −0.98) and only 13–16% of them survives the sum.

**Separate, don't sum.** Take two disputed rows of one game: if the corrections agree, the rows are of the same type; if not, of different types. A small helper network learns the row types from such pairs, without knowing the rule. Flip the sign of the correction on rows of the second type, and the two games no longer cancel: one gives plus, the other minus. This is used to push the internal description of the game along a direction the network hardly uses.

| Network | Step of leaving the plateau, mean of 8 | Earlier than ordinary |
|---|---|---|
| Ordinary | 3262 | |
| Built-in link between game and row | 3400 | 4 of 8 |
| Corrections separated at random | 2775 | 6 of 8 |
| **Corrections separated by pairs** | **1750** | **8 of 8** |

No extra answers and no hints at test time; only the way the network learns is changed.

**A harder world.** The new dispute reaches an already trained network, an older dispute is still there, and 23% of the questions are answered by a coin flip. A network that picked its own questions got 4.5 times more disputed rows and still hardly moved: 0.80 against 0.77 at step 10,000. By step 10,000, without the push 2 networks of 8 leave the plateau; with the push by pairs 6 of 8, on average at step 9183; with a helper that may also answer "neither" 6 of 8, at step 7817. On coin rows this helper goes silent by itself in 16 networks of 16.

## Limits

- The networks are tiny and the world is artificial. Nothing here is shown for language models.
- In the simple world all networks end up equal by step 6000 (0.947). The method shortens the wait; it does not make the network better.
- In the harder world, too, only the time is shown to change: ordinary networks trained on the plain stream were run further, and all 8 left the plateau between steps 11,400 and 14,700.
- The method uses the fact that several questions belong to the same game. The ordinary network has this information too, but a stream of unrelated examples does not.
- The push starts at step 1000 (simple world); this moment was chosen by us.
- "Leaving the plateau" means accuracy ≥ 0.90 at three checks in a row in the simple world and ≥ 0.85 in the harder one, where no arm reaches 0.90 by step 10,000. For the "push by pairs" arm the 0.85 threshold was chosen after the run.
- 9183 against 7817 is not a clean comparison: the second helper also starts pushing 500 steps earlier, and it is ahead in 5 networks of 8.
- Where disputed rows are almost absent (questions in stream order), the push gives nothing.

## Requirements

Python 3.10+, PyTorch 2.x, CPU is enough. One network of the simple world takes about 6 minutes on one core.

```
pip install -r requirements.txt
python summarize.py        # recomputes every number of the article from results/, except the pull strengths
python figure.py en        # the figure
```

## Which script for which section

| Article section | Script | Command | Results in `results/` |
|---|---|---|---|
| Looking inside: 0.98 and 0.65 | `simple_world/plateau.py`, `probe.py` | `python plateau.py 0 work` then `python probe.py 0 work/ckpt_1_s0_1500.pt work` (add `fresh` for the untrained network) | `probe/` |
| How strong the corrections are | `simple_world/pull_by_row_type.py` | `python pull_by_row_type.py work/pull.json 0 1 2 3 4 5 6 7` | `pull_by_row_type.txt` |
| Main table | `simple_world/train.py` | `python train.py ARM SEED work`, arms `O`, `U`, `N`, `P`, seeds 16–23 | `simple/` |
| More disputed examples | `noisy_world/world.py` | `python world.py ARM SEED work`, arms `R`, `S`, seeds 0–7 | `noisy/` |
| Harder world, push by pairs | `noisy_world/train_push.py` | `python train_push.py L0 SEED work work`, then arms `L0P`, `L0N` | `noisy/` |
| The third answer, "neither" | `noisy_world/train_none.py` | `python train_none.py K SEED work work` (needs the `L0` checkpoint from the previous line) | `noisy/` |
| Silence on coins | `noisy_world/observe_seeds*.py` | `python observe_seeds0-7.py SEED work work` (needs the `L0` checkpoint) | `silence/` |

Run the scripts from inside their folder.

## Parameters

**Network.** Embedding 32, two convolutions of 64 channels, mean and max pooling (128 row features), an 8-number description of the game averaged over its example rows, an answer head with 64 hidden units. Adam, lr 10⁻³, 128 games per step, 6 example rows (two halves of 3) and 4 questions per game.

**Helper.** 128-32-1 on the row features, no gradient into the main network, Adam, lr 10⁻³.

**Push.** Extra loss term −κ·c·(z·u): z is the description of the game, u the direction of least variance of z just before the push starts, c the mean of correction × row type over the game's questions, κ the mean length of the gradient of the logit with respect to z. Not tuned. A game is no longer pushed once it has moved by 4 along u. In the simple world the push runs at full strength on steps 1000–1900 and fades to zero by step 3100.

## Notes

- The scripts were written in the course of a longer research series. Comments inside the code and some keys in the result files are in Russian; file headers are in English. Some arms belong to other experiments and are marked as not used in the article.
- Seeds fix the random stream, but floating-point results differ slightly between CPUs and PyTorch versions, so a rerun follows the saved curves closely rather than digit for digit.

## Related work

- P. Gopalani, W. Hu. [What Happens During the Loss Plateau? Understanding Abrupt Learning in Transformers](https://arxiv.org/abs/2506.13688).
- C. F. Park et al. [Emergence of Hidden Capabilities: Exploring Learning Dynamics in Concept Space](https://arxiv.org/abs/2406.19370).
- T. Yu et al. [Gradient Surgery for Multi-Task Learning](https://arxiv.org/abs/2001.06782) (PCGrad).

## License

MIT, see [LICENSE](LICENSE).
