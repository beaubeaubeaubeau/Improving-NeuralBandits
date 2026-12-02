# Improving NeuralBandits: Thompson Sampling for Neural Committee Bandits

This project reimplements and extends the committee methods from
["A Neural Networks Committee for the Contextual Bandit Problem"](https://arxiv.org/abs/1409.8191)
(Allesiardo, Féraud, and Bouneffouf, 2014). It compares epsilon-greedy
exploration with a residual-based Thompson sampling variant in NeuralBandit2
and NeuralBandit3.

Each candidate model uses one neural network per action. NeuralBandit2 uses
EXP3 to select a candidate model for each round; NeuralBandit3 uses a separate
EXP3 selector for each action. The Thompson variant adds an approximate
diagonal linear-Gaussian residual model to each candidate's action prediction.
It repeatedly samples scores, estimates action probabilities from the winning
counts, and mixes in uniform exploration. The residual model is not a
posterior over neural-network weights.

## Setup

Create a Python virtual environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The scripts fetch the [UCI Forest Cover Type dataset](https://archive.ics.uci.edu/dataset/31/covertype)
using `ucimlrepo`, so downloading the dataset requires network access.

## Main experiment

From the repository root, run:

```bash
python main.py
```

The script compares uniform random selection and the epsilon-greedy and
Thompson variants of both committees. Its settings are constants at the top
of `main.py`:

- 100,000 rounds and five runs, with seeds starting at 0.
- Seven actions, corresponding to the seven cover types.
- Fifteen candidate models: hidden-layer sizes 1, 5, 25, 50, and 100,
  combined with learning rates 0.01, 0.1, and 1.0.
- Action exploration parameter 0.005 and EXP3 model exploration parameter 0.1.
- Thompson defaults: 128 score samples, prior variance 0.1, and observation
  variance 1.0.
- Label rotation every 25,000 rounds (`DRIFT_EVERY = 25000`). Set
  `DRIFT_EVERY = 0` in `main.py` for a stationary experiment.

Each run starts at a randomly selected dataset position and then follows the
existing row order, wrapping around as needed. The first ten features are
standardized online using the current and previous observations, with the
standard-deviation denominator floored at 1; the remaining features are left
unchanged. Methods in a run receive the same sequence of contexts.

The reward is 1 for the correct class and 0 otherwise. Cumulative regret is
measured against an oracle that always selects the correct class, so it equals
the number of incorrect predictions. Final accuracy is `1 - regret / rounds`.
The plotted line is the mean across runs, and the shaded region is one
population standard deviation above and below the mean.

The main script writes `cumulative_regret.png` and, after the plot window is
closed, `curves_100k.npz`. The `.npz` file contains one array per method,
with rows representing runs and columns representing rounds. These filenames
are reused on every run: rename the outputs before running a different
configuration if you want to keep both. The saved arrays do not record the
configuration, so keep a separate record of the settings used.

To replot `curves_100k.npz`, run `python plot_curves.py`. This script plots
mean curves without the standard-deviation shading and overwrites
`cumulative_regret.png`. Edit its input filename to plot another saved `.npz`
file.

## Ablations

```bash
python ablations.py
```

The ablations run on stationary data for 50,000 rounds and five runs, using a
smaller four-model committee. The baseline includes epsilon-greedy and the
default Thompson variant. The other configurations test Thompson sampling
with observation variance `1e9` (`no_learning`), prior variance `1.0`, or
16 score samples. The `no_learning` setting slows residual adaptation rather
than disabling it exactly; it changes both mean adaptation and uncertainty
reduction.

The script prints mean final regret, population standard deviation, and mean
accuracy, and writes one `curves_ablation_*.npz` file per configuration. These
files are overwritten by subsequent ablation runs.

## Interpretation and limitations

This is a reimplementation and extension, not an exact reproduction of the
original paper. Among other differences, the original uses binarized features
and a different regret reference; its reported regret values are not directly
comparable to this project's correct-label oracle regret.

In the NeuralBandit2 Thompson implementation, action probabilities are
recomputed with fresh Monte Carlo samples during the update. The probability
used to weight the neural-network loss may therefore differ from the
probability used when the action was selected. Results should be interpreted
with this limitation in mind.
