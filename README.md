# learning-homology

[![CI](https://github.com/ChongZheng-work/learning-homology/actions/workflows/ci.yml/badge.svg)](https://github.com/ChongZheng-work/learning-homology/actions/workflows/ci.yml)

**Can a graph neural network learn homology? Message passing on Hasse diagrams,
with discrete Morse theory as an inductive bias.** Written in plain PyTorch
(no graph library).

The task: given a simplicial 2-complex, predict its Betti numbers
(b0, b1, b2): the number of connected components, independent loops and
enclosed voids. Exact answers come from linear algebra over ℚ; the question is
what a *local* learner, a message-passing network, can get right, and whether
it still works on complexes larger than any it was trained on.

The models are trained on 5,000 random complexes with 10–20 vertices (45 cells
on average) and tested on 1,000 new complexes each with 10–20, 30–45 and 60–80
vertices (45, 118 and 223 cells on average; mean b1 = 5, 17 and 35).

## Results

![results](figures/size_generalization.png)

Exact-match accuracy (all three Betti numbers right after rounding), mean ± std over seeds. Trained on complexes with 10–20 vertices only.

| model | parameters | test (10–20 vertices) | larger (30–45) | largest (60–80) |
|---|---|---|---|---|
| f-vector MLP | 4,611 | 47.9 ± 1.2 % | 14.1 ± 0.7 % | 3.0 ± 2.0 % |
| GIN on the 1-skeleton | 50,952 | 84.7 ± 1.1 % | 43.4 ± 2.3 % | 10.6 ± 3.5 % |
| HasseNet | 199,619 | 92.8 ± 0.4 % | 68.2 ± 0.4 % | 28.6 ± 5.7 % |
| HasseNet + rank head | 199,490 | 92.0 ± 0.4 % | 58.4 ± 8.4 % | 14.8 ± 7.9 % |
| HasseNet + Morse field + Morse head | 199,682 | 93.8 ± 0.2 % | 66.5 ± 2.9 % | 11.7 ± 2.1 % |
| HasseNet, local readout | 154,177 | 89.1 ± 0.5 % | 12.5 ± 0.7 % | 5.0 ± 0.2 % |
| HasseNet + rank head, local readout | 154,177 | 90.6 ± 0.7 % | 15.9 ± 0.7 % | 5.8 ± 0.5 % |
| HasseNet + Morse field + Morse head, local readout | 154,369 | 77.5 ± 11.1 % | 27.6 ± 9.7 % | 6.6 ± 1.7 % |
| *greedy discrete gradient, critical cells (no learning)* | 0 | 51.6 % | 8.6 % | 1.1 % |

Mean absolute error per Betti number on the largest complexes (mean over seeds):

| model | b0 | b1 | b2 |
|---|---|---|---|
| f-vector MLP | 1.75 | 2.01 | 1.04 |
| GIN on the 1-skeleton | 0.83 | 1.68 | 0.92 |
| HasseNet | 0.62 | 0.79 | 0.28 |
| HasseNet + rank head | 1.06 | 0.84 | 0.60 |
| HasseNet + Morse field + Morse head | 1.16 | 1.22 | 0.27 |
| HasseNet, local readout | 2.51 | 2.30 | 0.14 |
| HasseNet + rank head, local readout | 2.33 | 2.29 | 0.14 |
| HasseNet + Morse field + Morse head, local readout | 2.35 | 2.42 | 0.22 |

**What this shows.**

* **The cell structure matters.** Seeing every simplex, with separate messages
  from faces and from cofaces (HasseNet), beats seeing the graph plus triangle
  counts (GIN) and seeing only the counts (f-vector MLP), at every size:
  93 / 85 / 48 % on training sizes and 29 / 11 / 3 % on complexes 4–5 times
  larger. The f-vector MLP's 48 % is a useful floor: it knows the Euler
  characteristic χ, and a third of the small complexes are connected with
  b2 = 0, so that b1 = 1 − χ.
* **A Morse field helps in distribution, not beyond it.** The greedy gradient
  field alone is already exact on 52 % of small complexes. Giving it to
  HasseNet and predicting only how many critical cells cancel gives the best
  accuracy on training sizes (94 %), but the number of
  cancelling cells grows from 1.2 per complex on training sizes to 9.8 on the
  largest ones, beyond anything the model saw, and accuracy drops to 12 %.
* **Built-in algebra and local readouts do not fix extrapolation.** Predicting
  boundary ranks (so that Euler–Poincaré holds exactly) or adding up per-cell
  contributions with no layer after the sum were meant to make the output
  scale with the complex. Both generalize worse than the plain model. The
  local readout does give the best b2 error (0.14), because a void is
  detected locally, but b0 and b1 are global: whether an edge closes a cycle
  depends on paths of any length, and a 6-layer network sees six steps away.
* **Close, not exact.** On the largest complexes (mean b1 ≈ 35) HasseNet's
  mean absolute errors are 0.6, 0.8 and 0.3, so a wrong answer is usually off
  by one in one number. A message-passing network estimates homology well;
  exact homology still needs exact linear algebra (or a reduction with
  guarantees, such as discrete Morse theory).

Each number is the mean over 3 training seeds; models are selected on a
validation set of training-size complexes only (best epoch out of 60).

## Models

| model | sees | predicts |
|---|---|---|
| f-vector MLP | the numbers of vertices, edges and triangles | b directly |
| GIN on the 1-skeleton | the graph; each vertex knows its degree and how many triangles contain it | b directly |
| **HasseNet** | every simplex is a node of the Hasse diagram; messages go from faces to cofaces and back, with separate weights | b directly |
| HasseNet + rank head | same | the ranks r1, r2 ≥ 0 of the boundary maps; then b = (f0 − r1, f1 − r1 − r2, f2 − r2) |
| **HasseNet + Morse field + Morse head** | same, and each cell is marked as critical, paired upward or paired downward in a greedy discrete gradient field | the ranks s1, s2 ≥ 0 of the boundary maps of the *Morse complex*; then b = (m0 − s1, m1 − s1 − s2, m2 − s2) |

Every HasseNet variant also has a *local* readout (`readout="local"`): each
cell predicts its own contribution (to b_d, or the probability that this edge
is in a spanning forest, or that this critical cell cancels) and the
contributions are summed, with no layer after the sum.

The Morse model uses the main theorem of discrete Morse theory (Forman): a
discrete gradient field with m_i critical cells of dimension i gives a chain
complex with m_i generators in degree i and the same homology. So
b_i = m_i − rank ∂_i − rank ∂_{i+1}, which makes the Euler–Poincaré formula
and the strong Morse inequalities hold by construction. The network only has
to learn how many critical cells *cancel*, which is usually a small number,
instead of the ranks of matrices with hundreds of rows.

![example](figures/morse_field_example.png)

*One training-sized complex (18 vertices, 30 edges, 9 triangles). A greedy
gradient field pairs most cells; 3 vertices and 6 edges stay critical, while
the true Betti numbers are (1, 4, 0). Two critical vertex–edge pairs cancel in
the Morse complex, and that number (s1 = 2, s2 = 0) is what the Morse head
predicts.*

## Data

`hassenet.data.sample_complex` draws, with equal probability,

* the 2-skeleton of the Vietoris–Rips complex of random points in the unit
  square, with radius ∝ n^(−1/2) so the mean degree stays constant, and with
  40–90 % of the triangles kept (dropping triangles opens holes), or
* an Erdős–Rényi graph with mean degree 2.5–5 whose triangles are each filled
  with probability 0.3–0.9 (a Linial–Meshulam-type model).

Labels and gradient fields come from
[discrete-morse-py](https://github.com/ChongZheng-work/discrete-morse-py)
(`betti_numbers`, `greedy_gradient_field`).

## Usage

```python
from hassenet import HasseNet, collate, make_dataset

data = make_dataset(1000, (10, 20), seed=0)    # list of Example
model = HasseNet(morse=True, head="morse")
batch = collate(data[:32])
pred = model(batch)                           # [32, 3], compare with batch.betti
```

```bash
python experiments/betti.py              # the full experiment (CPU)
python experiments/betti.py --quick      # smoke test (also run in CI)
python experiments/plot_figures.py
```

## Tests

`pytest` checks the data (Betti numbers of the torus, RP², S², a cycle; the
Euler characteristic of every example; that matched cells come in (d, d+1)
pairs), that every model's predictions are invariant under batching and under
relabelling the cells, that the rank heads satisfy Euler–Poincaré and the Morse
inequalities, and that HasseNet can fit a small set.

## Install

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,experiments]"    # pulls discrete-morse from GitHub
pytest
```

## Related

* [discrete-morse-py](https://github.com/ChongZheng-work/discrete-morse-py): computational discrete Morse theory (labels and gradient fields)
* [torch-persistence](https://github.com/ChongZheng-work/torch-persistence): differentiable persistent homology for PyTorch
* [discrete-morse-lean](https://github.com/ChongZheng-work/discrete-morse-lean): Lean 4 formalization

Apache-2.0 · Chong Zheng
