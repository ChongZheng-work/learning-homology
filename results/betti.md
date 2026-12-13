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
