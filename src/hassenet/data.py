"""Random simplicial complexes, their homology, and tensors for learning.

Labels (Betti numbers over ℚ) and discrete gradient fields are computed with
`discrete-morse <https://github.com/ChongZheng-work/discrete-morse-py>`_.
"""

from __future__ import annotations

from dataclasses import dataclass

import discrete_morse as dm
import numpy as np
import torch


def geometric_complex(
    n: int, radius: float, keep_triangles: float, rng: np.random.Generator, return_points: bool = False
):
    """The 2-skeleton of the Vietoris–Rips (flag) complex of ``n`` random points
    in the unit square, with each triangle kept with probability
    ``keep_triangles`` (dropping triangles opens holes). With
    ``return_points=True`` also returns the ``[n, 2]`` point coordinates."""
    P = rng.random((n, 2))
    D = np.linalg.norm(P[:, None] - P[None], axis=-1)
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if D[i, j] < radius]
    adj: dict[int, set[int]] = {i: set() for i in range(n)}
    for i, j in edges:
        adj[i].add(j)
        adj[j].add(i)
    tris = [(i, j, k) for i, j in edges for k in sorted(adj[i] & adj[j]) if k > j]
    tris = [t for t in tris if rng.random() < keep_triangles]
    K = dm.SimplicialComplex([[i] for i in range(n)] + edges + tris)
    return (K, P) if return_points else K


def random_2_complex(
    n: int, p_edge: float, p_triangle: float, rng: np.random.Generator
) -> dm.SimplicialComplex:
    """An Erdős–Rényi graph ``G(n, p_edge)`` with each of its triangles filled
    with probability ``p_triangle`` (a Linial–Meshulam-type model)."""
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < p_edge]
    adj: dict[int, set[int]] = {i: set() for i in range(n)}
    for i, j in edges:
        adj[i].add(j)
        adj[j].add(i)
    tris = [
        (i, j, k) for i, j in edges for k in sorted(adj[i] & adj[j]) if k > j and rng.random() < p_triangle
    ]
    return dm.SimplicialComplex([[i] for i in range(n)] + edges + tris)


def sample_complex(n_range: tuple[int, int], rng: np.random.Generator) -> dm.SimplicialComplex:
    """Half geometric complexes, half random 2-complexes, with ``n`` vertices
    uniform in ``n_range``; parameters are scaled so that the expected degree
    does not grow with ``n``."""
    n = int(rng.integers(n_range[0], n_range[1] + 1))
    if rng.random() < 0.5:
        radius = float(rng.uniform(0.9, 1.3)) / np.sqrt(n)
        return geometric_complex(n, radius, float(rng.uniform(0.4, 0.9)), rng)
    return random_2_complex(n, float(rng.uniform(2.5, 5.0)) / n, float(rng.uniform(0.3, 0.9)), rng)


MORSE_STATES = 3  # critical, matched with a coface, matched with a face


@dataclass
class Example:
    """One complex as tensors.

    * ``dims`` — dimension of each cell (all simplices of the complex);
    * ``boundary`` — ``[2, E]`` (face, coface) pairs of the Hasse diagram;
    * ``morse`` — state of each cell in a greedy discrete gradient field;
    * ``graph_edges`` — ``[2, E1]`` vertex pairs of the 1-skeleton (as indices
      into the vertices), ``vertex_features`` — degree and triangle count;
    * ``f_vector`` and ``betti`` — ``(f0, f1, f2)`` and ``(b0, b1, b2)``;
    * ``morse_vector`` — critical cells of the greedy field per dimension.
    """

    dims: torch.Tensor
    boundary: torch.Tensor
    morse: torch.Tensor
    graph_edges: torch.Tensor
    vertex_features: torch.Tensor
    f_vector: torch.Tensor
    betti: torch.Tensor
    morse_vector: torch.Tensor

    @property
    def n_cells(self) -> int:
        return len(self.dims)

    @property
    def n_vertices(self) -> int:
        return int((self.dims == 0).sum())


def _pad3(v) -> list[int]:
    v = list(v)[:3]
    return v + [0] * (3 - len(v))


def to_example(K: dm.SimplicialComplex) -> Example:
    dims = torch.tensor(K.dims, dtype=torch.long)
    pairs = K.covering_pairs()
    boundary = torch.tensor(pairs, dtype=torch.long).t().reshape(2, -1)
    V = dm.greedy_gradient_field(K)
    morse = torch.zeros(len(K), dtype=torch.long)
    for f, c in V.pairs:
        morse[f], morse[c] = 1, 2
    vertex_ids = K.cells(0)
    vpos = {c: i for i, c in enumerate(vertex_ids)}
    gedges = [[vpos[f] for f, _ in K.faces(e)] for e in K.cells(1)]
    graph_edges = torch.tensor(gedges, dtype=torch.long).t().reshape(2, -1)
    deg = torch.zeros(len(vertex_ids))
    tri = torch.zeros(len(vertex_ids))
    for e in gedges:
        deg[e[0]] += 1
        deg[e[1]] += 1
    for t in K.cells(2):
        for v in K.simplices[t]:
            tri[vpos[K.index[(v,)]]] += 1
    betti = dm.betti_numbers(K, "Q")
    return Example(
        dims=dims,
        boundary=boundary,
        morse=morse,
        graph_edges=graph_edges,
        vertex_features=torch.stack([torch.ones_like(deg), deg, tri], 1),
        f_vector=torch.tensor(_pad3(K.f_vector), dtype=torch.float32),
        betti=torch.tensor(_pad3(betti), dtype=torch.float32),
        morse_vector=torch.tensor(_pad3(V.morse_vector), dtype=torch.float32),
    )


def make_dataset(n: int, n_range: tuple[int, int], seed: int) -> list[Example]:
    rng = np.random.default_rng(seed)
    return [to_example(sample_complex(n_range, rng)) for _ in range(n)]


@dataclass
class Batch:
    dims: torch.Tensor
    boundary: torch.Tensor
    morse: torch.Tensor
    cell_graph: torch.Tensor  # graph index of each cell
    graph_edges: torch.Tensor
    vertex_features: torch.Tensor
    vertex_graph: torch.Tensor
    f_vector: torch.Tensor
    betti: torch.Tensor
    morse_vector: torch.Tensor
    n_graphs: int


def collate(examples: list[Example]) -> Batch:
    cell_off = vert_off = 0
    parts: dict[str, list] = {
        k: []
        for k in ("dims", "boundary", "morse", "cell_graph", "graph_edges", "vertex_features", "vertex_graph")
    }
    for g, ex in enumerate(examples):
        parts["dims"].append(ex.dims)
        parts["morse"].append(ex.morse)
        parts["boundary"].append(ex.boundary + cell_off)
        parts["cell_graph"].append(torch.full((ex.n_cells,), g, dtype=torch.long))
        parts["graph_edges"].append(ex.graph_edges + vert_off)
        parts["vertex_features"].append(ex.vertex_features)
        parts["vertex_graph"].append(torch.full((ex.n_vertices,), g, dtype=torch.long))
        cell_off += ex.n_cells
        vert_off += ex.n_vertices
    return Batch(
        dims=torch.cat(parts["dims"]),
        boundary=torch.cat(parts["boundary"], 1),
        morse=torch.cat(parts["morse"]),
        cell_graph=torch.cat(parts["cell_graph"]),
        graph_edges=torch.cat(parts["graph_edges"], 1),
        vertex_features=torch.cat(parts["vertex_features"]),
        vertex_graph=torch.cat(parts["vertex_graph"]),
        f_vector=torch.stack([ex.f_vector for ex in examples]),
        betti=torch.stack([ex.betti for ex in examples]),
        morse_vector=torch.stack([ex.morse_vector for ex in examples]),
        n_graphs=len(examples),
    )
