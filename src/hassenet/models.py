"""Models that predict Betti numbers ``(b0, b1, b2)`` of a simplicial complex.

All message passing is written with ``index_add_`` (no graph library), on
batches built by :func:`hassenet.data.collate`.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .data import MORSE_STATES, Batch


def scatter_sum(src: Tensor, index: Tensor, n: int) -> Tensor:
    out = src.new_zeros((n,) + src.shape[1:])
    return out.index_add_(0, index, src)


def mlp(d_in: int, d_hidden: int, d_out: int, layers: int = 2) -> nn.Sequential:
    mods: list[nn.Module] = []
    d = d_in
    for _ in range(layers - 1):
        mods += [nn.Linear(d, d_hidden), nn.ReLU()]
        d = d_hidden
    mods.append(nn.Linear(d, d_out))
    return nn.Sequential(*mods)


class FVectorMLP(nn.Module):
    """Sees only the numbers of vertices, edges and triangles."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = mlp(3, hidden, 3, layers=3)

    def forward(self, b: Batch) -> Tensor:
        return self.net(b.f_vector / 10.0)


class GraphGIN(nn.Module):
    """A GIN (Xu et al., 2019) on the 1-skeleton; each vertex knows its degree
    and how many triangles contain it, but the network cannot see which."""

    def __init__(self, hidden: int = 64, layers: int = 5):
        super().__init__()
        self.inp = nn.Linear(3, hidden)
        self.convs = nn.ModuleList(mlp(hidden, hidden, hidden) for _ in range(layers))
        self.eps = nn.Parameter(torch.zeros(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.readout = mlp(2 * hidden, hidden, 3)

    def forward(self, b: Batch) -> Tensor:
        h = self.inp(b.vertex_features / torch.tensor([1.0, 5.0, 5.0]))
        src, dst = b.graph_edges
        n = len(h)
        for k, (conv, norm) in enumerate(zip(self.convs, self.norms, strict=True)):
            agg = scatter_sum(h[src], dst, n) + scatter_sum(h[dst], src, n)
            h = norm(h + conv((1 + self.eps[k]) * h + agg).relu())
        s = scatter_sum(h, b.vertex_graph, b.n_graphs)
        cnt = scatter_sum(torch.ones(n, 1), b.vertex_graph, b.n_graphs).clamp(min=1)
        return self.readout(torch.cat([s / 10.0, s / cnt], 1))


class HasseNet(nn.Module):
    """Message passing on the Hasse diagram of the face poset (a simplicial /
    cell-complex network in the spirit of Bodnar et al., 2021).

    Every simplex is a node, initialized by its dimension (and, with
    ``morse=True``, by its state in a discrete gradient field: critical,
    matched up, or matched down). Each layer aggregates separately over faces
    (boundary) and cofaces (coboundary). The readout sums and averages node
    states per dimension.

    ``head`` chooses what the readout predicts:

    * ``"direct"`` — the Betti numbers themselves;
    * ``"rank"`` — the ranks ``r1, r2 >= 0`` of the boundary maps, so that
      ``b = (f0 - r1, f1 - r1 - r2, f2 - r2)``;
    * ``"morse"`` (needs ``morse=True``) — the ranks ``s1, s2 >= 0`` of the
      boundary maps of the *Morse complex*, so that
      ``b = (m0 - s1, m1 - s1 - s2, m2 - s2)`` where ``m`` counts critical
      cells. These ranks are usually much smaller than ``r1, r2``.

    The last two heads build in the Euler–Poincaré formula (and, for
    ``"morse"``, the strong Morse inequalities): only two numbers are learned.

    ``readout`` chooses how cell states become those numbers:

    * ``"pooled"`` — sum and mean of the cell states per dimension, then an
      MLP (the usual graph-level readout);
    * ``"local"`` — every cell predicts its own contribution and the
      contributions are added up, with no layer after the sum. For
      ``"direct"`` each ``d``-cell adds a real number to ``b_d``; for the rank
      heads each edge (triangle) adds a probability to ``r1`` (``r2``): "is
      this edge in a spanning forest?"; for ``"morse"`` only critical edges and
      triangles contribute: "does this critical cell cancel?". A sum of local
      terms has no fixed range, so it can extrapolate to larger complexes.
    """

    HEADS = ("direct", "rank", "morse")
    READOUTS = ("pooled", "local")

    def __init__(
        self,
        hidden: int = 64,
        layers: int = 6,
        morse: bool = False,
        head: str = "direct",
        readout: str = "pooled",
        max_dim: int = 2,
    ):
        super().__init__()
        if head not in self.HEADS:
            raise ValueError(f"head must be one of {self.HEADS}")
        if readout not in self.READOUTS:
            raise ValueError(f"readout must be one of {self.READOUTS}")
        if head == "morse" and not morse:
            raise ValueError('head="morse" needs morse=True')
        if max_dim != 2 and head != "direct":
            raise ValueError("rank heads are implemented for 2-complexes")
        self.morse = morse
        self.head = head
        self.readout_kind = readout
        self.max_dim = max_dim
        self.dim_emb = nn.Embedding(max_dim + 1, hidden)
        self.morse_emb = nn.Embedding(MORSE_STATES, hidden) if morse else None
        self.up = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
        self.down = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
        self.update = nn.ModuleList(mlp(3 * hidden, hidden, hidden) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        if readout == "pooled":
            self.readout = mlp(2 * (max_dim + 1) * hidden, 2 * hidden, 3 if head == "direct" else 2)
        else:
            self.readout = mlp(hidden, hidden, 1)

    def embed(self, b: Batch) -> Tensor:
        """Final node states, one row per cell of the batch."""
        h = self.dim_emb(b.dims)
        if self.morse_emb is not None:
            h = h + self.morse_emb(b.morse)
        face, coface = b.boundary
        n = len(h)
        for up, down, upd, norm in zip(self.up, self.down, self.update, self.norms, strict=True):
            from_faces = scatter_sum(up(h)[face], coface, n)  # each coface collects its faces
            from_cofaces = scatter_sum(down(h)[coface], face, n)  # each face collects its cofaces
            h = norm(h + upd(torch.cat([h, from_faces, from_cofaces], 1)))
        return h

    def forward(self, b: Batch) -> Tensor:
        h = self.embed(b)
        if self.readout_kind == "local":
            return self._local(h, b)
        key = b.cell_graph * (self.max_dim + 1) + b.dims
        m = b.n_graphs * (self.max_dim + 1)
        s = scatter_sum(h, key, m)
        cnt = scatter_sum(torch.ones(len(h), 1), key, m).clamp(min=1)
        out = self.readout(torch.cat([s / 10.0, s / cnt], 1).view(b.n_graphs, -1))
        if self.head == "direct":
            return out
        r = nn.functional.softplus(out)
        return self._from_ranks(b, r[:, 0], r[:, 1])

    def _local(self, h: Tensor, b: Batch) -> Tensor:
        y = self.readout(h).squeeze(1)
        key = b.cell_graph * (self.max_dim + 1) + b.dims
        if self.head == "direct":
            return scatter_sum(y, key, b.n_graphs * (self.max_dim + 1)).view(b.n_graphs, -1)
        p = torch.sigmoid(y)
        if self.head == "morse":
            p = p * (b.morse == 0)  # only critical cells can cancel
        per_dim = scatter_sum(p, key, b.n_graphs * (self.max_dim + 1)).view(b.n_graphs, -1)
        return self._from_ranks(b, per_dim[:, 1], per_dim[:, 2])

    def _from_ranks(self, b: Batch, r1: Tensor, r2: Tensor) -> Tensor:
        base = b.f_vector if self.head == "rank" else b.morse_vector
        return base - torch.stack([r1, r1 + r2, r2], 1)


def morse_count_baseline(b: Batch) -> Tensor:
    """Not learned: the numbers of critical cells of a greedy gradient field,
    an upper bound for the Betti numbers (weak Morse inequalities)."""
    return b.morse_vector
