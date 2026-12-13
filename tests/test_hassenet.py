import itertools

import discrete_morse as dm
import numpy as np
import pytest
import torch
from discrete_morse import examples

from hassenet import (
    Example,
    FVectorMLP,
    GraphGIN,
    HasseNet,
    collate,
    make_dataset,
    sample_complex,
    to_example,
)

torch.set_num_threads(1)


@pytest.fixture(scope="module")
def data():
    return make_dataset(40, (8, 16), seed=0)


ALL_MODELS = [
    lambda: FVectorMLP(),
    lambda: GraphGIN(),
    lambda: HasseNet(),
    lambda: HasseNet(head="rank"),
    lambda: HasseNet(morse=True, head="morse"),
    lambda: HasseNet(readout="local"),
    lambda: HasseNet(head="rank", readout="local"),
    lambda: HasseNet(morse=True, head="morse", readout="local"),
]


def test_known_complexes():
    for K, betti in [
        (examples.torus(), (1, 2, 1)),
        (examples.projective_plane(), (1, 0, 0)),
        (examples.sphere(2), (1, 0, 1)),
        (examples.cycle_graph(5), (1, 1, 0)),
    ]:
        ex = to_example(K)
        assert tuple(ex.betti.int().tolist()) == betti
        assert (ex.morse_vector >= ex.betti).all()  # weak Morse inequalities


def test_example_tensors_are_consistent(data):
    for ex in data:
        f = ex.f_vector.int().tolist()
        assert [int((ex.dims == d).sum()) for d in range(3)] == f
        face, coface = ex.boundary
        assert (ex.dims[coface] == ex.dims[face] + 1).all()
        assert ex.boundary.shape[1] == 2 * f[1] + 3 * f[2]
        assert ex.graph_edges.shape == (2, f[1])
        assert ex.vertex_features[:, 1].sum() == 2 * f[1]  # handshake lemma
        assert ex.vertex_features[:, 2].sum() == 3 * f[2]
        crit = [int(((ex.dims == d) & (ex.morse == 0)).sum()) for d in range(3)]
        assert crit == ex.morse_vector.int().tolist()
        # matched cells come in (d, d+1) pairs, so the Euler characteristic is preserved
        chi = f[0] - f[1] + f[2]
        b, m = ex.betti.int().tolist(), crit
        assert b[0] - b[1] + b[2] == chi == m[0] - m[1] + m[2]


def test_sampler_is_reproducible():
    a = sample_complex((10, 20), np.random.default_rng(7))
    b = sample_complex((10, 20), np.random.default_rng(7))
    assert a.simplices == b.simplices


@pytest.mark.parametrize("make", ALL_MODELS)
def test_batching_does_not_change_predictions(make, data):
    torch.manual_seed(0)
    model = make().eval()
    with torch.no_grad():
        together = model(collate(data[:6]))
        alone = torch.cat([model(collate([ex])) for ex in data[:6]])
    torch.testing.assert_close(together, alone, atol=1e-4, rtol=1e-4)


def _relabel(ex: Example, perm: torch.Tensor) -> Example:
    """The same complex with cells listed in the order ``perm`` (vertices kept first)."""
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(len(perm))
    return Example(
        dims=ex.dims[perm],
        boundary=inv[ex.boundary],
        morse=ex.morse[perm],
        graph_edges=ex.graph_edges.flip(0),
        vertex_features=ex.vertex_features,
        f_vector=ex.f_vector,
        betti=ex.betti,
        morse_vector=ex.morse_vector,
    )


@pytest.mark.parametrize("make", ALL_MODELS)
def test_predictions_do_not_depend_on_cell_order(make, data):
    torch.manual_seed(0)
    model = make().eval()
    ex = data[3]
    perm = torch.randperm(ex.n_cells)
    with torch.no_grad():
        torch.testing.assert_close(
            model(collate([ex])), model(collate([_relabel(ex, perm)])), atol=1e-4, rtol=1e-4
        )


def test_rank_heads_respect_euler_and_morse_inequalities(data):
    b = collate(data)
    for (head, base), readout in itertools.product(
        [("rank", b.f_vector), ("morse", b.morse_vector)], ["pooled", "local"]
    ):
        model = HasseNet(morse=head == "morse", head=head, readout=readout).eval()
        with torch.no_grad():
            p = model(b)
        chi = b.f_vector[:, 0] - b.f_vector[:, 1] + b.f_vector[:, 2]
        torch.testing.assert_close(p[:, 0] - p[:, 1] + p[:, 2], chi)
        assert (p <= base + 1e-6).all()


def test_head_validation():
    with pytest.raises(ValueError):
        HasseNet(head="morse")
    with pytest.raises(ValueError):
        HasseNet(head="nope")
    with pytest.raises(ValueError):
        HasseNet(readout="nope")


def test_local_morse_head_ignores_matched_cells(data):
    """With the local Morse head, s1 <= #critical edges and s2 <= #critical triangles."""
    b = collate(data)
    model = HasseNet(morse=True, head="morse", readout="local").eval()
    with torch.no_grad():
        p = model(b)
    s1 = b.morse_vector[:, 0] - p[:, 0]
    s2 = b.morse_vector[:, 2] - p[:, 2]
    assert (s1 <= b.morse_vector[:, 1] + 1e-5).all() and (s2 <= b.morse_vector[:, 2] + 1e-5).all()
    assert (s1 >= 0).all() and (s2 >= 0).all()


def test_hassenet_fits_a_small_set(data):
    torch.manual_seed(0)
    model = HasseNet(hidden=32, layers=4)
    opt = torch.optim.Adam(model.parameters(), 3e-3)
    b = collate(data)
    first = None
    for _ in range(150):
        loss = (model(b) - b.betti).abs().mean()
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.2 * first


def test_morse_field_matches_library():
    K = examples.torus()
    ex = to_example(K)
    V = dm.greedy_gradient_field(K)
    assert int((ex.morse != 0).sum()) == 2 * len(V.pairs)
