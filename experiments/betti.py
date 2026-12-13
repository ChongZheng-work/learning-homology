"""Train every model to predict (b0, b1, b2) and test on larger complexes.

    python experiments/betti.py            # full run (≈ 40 min on 2 CPU cores)
    python experiments/betti.py --quick    # smoke test
    python experiments/betti.py --models hasse-morse-local --seeds 1

Writes one ``results/betti/<model>.json`` per model, then the combined
``results/betti.json`` and the table ``results/betti.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from hassenet import FVectorMLP, GraphGIN, HasseNet, collate, make_dataset

ROOT = Path(__file__).resolve().parents[1]

MODELS = {
    "fvector-mlp": ("f-vector MLP", lambda: FVectorMLP()),
    "gin": ("GIN on the 1-skeleton", lambda: GraphGIN()),
    "hasse-direct": ("HasseNet", lambda: HasseNet()),
    "hasse-rank": ("HasseNet + rank head", lambda: HasseNet(head="rank")),
    "hasse-morse": ("HasseNet + Morse field + Morse head", lambda: HasseNet(morse=True, head="morse")),
    "hasse-direct-local": ("HasseNet, local readout", lambda: HasseNet(readout="local")),
    "hasse-rank-local": (
        "HasseNet + rank head, local readout",
        lambda: HasseNet(head="rank", readout="local"),
    ),
    "hasse-morse-local": (
        "HasseNet + Morse field + Morse head, local readout",
        lambda: HasseNet(morse=True, head="morse", readout="local"),
    ),
}

SPLITS = {  # name: (number of vertices, seed offset)
    "test": ((10, 20), 1),
    "larger": ((30, 45), 2),
    "largest": ((60, 80), 3),
}


def batches(data, size, shuffle, gen=None):
    order = torch.randperm(len(data), generator=gen) if shuffle else torch.arange(len(data))
    for i in range(0, len(data), size):
        yield collate([data[j] for j in order[i : i + size].tolist()])


@torch.no_grad()
def evaluate(model, data) -> dict:
    model.eval()
    preds, true = [], []
    for b in batches(data, 128, False):
        preds.append(model(b))
        true.append(b.betti)
    p, t = torch.cat(preds), torch.cat(true)
    r = p.round().clamp(min=0)
    return {
        "exact": (r == t).all(1).float().mean().item(),
        "exact_per_dim": (r == t).float().mean(0).tolist(),
        "mae_per_dim": (p - t).abs().mean(0).tolist(),
    }


def train(key, train_set, val_set, epochs, lr, seed):
    torch.manual_seed(seed)
    model = MODELS[key][1]()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * math.ceil(len(train_set) / 32)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    gen = torch.Generator().manual_seed(seed)
    best, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        for b in batches(train_set, 32, True, gen):
            loss = torch.nn.functional.smooth_l1_loss(model(b), b.betti)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        acc = evaluate(model, val_set)["exact"]
        if acc >= best:
            best, best_state = acc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best


def summarize(results) -> str:
    lines = [
        "Exact-match accuracy (all three Betti numbers right after rounding), mean ± std over seeds. "
        "Trained on complexes with 10–20 vertices only.",
        "",
        "| model | parameters | test (10–20 vertices) | larger (30–45) | largest (60–80) |",
        "|---|---|---|---|---|",
    ]
    for r in results["models"].values():
        cells = []
        for split in SPLITS:
            xs = [run[split]["exact"] for run in r["runs"]]
            mean = sum(xs) / len(xs)
            std = (sum((x - mean) ** 2 for x in xs) / len(xs)) ** 0.5
            cells.append(f"{100 * mean:.1f} ± {100 * std:.1f} %")
        lines.append(f"| {r['name']} | {r['parameters']:,} | " + " | ".join(cells) + " |")
    g = results["greedy_morse"]
    lines.append(
        "| *greedy discrete gradient, critical cells (no learning)* | 0 | "
        + " | ".join(f"{100 * g[s]:.1f} %" for s in SPLITS)
        + " |"
    )
    lines += [
        "",
        "Mean absolute error per Betti number on the largest complexes (mean over seeds):",
        "",
        "| model | b0 | b1 | b2 |",
        "|---|---|---|---|",
    ]
    for r in results["models"].values():
        maes = [sum(run["largest"]["mae_per_dim"][d] for run in r["runs"]) / len(r["runs"]) for d in range(3)]
        lines.append(f"| {r['name']} | " + " | ".join(f"{x:.2f}" for x in maes) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=5000)
    ap.add_argument("--test", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument(
        "--summarize", action="store_true", help="only rebuild results/betti.md from results/betti/"
    )
    args = ap.parse_args()
    if args.summarize:
        write_summary()
        return
    if args.quick:
        args.train, args.test, args.epochs, args.seeds = 400, 100, 3, 1
    torch.set_num_threads(args.threads)

    t0 = time.time()
    train_set = make_dataset(args.train, (10, 20), seed=0)
    val_set = make_dataset(args.test // 2, (10, 20), seed=100)
    tests = {name: make_dataset(args.test, nv, seed=100 + off) for name, (nv, off) in SPLITS.items()}
    print(f"datasets ready in {time.time() - t0:.0f}s", flush=True)

    greedy = {
        name: torch.stack([(ex.morse_vector == ex.betti).all() for ex in data]).float().mean().item()
        for name, data in tests.items()
    }
    out_dir = ROOT / "results" / "betti"
    for key in args.models:
        runs = []
        for seed in range(args.seeds):
            t = time.time()
            model, val = train(key, train_set, val_set, args.epochs, args.lr, seed)
            run = {"seed": seed, "val_exact": val, "seconds": time.time() - t}
            run.update({name: evaluate(model, data) for name, data in tests.items()})
            runs.append(run)
            print(
                f"{key:18s} seed {seed}: "
                + "  ".join(f"{n} {100 * run[n]['exact']:.1f}%" for n in SPLITS)
                + f"  ({run['seconds']:.0f}s)",
                flush=True,
            )
        result = {
            "name": MODELS[key][0],
            "parameters": sum(p.numel() for p in model.parameters()),
            "runs": runs,
            "greedy_morse": greedy,
            "config": vars(args),
        }
        if not args.quick:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{key}.json").write_text(json.dumps(result, indent=1))
        else:
            print(summarize(collect({key: result})))
    if not args.quick:
        write_summary()


def collect(per_model: dict) -> dict:
    """Combine per-model results (in the order of MODELS) into one dict."""
    keys = [k for k in MODELS if k in per_model]
    first = per_model[keys[0]]
    return {
        "config": first["config"],
        "greedy_morse": first["greedy_morse"],
        "models": {k: {f: per_model[k][f] for f in ("name", "parameters", "runs")} for k in keys},
    }


def write_summary() -> None:
    files = {p.stem: json.loads(p.read_text()) for p in (ROOT / "results" / "betti").glob("*.json")}
    results = collect(files)
    (ROOT / "results" / "betti.json").write_text(json.dumps(results, indent=1))
    (ROOT / "results" / "betti.md").write_text(summarize(results))
    print(summarize(results))


if __name__ == "__main__":
    main()
