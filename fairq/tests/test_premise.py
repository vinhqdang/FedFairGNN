import json
import math

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from src.premise.corruption import inject, inject_inter, undirected_pairs, symmetrise
from src.premise.defences import (coordinate_median, cosine_pairs, edge_stats, fedavg,
                                  multikrum, prune, repair_client, repair_score,
                                  repair_weights, trimmed_mean)
from src.premise.run import result_name, run


def _random_graph(n=60, m=150, seed=0):
    g = np.random.default_rng(seed)
    pairs = set()
    while len(pairs) < m:
        u, v = sorted(g.integers(0, n, size=2).tolist())
        if u != v:
            pairs.add((u, v))
    p = torch.tensor(sorted(pairs), dtype=torch.long).T
    ei, _ = symmetrise(p, torch.zeros(p.shape[1], dtype=torch.bool))
    return ei


def _directed(ei, mask):
    d = {}
    for (u, v), f in zip(ei.t().tolist(), mask.tolist()):
        assert (u, v) not in d, "duplicate directed edge"
        d[(u, v)] = f
    return d


# --------------------------------------------------------------------------- injection
def test_inject_counts_and_masks():
    n = 60
    ei = _random_graph(n=n, m=150)
    base = undirected_pairs(ei)
    m = base.shape[1]
    ei2, inj = inject(ei, n, 0.5, np.random.default_rng(0))
    d = _directed(ei2, inj)
    # counts: round(r*|E|) undirected injected, each stored in both directions
    assert int(inj.sum()) == 2 * round(0.5 * m)
    assert undirected_pairs(ei2).shape[1] == m + round(0.5 * m)
    # symmetric edge set, mask symmetric, no self loops
    assert all((v, u) in d and d[(v, u)] == f for (u, v), f in d.items())
    assert all(u != v for u, v in d)
    # original edges untouched and unflagged; injected ones are new
    orig = set(map(tuple, ei.t().tolist()))
    for (u, v), f in d.items():
        if (u, v) in orig:
            assert f is False
        else:
            assert f is True


def test_inject_inter_only_crosses_groups():
    n = 60
    ei = _random_graph(n=n, m=150, seed=3)
    s = torch.tensor(np.random.default_rng(1).integers(0, 2, size=n))
    ei2, inj = inject_inter(ei, n, 0.5, np.random.default_rng(2), s)
    d = _directed(ei2, inj)
    injected = [(u, v) for (u, v), f in d.items() if f]
    assert len(injected) == 2 * round(0.5 * undirected_pairs(ei).shape[1])
    assert all(int(s[u]) != int(s[v]) for u, v in injected)


# --------------------------------------------------------------------------- pruning / stats
def _edge_graph(specs):
    """specs: list of (group_u, group_v, delta). Each edge gets fresh nodes u (embedding
    (1,0)) and v (embedding (cos delta, sin delta)); cos(u, v) = cos(delta) exactly."""
    H, s, us, vs = [], [], [], []
    for gu, gv, delta in specs:
        i = len(s)
        s += [gu, gv]
        H += [[1.0, 0.0], [math.cos(delta), math.sin(delta)]]
        us.append(i)
        vs.append(i + 1)
    pairs = torch.tensor([us, vs], dtype=torch.long)
    ei, inj = symmetrise(pairs, torch.zeros(pairs.shape[1], dtype=torch.bool))
    return ei, inj, torch.tensor(H, dtype=torch.float32), torch.tensor(s, dtype=torch.long)


def test_prune_removes_exact_count():
    ei = _random_graph(n=60, m=150, seed=5)
    H = torch.randn(60, 8)
    s = torch.randint(0, 2, (60,))
    inj = torch.zeros(ei.shape[1], dtype=torch.bool)
    m = undirected_pairs(ei).shape[1]
    for p in (0.1, 0.3):
        ei2, _, st = prune(ei, inj, H, p, s, minority=1)
        assert undirected_pairs(ei2).shape[1] == m - round(p * m)
        assert st["n_removed"] == round(p * m)
        assert torch.equal(ei2, ei2.flip(0)) or set(map(tuple, ei2.t().tolist())) == \
            set(map(tuple, ei2.flip(0).t().tolist()))


def test_prune_removes_lowest_cosine():
    specs = [(0, 1, 0.1 + 0.1 * j) for j in range(10)]
    ei, inj, H, s = _edge_graph(specs)
    ei2, _, _ = prune(ei, inj, H, 0.3, s, minority=1)
    kept = set(map(tuple, undirected_pairs(ei2).t().tolist()))
    # three removed edges must be the three largest angles, i.e. lowest cosines
    assert kept == {(2 * j, 2 * j + 1) for j in range(7)}


def test_edge_stat_D_is_one_when_similarity_independent_of_group():
    # 10 angle classes; each class has one inter-group and one intra-group edge with
    # identical cosine. Pruning removes whole classes, so inter-group rate is preserved.
    specs = []
    for j in range(10):
        delta = 0.1 + 0.1 * j
        specs += [(0, 1, delta), (0, 0, delta)]
    ei, inj, H, s = _edge_graph(specs)
    _, _, st = prune(ei, inj, H, 0.5, s, minority=1)
    assert st["b_clean"] == pytest.approx(0.5)
    assert st["r_clean"] == pytest.approx(0.5)
    assert st["D"] == pytest.approx(1.0)


def test_edge_stat_D_above_one_when_inter_edges_have_lower_similarity():
    specs = [(0, 1, 1.0 + 0.05 * j) for j in range(10)] + [(0, 0, 0.1 + 0.04 * j) for j in range(10)]
    ei, inj, H, s = _edge_graph(specs)
    _, _, st = prune(ei, inj, H, 0.5, s, minority=1)
    assert st["b_clean"] == pytest.approx(0.5)
    assert st["r_clean"] == pytest.approx(1.0)
    assert st["D"] == pytest.approx(2.0)


def test_removal_precision_recall_with_injected_edges():
    n = 60
    ei = _random_graph(n=n, m=150, seed=7)
    ei2, inj = inject(ei, n, 0.5, np.random.default_rng(4))
    H = torch.randn(n, 8)
    s = torch.randint(0, 2, (n,))
    _, _, st = prune(ei2, inj, H, 0.3, s, minority=1)
    assert 0.0 <= st["precision"] <= 1.0 and 0.0 <= st["recall"] <= 1.0
    assert st["n_injected"] == round(0.5 * undirected_pairs(ei).shape[1])


def test_repair_score_hand_computed():
    # path 0-1-2 with scalar embeddings 0, 1, 3: sum of squared edge differences = 1 + 4 = 5,
    # tr(H^T H) = 0 + 1 + 9 = 10
    ei = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    H = torch.tensor([[0.0], [1.0], [3.0]])
    assert repair_score(H, ei) == pytest.approx(0.5)


def test_repair_client_adds_and_removes():
    specs = [(0, 1, 1.0 + 0.05 * j) for j in range(10)] + [(0, 0, 0.1 + 0.04 * j) for j in range(10)]
    ei, inj, H, s = _edge_graph(specs)
    ei2, inj2, st = repair_client(ei, inj, H, s, minority=1)
    assert st["n_removed"] == 2                 # 10th percentile of 20 edges
    assert st["n_added"] >= 1
    assert 0.0 <= st["added_inter"] <= 1.0
    assert _directed(ei2, inj2)                 # symmetric, duplicate-free


# --------------------------------------------------------------------------- aggregators
def test_median_hand_computed():
    V = torch.tensor([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [10.0, 40.0]])
    assert torch.allclose(coordinate_median(V), torch.tensor([2.5, 25.0]))
    V3 = V[:3]
    assert torch.allclose(coordinate_median(V3), torch.tensor([2.0, 20.0]))


def test_trimmed_mean_hand_computed():
    vals = torch.tensor([0.0, 1, 2, 3, 4, 5, 6, 7, 8, 100]).reshape(10, 1)
    out = trimmed_mean(vals, beta=0.1)           # trims one value from each end
    assert out.item() == pytest.approx(4.5)      # mean of 1..8


def test_multikrum_hand_computed():
    V = torch.tensor([0.0, 1, 2, 3, 100, 1000]).reshape(6, 1)
    # f=1 -> score uses K-f-2 = 3 nearest neighbours: scores 14, 6, 6, 14, 28814, large
    agg, sel = multikrum(V, f=1, m=5)
    assert sorted(sel) == [0, 1, 2, 3, 4]
    assert agg.item() == pytest.approx((0 + 1 + 2 + 3 + 100) / 5)


def test_fedavg_weights_normalised():
    V = torch.tensor([[0.0], [10.0]])
    assert fedavg(V, [1, 3]).item() == pytest.approx(7.5)


def test_repair_weights_in_range():
    g = np.random.default_rng(0)
    scores = g.normal(size=12)
    sizes = g.integers(5, 100, size=12)
    w = repair_weights(scores, sizes)
    assert np.all(w >= 0) and np.all(w <= sizes + 1e-9)
    assert w[np.argmin(scores)] == pytest.approx(sizes[np.argmin(scores)])


# --------------------------------------------------------------------------- end to end
def _tiny_dataset(n=300, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 8, generator=g)
    s = (torch.rand(n, generator=g) < 0.3).long()
    y = (torch.rand(n, generator=g) < 0.5).float()
    m = 1200
    u = torch.randint(0, n, (m,), generator=g)
    v = torch.randint(0, n, (m,), generator=g)
    keep = u != v
    pairs = torch.unique(torch.stack([torch.minimum(u, v)[keep], torch.maximum(u, v)[keep]]), dim=1)
    ei, _ = symmetrise(pairs, torch.zeros(pairs.shape[1], dtype=torch.bool))
    perm = torch.randperm(n, generator=g)
    train = torch.zeros(n, dtype=torch.bool); test = torch.zeros(n, dtype=torch.bool)
    val = torch.zeros(n, dtype=torch.bool)
    train[perm[:150]] = True; val[perm[150:225]] = True; test[perm[225:]] = True
    return Data(x=x, edge_index=ei, y=y, sensitive_attr=s,
                train_mask=train, val_mask=val, test_mask=test)


REQUIRED = {"config", "final", "curve", "edge_stats", "client_stats", "clients", "timing"}
FINAL_KEYS = {"auc", "acc", "dpd", "eo", "acc_g0", "acc_g1", "auc_g0", "auc_g1", "n_test"}


@pytest.mark.parametrize("defence,p", [("none", None), ("prune", 0.3), ("repair", None),
                                       ("median", None), ("trimmed_mean", None),
                                       ("multikrum", None)])
def test_run_writes_valid_json(tmp_path, defence, p):
    data = _tiny_dataset()
    out = run("tiny", seed=0, q=0.3, defence=defence, p=p, rounds=3,
              out_dir=str(tmp_path), data=data)
    assert out.name == result_name("tiny", defence, 0.3, 0, p)
    text = out.read_text()
    assert "NaN" not in text and "Infinity" not in text
    res = json.loads(text)
    assert REQUIRED <= set(res)
    assert FINAL_KEYS <= set(res["final"])
    assert res["config"]["rounds"] == 3 and res["config"]["defence"] == defence
    assert len(res["config"]["corrupted_clients"]) == round(0.3 * res["config"]["num_clients"])
    assert res["curve"][-1]["round"] == 3
    assert len(res["timing"]["round_s"]) == 3
    assert (res["edge_stats"] is not None) == (defence in ("prune", "repair"))
    assert (res["client_stats"] is not None) == (defence in ("repair", "median", "trimmed_mean", "multikrum"))
    assert len(res["clients"]) == res["config"]["num_clients"]


def test_run_is_deterministic(tmp_path):
    data = _tiny_dataset()
    a = json.loads(run("tiny", 1, 0.3, "repair", rounds=3, out_dir=str(tmp_path / "a"), data=data).read_text())
    b = json.loads(run("tiny", 1, 0.3, "repair", rounds=3, out_dir=str(tmp_path / "b"), data=data).read_text())
    assert a["final"]["auc"] == b["final"]["auc"]
    assert a["edge_stats"]["D"] == b["edge_stats"]["D"]


def test_run_skips_existing_output(tmp_path):
    data = _tiny_dataset()
    out = run("tiny", 0, 0.0, "none", rounds=2, out_dir=str(tmp_path), data=data)
    mtime = out.stat().st_mtime_ns
    run("tiny", 0, 0.0, "none", rounds=2, out_dir=str(tmp_path), data=data)
    assert out.stat().st_mtime_ns == mtime


# --------------------------------------------------------------------------- local training
def _one_client(n=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 8, generator=g)
    y = (torch.rand(n, generator=g) < 0.5).float()
    ei = _random_graph(n=n, m=80, seed=seed)
    train = torch.zeros(n, dtype=torch.bool)
    train[:25] = True
    return dict(x=x, y=y, train=train), ei


def _cfg(steps):
    from src.premise.run import DEFAULTS
    return {**DEFAULTS, "local_steps": steps}


def test_local_update_leaves_global_vector_unchanged():
    from torch.nn.utils import parameters_to_vector
    from src.premise.model import GCN
    from src.premise.run import local_update
    c, ei = _one_client()
    model = GCN(8)
    gvec = parameters_to_vector(model.parameters()).detach().clone()
    g0 = gvec.clone()
    v1 = local_update(model, gvec, c, ei, _cfg(5))
    assert torch.equal(gvec, g0)                  # global vector not overwritten in place
    v2 = local_update(model, gvec, c, ei, _cfg(5))
    assert not torch.equal(v1, g0)
    assert v1.shape == v2.shape == g0.shape


def test_local_update_is_independent_of_previous_client():
    # a client's update depends only on the global vector, not on earlier clients' updates
    from torch.nn.utils import parameters_to_vector
    from src.premise.model import GCN
    from src.premise.run import local_update
    c1, e1 = _one_client(seed=0)
    c2, e2 = _one_client(seed=1)
    model = GCN(8)
    gvec = parameters_to_vector(model.parameters()).detach().clone()
    model.eval()                                  # dropout off is not needed: seed the RNG instead
    torch.manual_seed(0)
    local_update(model, gvec, c1, e1, _cfg(5))
    torch.manual_seed(1)
    a = local_update(model, gvec, c2, e2, _cfg(5))
    model2 = GCN(8)
    torch.manual_seed(1)
    b = local_update(model2, gvec, c2, e2, _cfg(5))
    assert torch.equal(a, b)


def test_local_steps_count_changes_update():
    from torch.nn.utils import parameters_to_vector
    from src.premise.model import GCN
    from src.premise.run import DEFAULTS, local_update
    assert DEFAULTS["local_steps"] == 5
    c, ei = _one_client()
    model = GCN(8, dropout=0.0)
    gvec = parameters_to_vector(model.parameters()).detach().clone()
    v1 = local_update(model, gvec, c, ei, _cfg(1))
    v5 = local_update(model, gvec, c, ei, _cfg(5))
    # Adam with lr 0.01: each step moves a parameter by about lr, so 5 steps move ~5x further
    d1 = (v1 - gvec).abs().mean().item()
    d5 = (v5 - gvec).abs().mean().item()
    assert d5 > 3 * d1


def test_repair_weights_handle_nan_scores():
    w = repair_weights([0.1, float("nan"), 0.2, 0.15], [10, 10, 10, 10])
    assert np.all(np.isfinite(w)) and w.sum() > 0


# --------------------------------------------------------------------------- decision rule
def _fake_run(ds, defence, seed, dpd, q=0.3, D=None, rho_key=None, rho=None):
    sp = {rho_key: rho} if rho_key else {}
    return {"config": {"dataset": ds, "q": q, "defence": defence, "seed": seed,
                       "p": 0.3 if defence == "prune" else None},
            "final": {"dpd": dpd},
            "edge_stats": None if D is None else {"D": D},
            "client_stats": {"spearman": sp} if rho_key else None}


def _rule_runs(defence, rho_key, rho, ds_list=("a", "b")):
    runs = []
    for ds in ds_list:
        for s in range(3):
            runs.append(_fake_run(ds, "none", s, 0.10))
            runs.append(_fake_run(ds, defence, s, 0.15, rho_key=rho_key, rho=rho))
    return runs


def test_decision_rule_median_uses_positive_distance_correlation():
    from src.premise.summarize import decision_rule
    for d in ("median", "trimmed_mean"):
        _, holds = decision_rule(_rule_runs(d, "minority_vs_distance", 0.5))
        assert holds
        _, holds = decision_rule(_rule_runs(d, "minority_vs_distance", -0.5))
        assert not holds
        _, holds = decision_rule(_rule_runs(d, "minority_vs_distance", 0.1))
        assert not holds


def test_decision_rule_multikrum_and_repair_use_negative_correlation():
    from src.premise.summarize import decision_rule
    _, holds = decision_rule(_rule_runs("multikrum", "minority_vs_selection", -0.5))
    assert holds
    _, holds = decision_rule(_rule_runs("multikrum", "minority_vs_selection", 0.5))
    assert not holds
    _, holds = decision_rule(_rule_runs("repair", "minority_vs_weight", -0.4))
    assert holds


def test_decision_rule_requires_every_seed_positive_and_two_datasets():
    from src.premise.summarize import decision_rule
    runs = _rule_runs("median", "minority_vs_distance", 0.5)
    for r in runs:                       # one seed worse than none on both datasets
        if r["config"]["defence"] == "median" and r["config"]["seed"] == 0:
            r["final"]["dpd"] = 0.05
    assert not decision_rule(runs)[1]
    assert not decision_rule(_rule_runs("median", "minority_vs_distance", 0.5, ds_list=("a",)))[1]


def test_decision_rule_prune_needs_D():
    from src.premise.summarize import decision_rule
    runs = []
    for ds in ("a", "b"):
        for s in range(3):
            runs.append(_fake_run(ds, "none", s, 0.10))
            runs.append(_fake_run(ds, "prune", s, 0.15, D=1.5))
    assert decision_rule(runs)[1]
    for r in runs:
        if r["config"]["defence"] == "prune":
            r["edge_stats"]["D"] = 1.0
    assert not decision_rule(runs)[1]
