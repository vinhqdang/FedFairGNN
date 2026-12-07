import numpy as np
import pandas as pd
import pytest
import torch

from src.data import FEATURES, TRAIN_YEAR, build_dataset, knn_graph, split_masks
from src.run import GCN, MLP, accuracy, auc, demographic_parity_difference, equalized_odds
from src.run import get_vector, local_update, set_vector
from src.summarize import cond1, cond2a, cond2b


def test_dpd_and_eo_hand_made():
    p = np.array([0.9, 0.1, 0.2, 0.8])
    s = np.array([1, 1, 0, 0])
    y = np.array([1, 0, 1, 0])
    # yhat = [1, 0, 0, 1]: positive rate 0.5 in both groups, so DPD = 0
    assert demographic_parity_difference(p, s) == pytest.approx(0.0)
    # TPR: group1 = 1.0, group0 = 0.0 (gap 1). FPR: group1 = 0.0, group0 = 1.0 (gap 1). EO = 1
    assert equalized_odds(y, p, s) == pytest.approx(1.0)


def test_dpd_and_eo_on_full_disparity():
    p = np.array([0.9, 0.8, 0.2, 0.1])
    s = np.array([1, 1, 0, 0])
    y = np.array([1, 0, 1, 0])
    assert demographic_parity_difference(p, s) == pytest.approx(1.0)
    assert equalized_odds(y, p, s) == pytest.approx(1.0)


def test_dpd_nan_when_group_empty():
    assert np.isnan(demographic_parity_difference(np.array([0.9, 0.1]), np.array([1, 1])))


def test_accuracy_and_auc_hand_made():
    p = np.array([0.1, 0.4, 0.35, 0.8])
    y = np.array([0, 0, 1, 1])
    assert auc(y, p) == pytest.approx(0.75)
    assert accuracy(y, p) == pytest.approx(0.75)
    assert np.isnan(auc(np.array([1, 1]), np.array([0.2, 0.9])))


@pytest.mark.parametrize("name", ["mlp", "gcn"])
def test_local_update_does_not_change_global_vector(name):
    torch.manual_seed(0)
    n = 30
    x = torch.randn(n, 6)
    edge_index = knn_graph(x.numpy(), k=5)
    train = torch.zeros(n, dtype=torch.bool)
    train[:20] = True
    client = {"x": x, "edge_index": edge_index, "y": (torch.rand(n) > 0.5).float(), "train": train}
    model = MLP(6) if name == "mlp" else GCN(6)
    global_vec = get_vector(model)
    saved = global_vec.clone()

    new_vec = local_update(model, global_vec, client)

    assert torch.equal(global_vec, saved)
    assert not torch.equal(new_vec, saved)


def test_set_vector_copies_so_parameters_do_not_alias_global():
    model = MLP(6)
    global_vec = get_vector(model)
    set_vector(model, global_vec)
    before = get_vector(model)
    global_vec.add_(100.0)
    assert torch.equal(get_vector(model), before)


def test_cond1_pass_and_fail():
    years = (2015, 2016)
    ok = np.array([[0.03, 0.01], [0.03, -0.01], [0.04, 0.0]])
    assert cond1(ok, years)["ok"] is True
    # mean is 0.033 but the sign flips across seeds, so no year qualifies
    mixed = np.array([[0.10, 0.0], [-0.05, 0.0], [0.05, 0.0]])
    assert cond1(mixed, years)["ok"] is False
    small = np.array([[0.01, 0.0], [0.01, 0.0], [0.015, 0.0]])
    assert cond1(small, years)["ok"] is False


def test_cond2a_pass_and_fail():
    d_cen = np.full((3, 4), 0.02)
    d_fed_pass = np.full((3, 4), 0.10)
    assert cond2a(d_fed_pass, d_cen)["ok"] is True
    assert cond2a(d_cen, d_cen)["ok"] is False
    # fed beats central on average, but in one seed the gap is negative
    d_fed_seed = np.array([[0.10] * 4, [0.10] * 4, [0.00] * 4])
    d_cen_seed = np.full((3, 4), 0.02)
    assert cond2a(d_fed_seed, d_cen_seed)["ok"] is False


def test_cond2b_pass_and_fail():
    central = np.tile(np.linspace(-0.01, 0.01, 10), (3, 1))
    fed = np.tile(np.array([-0.10] * 4 + [0.0] * 6), (3, 1))
    assert cond2b(fed, central)["ok"] is True
    # only two states move by at least 0.05
    fed_few = np.tile(np.array([-0.10] * 2 + [0.0] * 8), (3, 1))
    assert cond2b(fed_few, central)["ok"] is False
    # four states move, but federated spread is no larger than central spread
    assert cond2b(central, central)["ok"] is False


def _synthetic_frame(rng, n, shift):
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURES))) * 2.0 + shift, columns=list(FEATURES))
    df["PINCP"] = rng.uniform(0, 100000, size=n)
    df["RAC1P"] = rng.integers(1, 3, size=n)
    df["SEX"] = rng.integers(1, 3, size=n)
    return df


def test_standardisation_uses_2014_train_only():
    rng = np.random.default_rng(0)
    frames = {
        (TRAIN_YEAR, "CA"): _synthetic_frame(rng, 60, 0.0),
        (TRAIN_YEAR, "TX"): _synthetic_frame(rng, 60, 0.0),
        (2015, "CA"): _synthetic_frame(rng, 60, 10.0),
        (2015, "TX"): _synthetic_frame(rng, 60, 10.0),
    }
    seed = 3
    pairs, stats = build_dataset(frames, seed)

    train_rows = np.concatenate([
        frames[key][list(FEATURES)].values[split_masks(len(frames[key]), seed)[0]]
        for key in frames if key[0] == TRAIN_YEAR
    ])
    assert np.allclose(stats["mean"], train_rows.mean(axis=0))
    assert np.allclose(stats["std"], train_rows.std(axis=0))

    all_rows = np.concatenate([df[list(FEATURES)].values for df in frames.values()])
    assert not np.allclose(stats["mean"], all_rows.mean(axis=0))

    train_2014 = torch.cat([
        pairs[key]["x"][pairs[key]["train"]] for key in frames if key[0] == TRAIN_YEAR
    ])
    assert torch.allclose(train_2014.mean(dim=0), torch.zeros(len(FEATURES)), atol=1e-4)
    shifted = pairs[(2015, "CA")]["x"].mean(dim=0)
    assert torch.all(shifted > 3.0)


def test_split_is_60_20_20_and_reproducible():
    tr, va, te = split_masks(100, seed=1)
    assert (tr.sum(), va.sum(), te.sum()) == (60, 20, 20)
    assert not np.any(tr & va) and not np.any(tr & te) and not np.any(va & te)
    tr2, _, _ = split_masks(100, seed=1)
    assert np.array_equal(tr, tr2)


def test_knn_graph_is_symmetric_without_self_loops():
    x = np.random.default_rng(0).normal(size=(40, 6))
    ei = knn_graph(x, k=5).numpy()
    edges = set(map(tuple, ei.T))
    assert all(a != b for a, b in edges)
    assert all((b, a) in edges for a, b in edges)


def _client(seed, n, n_train):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 6, generator=g)
    train = torch.zeros(n, dtype=torch.bool)
    train[:n_train] = True
    return {"x": x, "edge_index": knn_graph(x.numpy(), k=3), "y": (torch.rand(n, generator=g) > 0.5).float(),
            "train": train}


def test_train_fed_is_train_count_weighted_average_of_local_updates():
    from src.run import train_fed
    torch.manual_seed(0)
    clients = [_client(1, 30, 10), _client(2, 30, 20)]
    model = MLP(6)
    start = get_vector(model)
    torch.manual_seed(5)
    locals_ = [local_update(model, start, c) for c in clients]
    expected = (1 / 3) * locals_[0] + (2 / 3) * locals_[1]
    set_vector(model, start)
    torch.manual_seed(5)
    train_fed(model, clients, rounds=1)
    assert torch.allclose(get_vector(model), expected, atol=1e-6)


def test_stale_or_partial_result_is_not_current(tmp_path):
    import json
    from src.run import result_is_current, result_name
    path = tmp_path / result_name("gcn", "fed", 0)
    assert not result_is_current(path, "gcn", "fed", 0)
    path.write_text('{"config": ')
    assert not result_is_current(path, "gcn", "fed", 0)
    from src.run import CENTRAL_STEPS, LOCAL_STEPS, LR, WEIGHT_DECAY
    cfg = {"model": "gcn", "mode": "fed", "seed": 0, "rounds": 2, "local_steps": LOCAL_STEPS,
           "central_steps": CENTRAL_STEPS, "lr": LR, "weight_decay": WEIGHT_DECAY}
    path.write_text(json.dumps({"config": cfg}))
    assert not result_is_current(path, "gcn", "fed", 0)
    assert result_is_current(path, "gcn", "fed", 0, rounds=2)


def test_race_safeguard():
    from src.summarize import race_safeguard
    assert race_safeguard({"ok": True, "years": [2017]}, {"ok": False, "years": []})
    assert not race_safeguard({"ok": True, "years": [2021, 2023]}, {"ok": False, "years": []})
    assert race_safeguard({"ok": True, "years": [2022]}, {"ok": True, "years": [2016]})
    assert not race_safeguard({"ok": False, "years": []}, {"ok": True, "years": [2016]})
