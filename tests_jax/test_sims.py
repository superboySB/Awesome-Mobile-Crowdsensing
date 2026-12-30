"""Leakage barriers, DNC behavior and ranking checks with synthetic events."""

from xml.etree import ElementTree as ET

import jax
import jax.numpy as j
import numpy as np
import pytest

from sims import data, model, report, train


def prefix():
    events = np.array(
        [
            [1, 4, 2, 10],
            [2, 4, 7, 10],
            [1, 5, 3, 11],
            [2, 6, 5, 11],
            [1, 6, 2, 11],
            [1, 7, 8, 12],
            [3, 11, 17, 13],
        ],
        np.int32,
    )
    trust = np.array([[1, 2], [1, 3]], np.int32)
    return events, trust


def test_timestamp_ties_and_social_prefixes():
    events, trust = prefix()
    ds = data.build(events[::-1], trust)
    np.testing.assert_array_equal(ds["time"], [11, 11, 11, 12])
    np.testing.assert_array_equal(ds["sequence"][:2, 0, -1], [2, 2])
    np.testing.assert_array_equal(ds["sequence"][:2, 1, -1], [7, 7])
    assert (ds["sequence"][:2, 1:6].sum((1, 2)) == 7).all()
    np.testing.assert_array_equal(ds["sequence"][:2, 6, -1], [7, 7])
    np.testing.assert_array_equal(ds["sequence"][-1, 0, -3:], [2, 3, 2])
    np.testing.assert_array_equal(ds["sequence"][-1, 1, -2:], [7, 5])
    assert ds["profile"][-1].sum() == 3
    modified = events.copy()
    modified[modified[:, 3] >= 11, 2] = 14
    other = data.build(modified, trust)
    for k in ("sequence", "profile"):
        np.testing.assert_array_equal(ds[k][:3], other[k][:3])


def test_dynamic_peer_ignores_undated_edges():
    events, trust = prefix()
    d1 = data.build(events, trust)
    d2 = data.build(events, np.empty((0, 2), np.int32))
    for a, b in zip(train.split(d1, "peer", "train"), train.split(d2, "peer", "train")):
        np.testing.assert_array_equal(a, b)
    assert d2["sequence"][:, 1:6].sum() == 0
    assert d1["sequence"][:, 1:6].sum() > 0


def test_timestamp_split():
    a, b = data.CUTOFF
    t = np.array([a - 1, a, a + 1, b, b + 1])
    parts = data.bounds(t)
    np.testing.assert_array_equal(t[parts["train"]], [a - 1, a])
    np.testing.assert_array_equal(t[parts["validation"]], [a + 1, b])
    np.testing.assert_array_equal(t[parts["test"]], [b + 1])


def test_usage_sorted_exclusive_allocation_and_keys():
    usage = j.array([0.9, 0.1, 0.5, 0.4, 0.99, 0.8, 0.7, 0.6])
    weights = model.allocate(usage)
    assert np.isclose(weights[1], 0.9)
    assert np.isclose(weights[3], 0.1 * 0.6)
    assert np.isclose(weights.sum(), 1.0 - usage.prod())
    similarities = model.content(j.eye(8), j.eye(8)[2], 2.0)
    assert int(similarities.argmax()) == 2
    assert float(similarities.sum()) == pytest.approx(1.0)


def test_padding_is_no_op_and_recurrent_links():
    p = model.init(1)
    seq = j.array([2, 3, 4])
    encoded = model.encode(p, seq)
    np.testing.assert_allclose(encoded, model.encode(p, j.array([0, 2, 0, 3, 4, 0])), atol=1e-6)
    np.testing.assert_array_equal(model.encode(p, j.zeros(8, j.int32)), np.zeros(model.HIDDEN))
    first, _ = model.step(p, model.blank(), j.array(1), True)
    second, _ = model.step(p, first, j.array(2), True)
    np.testing.assert_array_equal(j.diag(second.links), j.zeros(model.SLOTS))
    assert float(second.links.sum()) > 0
    assert np.all(second.usage >= 0) and np.all(second.usage <= 1)
    np.testing.assert_allclose(first.precedence, first.write_weight)


def test_training_gradients_and_reconstruction():
    events, trust = prefix()
    ds = data.build(events, trust)
    cfg = train.Config(batch=4, updates=2)
    batch = train.split(ds, "peer", "train")
    p = model.init(1)
    (_, metrics), g = jax.value_and_grad(lambda x: model.objective(x, batch, cfg), has_aux=True)(p)
    assert metrics["ce"] > 0 and metrics["ae"] > 0
    for k in ("interface", "controller", "social", "decode", "head"):
        assert np.isfinite(g[k][0]).all() and np.linalg.norm(g[k][0]) > 0
    cfg = train.Config(graph="none")
    _, metrics = model.objective(p, train.split(ds, cfg.graph, "train"), cfg)
    assert metrics["ae"] == 0


def test_stable_ranking_and_aggregate_privacy(tmp_path):
    logits = j.array([[0.0, 0.0, 0.0], [4.0, 1.0, 2.0], [0.0, 1.0, 2.0]])
    labels = j.array([1, 0, 0])
    scores = train.ranking(logits, labels)
    np.testing.assert_allclose(scores["mrr"], [0.5, 1.0, 1 / 3])
    np.testing.assert_array_equal(scores["top1"], [0.0, 1.0, 0.0])
    table, periods, classes = report.summarize(
        {"frequency": jax.device_get(scores)}, np.asarray(labels), np.array(["Jan", "Feb", "Jan"])
    )
    assert len(periods) == 2 and not classes
    assert table["frequency"]["f1_5"] == pytest.approx(1 / 3)
    assert set(periods[0]) == {"policy", "events", "month", "mrr", "top1"}
    svg = report.chart(table, [{"mrr": 0.3, "step": 0}, {"mrr": 0.6, "step": 1}])
    ET.fromstring(svg)


def test_split_run_and_checkpoint_verification(tmp_path, monkeypatch):
    ds = data.build(*prefix())
    ds["time"][-1] = data.CUTOFF[0] + 1
    monkeypatch.setattr(data, "arrays", lambda: ds)
    cfg = train.Config(updates=2, every=2, batch=2, graph="none", dnc=0)
    train.run(cfg, tmp_path / "direct")
    train.run(cfg, tmp_path / "resumed", until=1)
    train.run(cfg, tmp_path / "resumed", resume=True)
    for name in ["best.npz", "last.npz"]:
        with np.load(tmp_path / "direct" / name) as a, np.load(tmp_path / "resumed" / name) as b:
            for k in a.files:
                if k != "train_s":
                    np.testing.assert_array_equal(a[k], b[k])
    report.restore(tmp_path / "resumed", data.digest(ds))
    with pytest.raises(ValueError):
        report.restore(tmp_path / "resumed", "wrong checksum")


def test_daily_prior_excludes_same_timestamp_and_later_labels():
    ds = data.build(*prefix())
    scores = train.trends(ds)
    np.testing.assert_allclose(scores[:3], -np.log(data.CLASSES))
    changed = {**ds, "label": np.zeros_like(ds["label"])}
    mutated = train.trends(changed)
    np.testing.assert_array_equal(scores[:3], mutated[:3])
    assert not np.array_equal(scores[-1], mutated[-1])


def test_published_weekly_rank_totals():
    from pathlib import Path

    from mcs.verify import verify

    verify(Path("showcase"))
