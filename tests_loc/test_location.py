import jax
import jax.numpy as j
import numpy as np

from loc.__main__ import loss, scores
from loc.data import N, prepare
from loc.model import init, rank


def synthetic(last=700):
    events = [(f"2010-08-{i:02d}", 8, 30, i % 2, 5) for i in range(1, 10)]
    events += [
        ("2010-09-03", 9, 10, 700, 8),
        ("2010-09-04", 19, 25, 700, 8),
        ("2010-10-10", 8, 30, last, 9),
    ]
    return prepare({"local": events})


def samples(db):
    return tuple(j.array(db[k], j.int32) for k in ("hist", "size", "days", "hour", "place", "cell"))


def test_temporal_prefix_vocab_and_cold_start():
    base = synthetic()
    other = synthetic(last=890)
    np.testing.assert_array_equal(base["part"], [0, 0, 1, 1, 2])
    assert base["freq"].sum() == 9 and base["place"][-1] > N
    for name in ["hist", "days", "size", "hour", "centers", "freq"]:
        np.testing.assert_array_equal(base[name], other[name])
    assert base["place"][-1] != other["place"][-1]


def test_dynamic_candidates_and_oov_misses():
    db = synthetic()
    batch = samples(db)
    centers, freq = j.array(db["centers"]), j.array(db["freq"])
    score = jax.jit(lambda x: scores(init(0), x, centers, freq, "full"))
    rows = score(batch)
    assert np.all(np.asarray(rows[2, :5]) == 0.0)
    assert rows[-1, 4] == 1
    closed = jax.jit(lambda x: scores(init(0), x, centers, freq, "closed"))(batch)
    assert closed[-1, 4] == 0
    raw, ids, _ = jax.jit(lambda x: rank(init(0), x, centers, freq))(batch[:4])
    assert ((ids[-1] == batch[-2][-1]) & (raw[-1] > -1e5)).sum() == 1


def test_gradients_cross_both_location_models():
    db = synthetic()
    p = init(31)
    result, g = jax.jit(jax.value_and_grad(loss))(
        p, samples(db), j.array(db["centers"]), j.array(db["freq"])
    )
    assert np.isfinite(result)
    for key in ("conv", "encode", "global_head", "lstm", "write", "time_att"):
        assert np.max(np.abs(g[key])) > 0
