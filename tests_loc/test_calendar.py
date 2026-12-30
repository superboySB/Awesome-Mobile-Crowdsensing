import jax.numpy as j
import numpy as np

from loc.data import prepare
from loc.model import calendar_features


def test_calendar_prefix_stops_before_target():
    stream = [(f"2010-10-{day:02d}", 8, 1, 101 + day, 3) for day in range(1, 10)]
    before = prepare({"a": stream})
    after = prepare({"a": stream[:-1] + [("2010-10-09", 8, 1, 501, 7)]})
    np.testing.assert_array_equal(before["firsts"], after["firsts"])
    assert np.all(before["firsts"][:, :, 3] < before["ordinal"][:, None])
    context = calendar_features(
        j.array(before["firsts"]), j.array(before["ordinal"]), j.array(before["hour"])
    )
    np.testing.assert_array_equal(context[:, :, 2], [[1, 0, 0, 0, 0, 0, 0]] * 2)
    np.testing.assert_array_equal(context[:, :, 3], 1.0)


def test_no_identity_in_calendar_recording():
    import json
    from pathlib import Path

    from mcs.verify import verify

    path = Path("showcase")
    verify(path)
    trace = json.loads((path / "trace.json").read_text())
    for frame in trace["frames"]:
        assert not set(frame) & {"users", "uid", "history", "pid", "firsts", "cell", "place"}
