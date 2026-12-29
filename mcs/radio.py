"""Optional 28 GHz uplink with full-slot co-channel interference.

See docs/legacy.md for propagation assumptions and the UavNetSim reference.
"""

import jax.numpy as j

CHANNELS = 8
BAND_MHZ = 20.0 / CHANNELS
TX_DBM = 20.0
NOISE_MW = 10 ** ((-174.0 + 7.0) / 10) * (BAND_MHZ * 1e6)


def _received_mw(distance, drones, city):
    # Each city's 28 GHz LOS / NLOS (alpha, beta, zeta), blockage density
    # and combined antenna gains come from datasets/*/env_config.py.
    if city == "kaist":
        los, nlos = (84.64, 1.55, 0.12), (113.63, 1.16, 2.58)
        density, gain = 30000 / (2100.207579 * 2174.930951), 5.0
    elif city in ("sf", "sanfrancisco"):
        los, nlos = (88.76, 1.68, 2.47), (66.25, 3.3, 4.48)
        density, gain = 1057 / (6951 * 7734), 15.0
    else:
        raise ValueError(f"Unknown radio profile: {city}")

    height = j.where(j.arange(distance.shape[0])[:, None] < drones, 120.0, 1.7)
    vertical = height - 1.3
    # The loss model has a 1 m reference distance, including at a stopped car.
    log_range = 5 * j.log10(j.maximum(distance**2 + vertical**2, 1.0))
    p_los = j.exp(-density * 0.5 * distance * (1.7 - 1.3) / vertical)

    def path_loss(profile):
        alpha, beta, zeta = profile
        return alpha + beta * log_range + zeta

    loss_db = p_los * path_loss(los) + (1 - p_los) * path_loss(nlos)
    return 10.0 ** ((TX_DBM + gain - loss_db) * 0.1)


def uplink(distance, possible, n_drones, city, *, min_mbps=3.0):
    """Return (decodable, candidate Mbps) shaped [receivers, targets].

    Rows start with UAVs. Distance is horizontal in metres. A target with
    no eligible receiver stays silent. Mask pending requests before calling.
    The city name is a static argument for JIT.
    """
    power = _received_mw(distance, n_drones, city.lower())
    # Each active target broadcasts once. Its signal interferes at every
    # receiver, even if that receiver cannot serve this particular target.
    power = j.where(possible.any(axis=0), power, 0.0)
    a, n = power.shape
    padded = j.pad(power, ((0, 0), (0, -n % CHANNELS)))
    total = padded.reshape(a, -1, CHANNELS).sum(axis=1)
    interference = j.maximum(0.0, total[:, j.arange(n) % CHANNELS] - power)
    sinr = power / (NOISE_MW + interference)
    mbps = j.where(possible, BAND_MHZ * j.log2(1.0 + sinr), 0.0)
    return possible & (mbps >= min_mbps), mbps


def schedule(possible, priority):
    """One transmitter per subchannel across the team. Break ties by source id."""
    n = priority.size
    scores = j.where(possible.any(0), priority, -j.inf)
    grouped = j.pad(scores, (0, -n % CHANNELS), constant_values=-j.inf).reshape(-1, CHANNELS)
    winners = grouped.argmax(0)
    indices = j.arange(n)
    return possible & (indices // CHANNELS == winners[indices % CHANNELS])[None]
