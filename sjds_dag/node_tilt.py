"""Conditional odds updates for one node, without resampling its ancestors."""
import numpy as np


def tilt_node(draw, parent_event, child_event, center, shift, rng):
    """Exact accept/reject sampler on the original node support.

    draw(indices) samples the baseline child at the already drawn parent rows.
    For a fixed input row the acceptance ratio for event vs complement is
    exp(shift * (parent_event - center)). Every output stays on the original
    conditional support, including constant nodes. A failed draw aborts.
    """
    x = np.asarray(parent_event, dtype=bool)
    if x.ndim != 1 or not 0 <= center <= 1 or not abs(shift) <= np.log(3):
        raise ValueError("Invalid event shape, reference mean or log-odds shift")
    delta = shift * (x.astype(float) - center)
    ix = np.arange(len(x))
    result = np.asarray(draw(ix)).copy()
    if result.shape != x.shape:
        raise ValueError("Inconsistent number of node values")
    if not shift:
        return result
    for attempt in range(128):
        if attempt:
            result[ix] = draw(ix)
        high = np.asarray(child_event(result[ix]), dtype=bool)
        if high.shape != ix.shape:
            raise ValueError("Expected one event flag per row")
        accept = np.exp(delta[ix] * high - np.maximum(delta[ix], 0.))
        ix = ix[rng.random(len(ix)) >= accept]
        if not len(ix):
            return result
    raise RuntimeError("Node rejection budget exceeded")
