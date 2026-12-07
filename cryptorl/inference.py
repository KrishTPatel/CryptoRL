"""Frozen Phase 11 inference and training-equivalent observation construction."""

import numpy as np
import pandas as pd
import torch

from cryptorl.paths import FROZEN
from old_versions.bitcoin.phase11.implementation.final_evaluation import check_model
from old_versions.bitcoin.phase11.implementation.protocol import SEAL, digest, read, validate


def frozen_models(root=FROZEN):
    torch.set_num_threads(1)
    protocol = read(root / SEAL)
    validate(protocol)
    if digest(root / SEAL) != (root / "protocol.sha256").read_text().strip():
        raise ValueError("Frozen protocol digest mismatch")
    models = {}
    for entry in protocol["models"]:
        model, processor = check_model(root, entry, protocol)
        models[f"{entry['role']}-{entry['seed']}"] = (entry, model, processor)
    return protocol, models


def observation(processor, bars, slot, state):
    frame = pd.DataFrame(bars, columns=["timestamp", "open", "high", "low", "close", "volume"])
    cutoff = pd.Timestamp(slot, unit="s", tz="UTC")
    stamp, window = processor.latest(frame, as_of=cutoff)
    close = frame.loc[frame.timestamp.eq(slot - 3600), "close"].iloc[0]
    value = state["cash"] + state["btc"] * close
    peak = max(value, state["hourly_peak"])
    portfolio = [state["cash"] / value, state["btc"] * close / value, value / state["initial"] - 1,
                 1 - value / peak, state["last_action"]]
    vector = np.concatenate((window.ravel(), np.array(portfolio, dtype=np.float32)))
    if vector.shape != (269,) or not np.isfinite(vector).all():
        raise ValueError("Invalid 269-element model observation")
    raw = processor.indicators(frame, as_of=cutoff).tail(processor.lookback)
    return stamp.isoformat(), vector, [*raw.to_numpy().ravel().tolist(), *portfolio], float(close), float(value)


def distribution(model, vector, persisted=None):
    """Read the categorical distribution once and advance recurrent state once."""
    policy = model.policy
    with torch.no_grad():
        obs, _ = policy.obs_to_tensor(vector)
        state = None
        if hasattr(policy, "lstm_actor"):
            shape = policy.lstm_hidden_state_shape
            recurrent = tuple(torch.zeros(shape, device=policy.device) for _ in range(2)) if persisted is None else tuple(
                torch.as_tensor(array, device=policy.device, dtype=torch.float32) for array in persisted
            )
            if len(recurrent) != 2 or any(tuple(s.shape) != shape or not torch.isfinite(s).all() for s in recurrent):
                raise ValueError("Invalid saved recurrent state")
            mask = torch.tensor([float(persisted is None)], device=policy.device)
            distribution, result = policy.get_distribution(obs, recurrent, mask)
            if not all(torch.isfinite(part).all() for part in result):
                raise ValueError("Non-finite recurrent prediction")
            state = [part.cpu().tolist() for part in result]
        else:
            distribution = policy.get_distribution(obs)
        probs = distribution.distribution.probs[0].cpu().numpy()
        if not np.isfinite(probs).all() or not np.isclose(probs.sum(), 1.):
            raise ValueError("Invalid action probabilities")
        return int(probs.argmax()), probs.tolist(), state
