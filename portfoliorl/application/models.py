"""Resolve the final research cohort from the locked evaluation inventory."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import TQC

from cryptorl.etf.data import DEFAULT, digest
from portfoliorl.v11.protocol import OUTPUT as EVALUATION, locked

RUNTIME = DEFAULT.parent/"etf_final"
V11_SEAL = "e103fe97ce90be412e2ed82b35e94f463a898b868e4d95b85cc74b230e60e052"


def read(path, default=None):
    if not path.is_file():
        return default
    return json.loads(path.read_text())


def inventory(evaluation=EVALUATION):
    protocol, sha = locked(evaluation)
    if sha != V11_SEAL:
        raise ValueError("V11 protocol differs from the published digest")
    panel = [item for item in protocol["panel"] if item["cohort"] == "TQC100"]
    if [item["seed"] for item in panel] != protocol["seeds"] or len(panel) != 3:
        raise ValueError("The three locked TQC seeds are required")
    for item in panel:
        normalizer = item["normalizer"]
        payload = json.dumps(normalizer,sort_keys=True,separators=(",",":")).encode()
        if (item["algorithm"],item["budget"],item["replay_capacity"]) != ("TQC",100352,100000):
            raise ValueError("Unexpected TQC configuration")
        if digest(Path(item["path"]))!=item["sha256"] or digest(Path(item["normalizer_path"]))!=item["normalizer_container_sha256"]:
            raise ValueError(f"Checkpoint or normalizer digest differs for TQC seed {item['seed']}")
        if hashlib.sha256(payload).hexdigest()!=item["normalizer_sha256"] or read(Path(item["normalizer_path"]))!=normalizer:
            raise ValueError("TQC normalizer content differs")
    return {f"TQC-{item['seed']}":item for item in panel}


@lru_cache(maxsize=3)
def load_policy(path, checksum):
    if digest(Path(path))!=checksum:
        raise ValueError("TQC checkpoint digest changed")
    torch.set_num_threads(1)
    model = TQC.load(path,device="cpu")
    if model.observation_space.shape!=(50,) or model.action_space.shape!=(6,) or not model.policy.squash_output:
        raise ValueError("Incompatible TQC policy spaces")
    if not (np.all(model.action_space.low==-1) and np.all(model.action_space.high==1)):
        raise ValueError("TQC action bounds changed")
    return model
