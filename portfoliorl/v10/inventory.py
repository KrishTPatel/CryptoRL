"""Verify source policy artifacts and the registered chronology."""
from dataclasses import dataclass
from functools import lru_cache
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from cryptorl.etf.data import DEFAULT,digest,write
from portfoliorl.v2.protocol import SEEDS
from portfoliorl.v2.run import OUTPUT as V2,build,make_env
from portfoliorl.v4.search import EXTRA_SEEDS
from portfoliorl.v4.stage_a import OUTPUT as V4
from portfoliorl.v4.training import MeasuredPPO
from portfoliorl.v8.study import OUTPUT as V8
from portfoliorl.v8.training import ALGORITHMS,fold_map
from portfoliorl.v9.study import OUTPUT as V9,protect as prior


@dataclass(frozen=True)
class Family:
    algorithm: str
    budget: int
    source: Path
    label: str


FAMILIES = {"PPO250":Family("PPO",250880,V4,"Control"),"PPO100":Family("PPO",100352,V4,"Control"),
            "TQC100":Family("TQC",100352,V8,"TQC-base-buffer100k"),"SAC100":Family("SAC",100352,V8,"SAC-discount")}


def read(path):
    return json.loads(path.read_text())


def protect():
    record = prior()
    record["v9"] = {str(p.relative_to(V9)):digest(p) for p in sorted(V9.rglob("*"))
                    if p.is_file() and not p.name.startswith(".")}
    # The existing protection chain hashes the development research and sealed payloads.
    record["frozen_etf"] = {str(p.relative_to(DEFAULT)):digest(p) for directory in ("frozen","final")
                            for p in sorted((DEFAULT/directory).rglob("*")) if p.is_file()}
    return record


def folder(family,seed,fold):
    spec = FAMILIES[family]
    return spec.source/"runs"/spec.label/f"seed{seed}-{fold}"


def archived(family,seed,fold,cost):
    spec = FAMILIES[family]
    file = folder(family,seed,fold)/f"{spec.budget}-cost{cost}.json.gz"
    with gzip.open(file,"rt") as stream:
        return json.load(stream)


@lru_cache(maxsize=3)
def context(fold):
    split = fold_map()[fold]
    prepared = build(split,"Control")
    official = read(V2/f"{fold}-Control-normalizer.json")["market"]
    if prepared[1]!=official:
        raise ValueError("Reconstructed normalizer differs from V2 Control")
    return split,prepared


def policy(family,seed,fold):
    spec = FAMILIES[family]
    kind = MeasuredPPO if spec.algorithm=="PPO" else ALGORITHMS[spec.algorithm]
    model = kind.load(folder(family,seed,fold)/f"{spec.budget}.zip",device="cpu")
    if model.observation_space.shape!=(50,) or model.action_space.shape!=(6,) or not (
        np.all(model.action_space.low==-1) and np.all(model.action_space.high==1)
    ):
        raise ValueError("Incompatible policy observation or action specification")
    @torch.no_grad()
    def actor(obs):
        x = torch.as_tensor(obs,dtype=torch.float32).reshape(1,50)
        # Verified against the public predict API in policy inventory.
        action = model.policy._predict(x,deterministic=True).numpy()[0]
        if model.policy.squash_output:
            return model.policy.unscale_action(action)
        return action.clip(-1,1)
    return model,actor


def build_inventory(output):
    result = {}
    root = output/"normalizers"
    root.mkdir(exist_ok=True)
    for fold in fold_map():
        split,prepared = context(fold)
        path = root/f"{fold}.json"
        write(path,prepared[1])
        date_strings = split.evaluation.strftime("%Y-%m-%d").tolist()
        env = make_env(split,"Control",prepared)
        obs,_ = env.reset()
        result[fold] = {"training":split.spec(),"normalizer":str(path.relative_to(output)),
                        "normalizer_sha256":digest(path),"eligible_dates":date_strings,"families":{}}
        for family,spec in FAMILIES.items():
            available = {}
            for seed in (*SEEDS,*EXTRA_SEEDS):
                checkpoint = folder(family,seed,fold)/f"{spec.budget}.zip"
                if not checkpoint.exists():
                    if seed in SEEDS:
                        raise FileNotFoundError(checkpoint)
                    continue
                model,actor = policy(family,seed,fold)
                np.testing.assert_array_equal(actor(obs),model.predict(obs,deterministic=True)[0])
                archive = archived(family,seed,fold,1)
                if [r["date"] for r in archive["replay"]]!=date_strings:
                    raise ValueError("Checkpoint calendar differs")
                first = archive["replay"][0]
                np.testing.assert_allclose(actor(obs),first["action"],atol=2e-6,rtol=0)
                available[str(seed)] = {"checkpoint":str(checkpoint),"sha256":digest(checkpoint),
                    "algorithm":spec.algorithm,"budget":spec.budget,"seed":seed,"fold":fold,
                    "normalizer_sha256":digest(path),"inputs":50,"actions":6,
                    "transform":"clipped Gaussian mean" if spec.algorithm=="PPO" else "deterministic tanh Gaussian mean via SB3 unscale",
                    "parameters":sum(p.numel() for p in model.policy.parameters())}
            result[fold]["families"][family] = available
    write(output/"inventory.json",result)
    return result
