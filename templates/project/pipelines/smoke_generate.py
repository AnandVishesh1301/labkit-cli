"""Smoke pipeline: sample from a pinned small model; outputs + manifest."""

from __future__ import annotations

import json

import torch
from loguru import logger

from {{package}}.config import CellConfig
from {{package}}.generation_io import load_model, sample
from {{package}}.textstats import distinct_n, mean
from {{package}}.utils.run_io import check_identity, write_manifest
from {{package}}.utils.seeding import seed_everything


def run_identity(cfg: CellConfig) -> dict:
    """Everything that changes this cell's outputs."""
    p = cfg.params
    return {
        "model": p["model"],
        "revision": p["revision"],
        "seed": p["seed"],
        "max_new_tokens": p["max_new_tokens"],
        "prompts": p["prompts"],
    }


def run(cfg: CellConfig) -> None:
    """Generate, then write generations (light), token ids (heavy), metrics."""
    assert cfg.paths is not None
    ident = run_identity(cfg)
    if check_identity(cfg.paths.cell_nfs, ident):
        logger.info(
            "cell {} already done with identical identity; skip", cfg.cell_id
        )
        return
    seed_everything(cfg.params["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok, model = load_model(cfg.params["model"], cfg.params["revision"], device)
    gens = sample(
        tok,
        model,
        cfg.params["prompts"],
        cfg.params["max_new_tokens"],
        cfg.params["seed"],
    )
    nfs = cfg.paths.cell_nfs
    gen_path = nfs / "generations.jsonl"
    gen_path.write_text(
        "".join(
            json.dumps({"prompt": g.prompt, "text": g.text}) + "\n"
            for g in gens
        )
    )
    outputs = [gen_path]
    if cfg.paths.cell_local is not None:
        ids_path = cfg.paths.cell_local / "token_ids.json"
        ids_path.write_text(json.dumps([g.token_ids for g in gens]))
        outputs.append(ids_path)
    metrics = {
        "n": len(gens),
        "distinct_1": mean([distinct_n(g.token_ids, 1) for g in gens]),
        "mean_tokens": mean([float(len(g.token_ids)) for g in gens]),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
    }
    metrics_path = nfs / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    outputs.append(metrics_path)
    write_manifest(
        nfs,
        cfg,
        ident,
        outputs,
        inputs={
            "model": cfg.params["model"],
            "revision": cfg.params["revision"],
        },
    )
    logger.info("cell {} done: {}", cfg.cell_id, metrics)
