#!/usr/bin/env python3
"""Launch a controlled Search-R1 GRPO run and record its manifest."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(os.environ.get("WORK_ROOT", str(Path(__file__).resolve().parents[2])))
SEARCH = Path(os.environ.get("SEARCH_ROOT", str(Path(__file__).resolve().parents[1])))
UPSTREAM = SEARCH / "vendor/Search-R1-route-a1"
MODEL = ROOT / "shared/models/Qwen2.5-1.5B-Instruct"
DATA = ROOT / "shared/datasets/search_r1/nq_search"
NAMES = {"r0": "search_r0_grpo", "cost": "search_r1_cost"}
UPSTREAM_SHA = "598e61bd1d36895726d28a8d06b3a15bed19f5d3"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def repo_commit() -> str | None:
    git = "git"
    try:
        return subprocess.check_output([str(git), "rev-parse", "HEAD"], cwd=SEARCH, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_manifest(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=NAMES)
    parser.add_argument("--plan", action="store_true", help="Print the launch command without training")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--eval-budget", type=int, choices=[1, 2, 4])
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if bool(args.eval_budget) != bool(args.checkpoint):
        parser.error("--eval-budget and --checkpoint must be provided together")
    if args.smoke and args.eval_budget:
        parser.error("--smoke cannot be combined with --eval-budget")
    evaluating = args.eval_budget is not None
    if evaluating:
        if not (args.checkpoint / "config.json").is_file():
            parser.error("checkpoint must be a Hugging Face actor directory")
        run = NAMES[args.variant] + f"_budget{args.eval_budget}_eval"
    else:
        run = NAMES[args.variant] + ("_smoke" if args.smoke else "")
    model_path = args.checkpoint if evaluating else MODEL
    budget = args.eval_budget if evaluating else 2
    logs = SEARCH / "logs" / run
    checkpoints = SEARCH / "checkpoints" / run
    manifest_path = SEARCH / "results/manifests" / (run + ".json")
    search_cost = 0.0 if args.variant == "r0" else 0.02
    updates = 0 if evaluating else (1 if args.smoke else args.steps)
    # This upstream trainer starts at step 1 and stops when the counter increments
    # to total_training_steps. Add one for training runs to execute and save step N.
    trainer_steps = 1 if evaluating else updates + 1
    overrides = [
        f"data.train_files={DATA / 'train.parquet'}",
        f"data.val_files={DATA / 'test_500.parquet'}",
        "data.train_data_num=null",
        "data.val_data_num=null",
        "data.train_batch_size=6",
        "data.val_batch_size=32",
        "data.max_prompt_length=2048",
        "data.max_response_length=256",
        "data.max_start_length=512",
        "data.max_obs_length=256",
        "data.shuffle_train_dataloader=True",
        "algorithm.adv_estimator=grpo",
        "algorithm.no_think_rl=false",
        f"actor_rollout_ref.model.path={model_path}",
        "actor_rollout_ref.model.enable_gradient_checkpointing=true",
        "actor_rollout_ref.model.use_remove_padding=false",
        "actor_rollout_ref.actor.optim.lr=1e-6",
        "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.285",
        "actor_rollout_ref.actor.use_kl_loss=true",
        "actor_rollout_ref.actor.kl_loss_coef=0.001",
        "actor_rollout_ref.actor.kl_loss_type=low_var_kl",
        "actor_rollout_ref.actor.state_masking=true",
        "actor_rollout_ref.actor.ppo_mini_batch_size=24",
        "actor_rollout_ref.actor.ppo_micro_batch_size=3",
        "actor_rollout_ref.actor.fsdp_config.param_offload=false",
        "actor_rollout_ref.actor.fsdp_config.grad_offload=false",
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload=false",
        "actor_rollout_ref.ref.log_prob_micro_batch_size=3",
        "actor_rollout_ref.ref.fsdp_config.param_offload=false",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size=3",
        "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
        "actor_rollout_ref.rollout.name=vllm",
        "actor_rollout_ref.rollout.gpu_memory_utilization=0.22",
        "actor_rollout_ref.rollout.max_num_batched_tokens=4096",
        "actor_rollout_ref.rollout.max_num_seqs=128",
        "actor_rollout_ref.rollout.n_agent=4",
        "actor_rollout_ref.rollout.n=1",
        "actor_rollout_ref.rollout.temperature=1",
        "trainer.logger=['console','wandb']",
        f"+trainer.val_only={str(evaluating).lower()}",
        f"+trainer.val_before_train={'false' if args.smoke else 'true'}",
        f"+trainer.val_after_train={'false' if args.smoke or evaluating else 'true'}",
        "trainer.default_hdfs_dir=null",
        "trainer.n_gpus_per_node=3",
        "trainer.nnodes=1",
        f"trainer.save_freq={-1 if evaluating else (1 if args.smoke else 50)}",
        f"trainer.test_freq={-1 if (args.smoke or evaluating) else 100}",
        "trainer.project_name=cost_aware_search_r1",
        "+trainer.seed=42",
        f"trainer.experiment_name={run}",
        "trainer.total_epochs=15",
        f"trainer.total_training_steps={trainer_steps}",
        f"trainer.default_local_dir={checkpoints}",
        f"+trainer.trajectory_dir={logs}",
        f"max_turns={budget}",
        "do_search=true",
        "retriever.url=http://127.0.0.1:8000/retrieve",
        "retriever.topk=3",
        f"+reward_model.search_cost_lambda={search_cost}",
    ]
    command = [sys.executable, "-m", "verl.trainer.main_ppo", *overrides]
    if args.plan:
        print(json.dumps(command, indent=2))
        return
    if manifest_path.exists() or logs.exists() or checkpoints.exists():
        raise FileExistsError("Select a fresh output directory for this run")
    logs.mkdir(parents=True)
    checkpoints.mkdir(parents=True)
    manifest = {
        "project": "search_agent_rl",
        "run_name": run,
        "upstream_url": "https://github.com/PeterGriffinJin/Search-R1",
        "upstream_commit": UPSTREAM_SHA,
        "our_repo_commit": repo_commit(),
        "model": str(model_path),
        "mode": "evaluation" if evaluating else "training",
        "dataset": str(DATA),
        "seed": 42,
        "reward": "answer_em" if args.variant == "r0" else "answer_em_minus_0.02_per_search_call",
        "search_cost_lambda": search_cost,
        "max_search_calls": budget,
        "train_steps": updates,
        "evaluation_split": "nq_test_500_seed42" if evaluating else None,
        "gpu_ids": os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2"),
        "start_time": now(),
        "end_time": None,
        "command": command,
        "checkpoint": str(checkpoints),
        "log": str(logs / "train.log"),
        "status": "running",
    }
    write_manifest(manifest_path, manifest)
    try:
        env = os.environ.copy()
        env["WANDB_MODE"] = "offline"
        env["PYTHONPATH"] = os.pathsep.join([str(UPSTREAM), str(SEARCH / "scripts"), *filter(None, [env.get("PYTHONPATH")])])
        subprocess.run(command, cwd=UPSTREAM, check=True, env=env)
    except Exception:
        manifest["status"] = "failed"
        raise
    else:
        manifest["status"] = "done"
    finally:
        manifest["end_time"] = now()
        write_manifest(manifest_path, manifest)


if __name__ == "__main__":
    main()
