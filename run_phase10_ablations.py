"""Isolated, budget-bounded Phase 10B PPO ablation experiments.

No experiment runs unless at least one explicit episode/transition budget is
provided. Outputs are always written to new seed-specific directories.
"""

import argparse
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True

import torch

from Envs.edge_cloud_rl_env import EdgeCloudSchedulingEnv
from rl.experiment_provenance import CampaignGuard
from rl.baselines import BASELINE_POLICIES, random_feasible_policy_factory
from rl.features import build_candidate_features, resolve_candidates
from rl.ppo_agent import PPOAgent, PPOConfig
from rl.phase10_validation import (
    CORRECTED_MANIFEST,
    canonical_fingerprint,
    load_corrected_workloads,
    sha256_file,
)
from rl.rollout_buffer import RolloutBuffer, Transition
from rl.workload_provider import reference_nodes, synthetic_layered_dag
from train_full_ppo import build_curriculum


ROOT = Path(__file__).resolve().parent
PLAN_PATH = ROOT / "configs" / "phase10_ablation_plan.json"
TRAINING_CONFIG_PATH = ROOT / "configs" / "ppo_full_training.json"
VALIDATION_CONFIG_PATH = ROOT / "configs" / "phase10_validation.json"
RESOURCE_CONFIG_PATH = ROOT / "configs" / "edge_cloud_pegasus_c_constrained.json"
RESULTS_ROOT = ROOT / "results" / "phase10_ablations"
SOURCE_FILES = (
    "run_phase10_ablations.py",
    "train_full_ppo.py",
    "Envs/edge_cloud_rl_env.py",
    "Envs/edge_cloud_simulator.py",
    "rl/features.py",
    "rl/actor_critic.py",
    "rl/ppo_agent.py",
    "rl/rollout_buffer.py",
    "rl/baselines.py",
    "rl/workload_provider.py",
    "rl/phase10_validation.py",
    "rl/experiment_provenance.py",
)


def _git_snapshot():
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.PIPE
    ).strip()
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=ROOT, text=True, stderr=subprocess.PIPE,
    )
    return commit, status


def _source_hashes():
    return {path: sha256_file(ROOT / path) for path in SOURCE_FILES}


def _create_run_directory(experiment, seed, run_id=None, root=RESULTS_ROOT):
    run_id = run_id or (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        + "_" + uuid.uuid4().hex[:8]
    )
    run_dir = Path(root) / experiment / f"seed_{seed}_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _validate_tree_status(git_status, require_clean):
    clean = not bool(git_status.strip())
    if require_clean and not clean:
        raise RuntimeError(
            "Strict clean-tree mode requires an initially clean Git working tree"
        )
    return clean


def _config_hashes():
    paths = (
        PLAN_PATH, TRAINING_CONFIG_PATH, VALIDATION_CONFIG_PATH,
        CORRECTED_MANIFEST, RESOURCE_CONFIG_PATH,
    )
    return {str(path.relative_to(ROOT)): sha256_file(path) for path in paths}


def build_pre_execution_metadata(
    experiment, seed, commit, git_status, training_manifest_path,
    effective_config_path, effective_config, max_episodes, max_transitions,
    eval_frequency,
):
    return {
        "capture_stage": "before training execution; before generated result files",
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "git_status_porcelain_before_execution": git_status,
        "working_tree_clean_before_execution": not bool(git_status.strip()),
        "source_sha256": _source_hashes(),
        "configuration_sha256": {
            **_config_hashes(),
            "effective_configuration.json": sha256_file(effective_config_path),
        },
        "training_workload_manifest": {
            "path": str(training_manifest_path),
            "sha256": sha256_file(training_manifest_path),
        },
        "validation_manifest": {
            "path": str(CORRECTED_MANIFEST.relative_to(ROOT)),
            "sha256": sha256_file(CORRECTED_MANIFEST),
        },
        "python_version": sys.version,
        "pytorch_version": str(torch.__version__),
        "platform": platform.platform(),
        "random_seeds": {
            "training_curriculum": seed,
            "torch": seed,
            "B_mixed_allocation": (seed ^ 0x10B2026) if experiment == "B_mixed" else None,
            "random_feasible_validation": "SHA-256(workflow_fingerprint, delay, phase10b)",
        },
        "full_hyperparameter_configuration": effective_config,
        "experiment": experiment,
        "seed": seed,
        "episode_budget": max_episodes,
        "transition_budget": max_transitions,
        "evaluation_frequency_episodes": eval_frequency,
    }


def _mixed_curriculum(seed, config):
    base = build_curriculum(seed, config=config)
    if len(base) != sum(stage["episodes"]
                        for stage in config["curriculum"]["machine_readable_stages"]):
        raise ValueError("Phase 9 curriculum length disagrees with training configuration")
    schedule = []
    stage_ends = []
    offset = 0
    for stage in config["curriculum"]["machine_readable_stages"]:
        offset += stage["episodes"]
        stage_ends.append((offset, stage))
    allocation_rng = random.Random(seed ^ 0x10B2026)
    replacements = {}
    stage_start = 0
    for stage_end, stage in stage_ends:
        if stage["name"] == "stage1":
            stage_start = stage_end
            continue
        count = stage["episodes"]
        counts = {
            "size10": count // 4,
            "size20_30": count // 4,
            "original": count - 2 * (count // 4),
        }
        groups = []
        for label, amount in counts.items():
            groups.extend([label] * amount)
        allocation_rng.shuffle(groups)
        group_positions = {}
        for local_index, label in enumerate(groups):
            position = group_positions.get(label, 0)
            group_positions[label] = position + 1
            replacements[stage_start + local_index] = (
                label, position, counts, stage
            )
        stage_start = stage_end

    for index, (name, _, _, _) in enumerate(base):
        if index not in replacements:
            schedule.append(base[index])
            continue
        label, position, _, stage = replacements[index]
        original_size = int(name.rsplit("-", 1)[0].split("-")[-1])
        episode_seed = int(name.rsplit("-", 1)[1])
        if label == "size10":
            size = 10
        elif label == "size20_30":
            size = allocation_rng.randint(20, 30)
        else:
            size = original_size
        topology = "narrow" if (position + seed) % 2 == 0 else "wide"
        delay = (position + seed) % 3
        delay_seconds = (0.0, 5.0, 20.0)[delay]
        width = 5 if topology == "narrow" else max(5, size // 2)
        tasks, deps = synthetic_layered_dag(size, episode_seed, max_layer_width=width)
        mixed_name = (
            f"{stage['name']}-synthetic-{label}-{topology}-{size}-{episode_seed}"
        )
        schedule.append((mixed_name, tasks, deps, delay_seconds))
    return schedule


def build_training_manifest(experiment, seed, config):
    if experiment == "B_mixed":
        curriculum = _mixed_curriculum(seed, config)
    else:
        curriculum = build_curriculum(seed, config=config)
    items = []
    for episode_index, (name, tasks, deps, delay) in enumerate(curriculum):
        items.append({
            "episode": episode_index,
            "workload": name,
            "workflow_size": len(tasks),
            "workflow_fingerprint": canonical_fingerprint(tasks, deps),
            "observation_delay_seconds": delay,
        })
    return curriculum, items


def _make_agent(env, nodes, links, workload, config, seed):
    _, tasks, deps, _ = workload
    observation = env.reset(nodes, tasks, deps, links=links, observation_delay=0.0)
    candidates = resolve_candidates(env.sim, observation["candidates"])
    features = build_candidate_features(env.sim, candidates)
    hp = config["hyperparameters"]
    ppo_config = PPOConfig(
        gamma=hp["gamma"], gae_lambda=hp["gae_lambda"], clip_eps=hp["clip_eps"],
        value_coef=hp["value_coef"], entropy_coef=hp["entropy_coef"],
        learning_rate=hp["learning_rate"], max_grad_norm=hp["max_grad_norm"],
        update_epochs=hp["update_epochs"],
        normalize_advantages=hp["normalize_advantages"],
    )
    return PPOAgent(features["feature_dim"], features["global_dim"], ppo_config, seed=seed)


def _episode(env, agent, nodes, links, workload, decision_budget):
    name, tasks, deps, delay = workload
    env.max_decisions = decision_budget
    observation = env.reset(
        nodes, tasks, deps, links=links, observation_delay=delay
    )
    buffer = RolloutBuffer()
    raw_reward = 0.0
    shaped_reward = 0.0
    last_result = None
    while not observation["done"]:
        candidates = resolve_candidates(env.sim, observation["candidates"])
        features = build_candidate_features(env.sim, candidates)
        candidate_tensor = torch.tensor(features["candidate_features"], dtype=torch.float32)
        global_tensor = torch.tensor(features["global_features"], dtype=torch.float32)
        action, log_prob, value = agent.act(candidate_tensor, global_tensor)
        last_result = env.step(action)
        buffer.add(Transition(
            candidate_tensor, global_tensor, action, float(log_prob), float(value),
            last_result.reward, last_result.terminated, last_result.truncated,
        ))
        raw_reward += last_result.raw_reward
        shaped_reward += last_result.reward
        observation = last_result.observation

    terminated = last_result.terminated if last_result else env._terminated
    truncated = last_result.truncated if last_result else env._truncated
    success = env.metrics()["completed_tasks"] == env.metrics()["task_count"]
    bootstrap_value = 0.0
    if truncated and not terminated and last_result is not None:
        final_candidates = resolve_candidates(env.sim, last_result.observation["candidates"])
        final_features = build_candidate_features(env.sim, final_candidates)
        candidate_tensor = torch.tensor(final_features["candidate_features"], dtype=torch.float32)
        global_tensor = torch.tensor(final_features["global_features"], dtype=torch.float32)
        bootstrap_value = agent.value_of(candidate_tensor, global_tensor)

    failure_reason = None
    if not success:
        if truncated:
            failure_reason = "decision_budget" if (
                decision_budget is not None and env._decisions_taken >= decision_budget
            ) else "advance_budget"
        elif last_result is not None and last_result.info.get("reason"):
            failure_reason = last_result.info["reason"]
        else:
            failure_reason = "unschedulable_or_incomplete"
    metrics = env.metrics()
    record = {
        "workload": name,
        "workflow_size": len(tasks),
        "workflow_fingerprint": canonical_fingerprint(tasks, deps),
        "resource_configuration": str(RESOURCE_CONFIG_PATH.relative_to(ROOT)),
        "observation_delay_seconds": delay,
        "makespan": metrics["makespan"],
        "raw_reward": raw_reward,
        "reward": shaped_reward,
        "completion_rate": metrics["completed_tasks"] / max(metrics["task_count"], 1),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "failure_reason": failure_reason,
        "transitions": len(buffer),
    }
    return buffer, bootstrap_value, record


def _ppo_action(agent):
    def action(env, candidate_ids):
        candidates = resolve_candidates(env.sim, candidate_ids)
        features = build_candidate_features(env.sim, candidates)
        cf = torch.tensor(features["candidate_features"], dtype=torch.float32)
        gf = torch.tensor(features["global_features"], dtype=torch.float32)
        return agent.act(cf, gf, deterministic=True)[0]
    return action


def _evaluate_policy(env, nodes, links, workloads, delays, policy, policy_name):
    rows = []
    for name, source, topology, size, seed, tasks, deps, fingerprint in workloads:
        for delay in delays:
            observation = env.reset(
                nodes, tasks, deps, links=links, observation_delay=delay
            )
            result = None
            while not observation["done"]:
                result = env.step(policy(env, observation["candidates"]))
                observation = result.observation
            metrics = env.metrics()
            rows.append({
                "workload": name,
                "source": source,
                "topology": topology,
                "size": size,
                "generator_seed": seed,
                "fingerprint": fingerprint,
                "delay": delay,
                "policy": policy_name,
                "completed": metrics["completed_tasks"] == metrics["task_count"],
                "completed_tasks": metrics["completed_tasks"],
                "makespan": metrics["makespan"],
                "terminated": result.terminated if result else env._terminated,
                "truncated": result.truncated if result else env._truncated,
            })
    return rows


def _summary(rows):
    finished = [row for row in rows if row["completed"]]
    return {
        "cases": len(rows),
        "completed": len(finished),
        "completion_rate": len(finished) / len(rows) if rows else 0.0,
        "truncated": sum(bool(row["truncated"]) for row in rows),
        "mean_makespan_completed": (
            sum(row["makespan"] for row in finished) / len(finished) if finished else None
        ),
    }


def _rank(rows):
    summary = _summary(rows)
    mean = summary["mean_makespan_completed"]
    return summary["completed"], -(mean if mean is not None else float("inf"))


def _baseline_validation(env, nodes, links, workloads, delays):
    from rl.baselines import random_feasible_policy_factory

    policies = list(BASELINE_POLICIES.items())
    random_rows = []
    for name, source, topology, size, seed, tasks, deps, fingerprint in workloads:
        for delay in delays:
            random_seed = int(hashlib.sha256(
                f"{fingerprint}:{delay}:phase10b".encode("utf-8")
            ).hexdigest()[:16], 16)
            policy = random_feasible_policy_factory(random_seed)
            random_rows.extend(_evaluate_policy(
                env, nodes, links,
                [(name, source, topology, size, seed, tasks, deps, fingerprint)],
                [delay], policy, "random_feasible_phase10b",
            ))
    output = {}
    for policy_name, policy in policies:
        rows = _evaluate_policy(
            env, nodes, links, workloads, delays, policy, policy_name
        )
        output[policy_name] = {"summary": _summary(rows), "per_case": rows}
    output["random_feasible_phase10b"] = {
        "summary": _summary(random_rows), "per_case": random_rows
    }
    return output


def _arm_configuration(experiment, config, plan):
    arm = plan["arms"][experiment]
    if experiment == "D_combined":
        raise ValueError(
            "D_combined is conditional and is not authorized by the Phase 10B A-C plan"
        )
    return {
        "arm_definition": arm,
        "hyperparameters": dict(config["hyperparameters"]),
        "curriculum": arm["curriculum"],
        "learning_rate_schedule": arm["learning_rate"],
        "target_kl": arm.get("target_kl"),
        "controlled_variables": [
            "Actor-Critic architecture and feature construction",
            "reward, gamma, GAE lambda, clip epsilon, optimizer and update epochs",
            "reference resource configuration and observation-delay set",
            "fixed corrected development validation workloads and policy baselines",
            "one independently reset episode per PPO update",
            "deterministic validation and completion-first checkpoint ranking",
        ],
    }


def run_one(experiment, seed, max_episodes, max_transitions, eval_frequency,
            require_clean=False, campaign=None):
    standalone = campaign is None
    if standalone:
        campaign = _start_campaign(
            [experiment], [seed], max_episodes, max_transitions,
            eval_frequency, require_clean,
        )
    pre_run = campaign.verify()
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    config = json.loads(TRAINING_CONFIG_PATH.read_text(encoding="utf-8"))
    workloads, manifest = load_corrected_workloads()
    curriculum, training_manifest = build_training_manifest(experiment, seed, config)
    if max_episodes is not None:
        curriculum = curriculum[:max_episodes]
        training_manifest = training_manifest[:max_episodes]
    if not curriculum:
        raise ValueError("Training budget selected zero episodes")

    run_dir = _create_run_directory(experiment, seed, root=campaign.output_root)
    training_manifest_path = run_dir / "training_workloads.json"
    campaign.write_json(training_manifest_path, training_manifest)
    config_path = run_dir / "effective_configuration.json"
    effective_config = _arm_configuration(experiment, config, plan)
    campaign.write_json(config_path, effective_config)
    metadata = build_pre_execution_metadata(
        experiment, seed, pre_run["git_commit"], pre_run["git_status_porcelain"],
        training_manifest_path.relative_to(ROOT), config_path, effective_config,
        max_episodes, max_transitions, eval_frequency,
    )
    metadata.update({
        "capture_stage": "before this run's outputs and training; campaign outputs may already exist",
        "pre_campaign": campaign.initial,
        "pre_run": pre_run,
        "campaign_directory": str(campaign.output_root.relative_to(ROOT)),
    })
    campaign.write_json(run_dir / "pre_execution_metadata.json", metadata)
    campaign.verify()

    random.seed(seed)
    torch.manual_seed(seed)
    start = time.perf_counter()
    nodes, links = reference_nodes()
    env = EdgeCloudSchedulingEnv(
        observation_mode="observed_only_admission", max_decisions=5000
    )
    agent = _make_agent(env, nodes, links, curriculum[0], config, seed)
    validation_delays = manifest["observation_delays_seconds"]
    baseline_start = time.perf_counter()
    baselines = _baseline_validation(env, nodes, links, workloads, validation_delays)
    baseline_elapsed = time.perf_counter() - baseline_start
    campaign.write_json(run_dir / "baseline_validation.json", baselines)

    training_rows = []
    validation_rows = []
    best_rank = None
    best_checkpoint = None
    transitions_seen = 0
    training_start = time.perf_counter()
    for episode_index, workload in enumerate(curriculum):
        if max_transitions is not None and transitions_seen >= max_transitions:
            break
        remaining = (
            max_transitions - transitions_seen
            if max_transitions is not None else 5000
        )
        decision_budget = max(1, min(5000, remaining))
        buffer, bootstrap, episode = _episode(
            env, agent, nodes, links, workload, decision_budget
        )
        transitions_seen += len(buffer)

        update_stats = None
        if len(buffer):
            learning_rate = config["hyperparameters"]["learning_rate"]
            if experiment == "C_decay":
                total_episodes = config["curriculum"]["total_episodes_per_seed"]
                progress = episode_index / max(total_episodes - 1, 1)
                learning_rate = 3e-4 + (3e-5 - 3e-4) * progress
                for group in agent.optimizer.param_groups:
                    group["lr"] = learning_rate
            update_stats = agent.update(
                buffer, bootstrap_value=bootstrap,
                complete_episodes=int(episode["terminated"]),
            )
            for value in update_stats.values():
                if isinstance(value, (float, int)) and not torch.isfinite(
                    torch.tensor(float(value))
                ):
                    raise FloatingPointError("Non-finite PPO update diagnostic")
        training_rows.append({
            "episode": episode_index + 1,
            **episode,
            "ppo_update_performed": update_stats is not None,
            "update": update_stats,
            "cumulative_environment_transitions": transitions_seen,
        })

        is_final = (
            episode_index + 1 == len(curriculum)
            or (max_transitions is not None and transitions_seen >= max_transitions)
        )
        if (episode_index + 1) % eval_frequency == 0 or is_final:
            evaluated = _evaluate_policy(
                env, nodes, links, workloads, validation_delays,
                _ppo_action(agent), f"ppo_{experiment}_seed_{seed}",
            )
            summary = _summary(evaluated)
            validation_rows.append({
                "after_episode": episode_index + 1,
                "cumulative_environment_transitions": transitions_seen,
                "summary": summary,
                "per_case": evaluated,
            })
            campaign.write(run_dir / "last.pt", lambda path: agent.save(str(path)))
            rank = _rank(evaluated)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_checkpoint = episode_index + 1
                campaign.write(run_dir / "best.pt", lambda path: agent.save(str(path)))

    training_elapsed = time.perf_counter() - training_start
    elapsed = time.perf_counter() - start
    campaign.write(run_dir / "last.pt", lambda path: agent.save(str(path)))
    campaign.write_json(run_dir / "training_log.json", training_rows)
    campaign.write_json(run_dir / "validation_log.json", validation_rows)
    post_run = campaign.verify()
    training_successes = sum(row["completion_rate"] >= 1.0 for row in training_rows)
    training_truncations = sum(row["truncated"] for row in training_rows)
    final_validation = validation_rows[-1]["summary"] if validation_rows else None
    run_summary = {
        "experiment": experiment,
        "seed": seed,
        "episodes_executed": len(training_rows),
        "ppo_updates": sum(row["ppo_update_performed"] for row in training_rows),
        "environment_transitions": transitions_seen,
        "wall_clock_seconds": elapsed,
        "baseline_wall_clock_seconds": baseline_elapsed,
        "training_and_validation_wall_clock_seconds": training_elapsed,
        "seconds_per_transition": (
            training_elapsed / transitions_seen if transitions_seen else None
        ),
        "training_completed_episodes": training_successes,
        "training_completion_rate": (
            training_successes / len(training_rows) if training_rows else 0.0
        ),
        "training_truncated_episodes": training_truncations,
        "training_truncation_rate": (
            training_truncations / len(training_rows) if training_rows else 0.0
        ),
        "final_validation_summary": final_validation,
        "validation_checkpoints": len(validation_rows),
        "best_checkpoint_episode": best_checkpoint,
        "best_validation_rank": best_rank,
        "validation_cases": manifest["unique_case_count"],
        "post_execution_git_status_porcelain": post_run["git_status_porcelain"],
        "post_run": post_run,
        "git_status_capture_note": (
            "pre_campaign precedes all campaign outputs; pre_run precedes this "
            "run's outputs; post_run precedes run_summary.json. Campaign state "
            "records the status after the run summary has been written."
        ),
    }
    campaign.write_json(run_dir / "run_summary.json", run_summary)
    if standalone:
        campaign.record_state([str(run_dir.relative_to(ROOT))], "completed")
    return run_dir, run_summary


def _start_campaign(experiments, seeds, max_episodes, max_transitions,
                    eval_frequency, require_clean):
    identifier = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        + "_" + uuid.uuid4().hex[:8]
    )
    return CampaignGuard(
        ROOT, RESULTS_ROOT / f"campaign_{identifier}", require_clean,
        {
            "experiments": experiments, "seeds": seeds,
            "max_episodes": max_episodes, "max_transitions": max_transitions,
            "evaluation_frequency": eval_frequency,
        },
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiments", nargs="+",
        choices=("A_control", "B_mixed", "C_decay"),
        required=True,
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=[1234, 2345, 3456]
    )
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--max-transitions", type=int)
    parser.add_argument("--eval-frequency", type=int, default=25)
    parser.add_argument("--require-clean", action="store_true")
    args = parser.parse_args(argv)
    if args.max_episodes is None and args.max_transitions is None:
        parser.error("provide --max-episodes and/or --max-transitions; unbounded runs are disabled")
    if args.max_episodes is not None and args.max_episodes <= 0:
        parser.error("--max-episodes must be positive")
    if args.max_transitions is not None and args.max_transitions <= 0:
        parser.error("--max-transitions must be positive")
    if args.eval_frequency <= 0:
        parser.error("--eval-frequency must be positive")

    campaign = _start_campaign(
        args.experiments, args.seeds, args.max_episodes, args.max_transitions,
        args.eval_frequency, args.require_clean,
    )
    completed_runs = []
    for experiment in args.experiments:
        for seed in args.seeds:
            output, summary = run_one(
                experiment, seed, args.max_episodes, args.max_transitions,
                args.eval_frequency, campaign=campaign,
            )
            completed_runs.append(str(output.relative_to(ROOT)))
            campaign.record_state(completed_runs, "running")
            print(json.dumps({
                "output": str(output), "experiment": experiment, "seed": seed,
                "episodes_executed": summary["episodes_executed"],
                "environment_transitions": summary["environment_transitions"],
            }))
    campaign.record_state(completed_runs, "completed")


if __name__ == "__main__":
    main()
