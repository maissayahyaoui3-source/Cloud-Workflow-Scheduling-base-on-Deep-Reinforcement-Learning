"""Phase 10D gate preparation, development-only smoke, and explicitly approved evaluation.

No command defaults to held-out performance evaluation. Final execution requires
--execute, the exact approved protocol SHA-256, and a clean committed tree.
"""

import argparse
import hashlib
import json
import math
import platform
import statistics
import sys
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True

import torch

from Envs.edge_cloud_rl_env import EdgeCloudSchedulingEnv
from edge_cloud_experiment import load_config
from rl.baselines import BASELINE_POLICIES, random_feasible_policy_factory
from rl.experiment_provenance import CampaignGuard
from rl.heldout_protocol import (
    ACQUISITION, CONFIGURATIONS, HELDOUT, ROOT, SEEDS, audit_datasets, file_record,
    freeze_models, parameter_hash, read, reconstruct, require, verify_files,
)
from rl.phase10_validation import canonical_fingerprint, load_corrected_workloads, sha256_file
from rl.ppo_agent import PPOAgent
from run_phase10_ablations import _evaluate_policy, _ppo_action


POLICIES = (*BASELINE_POLICIES, "random_feasible",
            *(f"ppo_C_decay_seed_{seed}" for seed in SEEDS))
DELAYS = (0, 5, 20)
MAX_DECISIONS = 5000


def new_guard(prefix, strict, selection):
    identifier = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid.uuid4().hex[:8]
    return CampaignGuard(ROOT, ROOT / "results" / prefix / identifier, strict, selection)


def snapshot():
    probe = CampaignGuard.__new__(CampaignGuard)
    probe.root = ROOT
    return probe.snapshot()


def case_seed(fingerprint, configuration, delay):
    payload = f"phase10d-v1|{fingerprint}|{configuration}|{float(delay):.1f}"
    return int(hashlib.sha256(payload.encode("ascii")).hexdigest()[:16], 16)


def matrix_cases(workloads):
    return [
        {"workload_id": row["workload_id"], "fingerprint": row["fingerprint"],
         "configuration": configuration, "observation_delay": delay,
         "random_seed": case_seed(row["fingerprint"], configuration, delay),
         "policies": list(POLICIES)}
        for row in workloads for configuration in CONFIGURATIONS for delay in DELAYS
    ]


def verify_development_checkpoints(models):
    workloads, manifest = load_corrected_workloads()
    nodes, _, _, links = load_config(ROOT / CONFIGURATIONS["C_constrained"])
    results = []
    for model in models["models"]:
        agent = PPOAgent.load(str(ROOT / model["checkpoint"]["path"]), seed=model["seed"])
        before = parameter_hash(agent)
        env = EdgeCloudSchedulingEnv(observation_mode="observed_only_admission", max_decisions=MAX_DECISIONS)
        started = time.perf_counter()
        rows = _evaluate_policy(
            env, nodes, links, workloads, manifest["observation_delays_seconds"],
            _ppo_action(agent), f"ppo_C_decay_seed_{model['seed']}")
        directory = (ROOT / model["checkpoint"]["path"]).parent
        selected = next(row for row in read(directory / "validation_log.json")
                        if row["after_episode"] == model["selected_episode"])
        require(rows == selected["per_case"], "Frozen best checkpoint fails development reproduction")
        require(parameter_hash(agent) == before == model["parameter_sha256"],
                "Development verification changed model parameters")
        results.append({"seed": model["seed"], "selected_episode": model["selected_episode"],
                        "development_cases": len(rows), "exact_reproduction": True,
                        "wall_clock_seconds": time.perf_counter() - started})
    return results


def prepare_gate(initial_state=None):
    guard = new_guard("phase10_heldout_gate", False, {
        "operation": "freeze and audit only; zero held-out scheduling",
    })
    if initial_state is not None:
        original = read(initial_state)
        verify_files([{"path": name, "sha256": value}
                      for name, value in original["historical_results_sha256"].items()])
        guard.write_json(guard.output_root / "initial_task_state.json", original)
    models = freeze_models()
    guard.write_json(guard.output_root / "final_model_selection.json", models)
    guard.write_json(guard.output_root / "development_checkpoint_reproduction.json",
                     verify_development_checkpoints(models))
    audit = audit_datasets()
    guard.write_json(guard.output_root / "dataset_audit.json", audit)
    heldout = {
        "workloads": audit["workloads"], "duplicate_aliases": audit["duplicate_aliases"],
        "original_skipped": audit["skipped"], "matrix": matrix_cases(audit["workloads"]),
        "source_execution_groups": len(audit["source_execution_groups"]),
        "primary_evaluations": len(audit["workloads"]) * 3 * 3 * len(POLICIES),
        "source_inputs": audit["input_files"],
    }
    guard.write_json(guard.output_root / "heldout_evaluation_manifest.json", heldout)
    protocol = {
        "version": "phase10d-frozen-v1",
        "status": "GATE ONLY; held-out execution requires separate explicit approval and commit",
        "models": file_record(guard.output_root / "final_model_selection.json"),
        "heldout_manifest": file_record(guard.output_root / "heldout_evaluation_manifest.json"),
        "dataset_audit": file_record(guard.output_root / "dataset_audit.json"),
        "preparation_snapshot": guard.initial,
        "configuration_files": {name: file_record(Path(path)) for name, path in CONFIGURATIONS.items()},
        "observation_delays": list(DELAYS), "observation_mode": "observed_only_admission",
        "policies": list(POLICIES), "max_decisions": MAX_DECISIONS,
        "max_advance_steps": 100000, "deterministic_ppo": True,
        "last_checkpoint_sensitivity": False, "training_or_parameter_updates": False,
        "size26_decision": (
            "User approved option A before performance evaluation: retain one unique actual-size-26 "
            "DAG per 1000Genome instance; separate size-26 subgroup, never relabel 30/40/50."
        ),
        "primary_evaluations": heldout["primary_evaluations"],
        "random_seed_rule": "first 16 SHA-256 hex of phase10d-v1|fingerprint|configuration|delay(.1f)",
        "normalization": "Frozen features.py; no fitting or calibration on held-out",
        "utilization": (
            "mean_active_* is the unweighted mean of per-node integrated resource occupancy "
            "divided by capacity times union of active task intervals, excluding inactive nodes. "
            "native_node_utilization uses simulator resource-time / capacity / makespan. "
            "For incomplete cases native metrics are partial: makespan uses completed finish times "
            "while native occupancy counters include scheduled durations. Active utilization is "
            "clipped at simulation_time; partial makespans must not rank failures favorably."
        ),
        "failure_policy": (
            "Preserve terminated/truncated/incomplete outcomes. Unexpected software exceptions "
            "persist an explicit campaign error and abort; never silently drop or restart cases."
        ),
        "analysis_protocol": {
            "primary_unit": "nine original source execution filenames plus SHA-256",
            "pairing": "identical fingerprint, infrastructure, delay; each PPO seed separately",
            "fixed_reference": "independent_fcfs_min_finish (fixed before held-out results)",
            "comparators": list(BASELINE_POLICIES),
            "summaries": ["mean", "median", "sample standard deviation", "IQR",
                          "completion", "better/equal/worse", "absolute paired differences",
                          "100*(1-mean(PPO)/mean(baseline))",
                          "mean(100*(1-PPO_i/baseline_i))"],
            "subgroups": ["family", "source instance", "actual DAG size", "configuration", "delay"],
            "macro_average": "equal-weight source-instance summaries, plus pooled case averages",
            "repeated_measures": "Overlapping subgraphs, delays and configurations are dependent",
            "uncertainty": (
                "Descriptive by default; no IID case-level significance tests. If intervals are "
                "requested later, resample original source groups with all nested cases together, "
                "stratified by family; three source groups/family and three PPO seeds limit inference."
            ),
            "incomplete_cases": (
                "Report all failures and denominators; paired makespan only for jointly complete "
                "cases with explicit counts, never rank incomplete cases by favorable partial time."
            ),
            "equal_tolerance_seconds": 1e-9,
            "zero_reference_makespan": "relative improvement undefined, report null and explicit count",
        },
        "limitations": audit["limitations"] + [
            "Simulation only, not a Kubernetes deployment or measured hardware resource requests.",
            "Natural delayed observations are pessimistic; zero rejections is not optimistic robustness.",
            "Random policy has one fixed per-case replicate; PPO seeds are not new execution instances.",
        ],
    }
    guard.write_json(guard.output_root / "evaluation_protocol.json", protocol)
    guard.record_state([], "gate_prepared_no_heldout_evaluation")
    return guard.output_root / "evaluation_protocol.json"


def load_protocol(path, include_heldout=False):
    protocol = read(path)
    require(protocol["version"] == "phase10d-frozen-v1", "Unknown frozen protocol")
    require(protocol["policies"] == list(POLICIES) and protocol["observation_delays"] == list(DELAYS),
            "Protocol policy/delay drift")
    require(protocol["observation_mode"] == "observed_only_admission"
            and protocol["max_decisions"] == MAX_DECISIONS
            and protocol["max_advance_steps"] == 100000
            and protocol["deterministic_ppo"] is True
            and protocol["training_or_parameter_updates"] is False
            and protocol["last_checkpoint_sensitivity"] is False,
            "Protocol execution settings drift")
    records = [protocol["models"], *protocol["configuration_files"].values()]
    if include_heldout:
        records.extend([protocol["heldout_manifest"], protocol["dataset_audit"]])
    verify_files(records)
    current = snapshot()
    for field in ("source_sha256", "configuration_sha256"):
        require(current[field] == protocol["preparation_snapshot"][field],
                f"Source/configuration changed after protocol freeze: {field}")
    models = read(ROOT / protocol["models"]["path"])
    require([row["seed"] for row in models["models"]] == list(SEEDS), "Missing frozen training seeds")
    verify_files([models["feature_normalization"]["implementation"]])
    if models["phase10c_analysis"] is not None:
        verify_files([models["phase10c_analysis"]])
    agents = {}
    for row in models["models"]:
        verify_files([row["checkpoint"], *row["evidence"]])
        agent = PPOAgent.load(str(ROOT / row["checkpoint"]["path"]), seed=row["seed"])
        agent.network.eval()
        for parameter in agent.network.parameters():
            parameter.requires_grad_(False)
        require(parameter_hash(agent) == row["parameter_sha256"], "Checkpoint model identity mismatch")
        agents[row["seed"]] = agent
    return protocol, models, agents


def union_duration(intervals):
    duration, end = 0.0, None
    for left, right in sorted(intervals):
        require(right >= left, "Invalid active interval")
        duration += right - max(left, end if end is not None else left) if end is None or right > end else 0
        end = max(right, end if end is not None else right)
    return duration


def active_utilization(sim):
    output = {}
    scheduled = {row["task_id"]: row for row in sim.trace if row["event"] == "scheduled"}
    for node_id, state in sim.nodes.items():
        ids = [task_id for task_id, placed in sim.placements.items() if placed == node_id]
        intervals = [(sim._start_times[tid], min(scheduled[tid]["finish"], sim.time))
                     for tid in ids if sim._start_times[tid] <= sim.time]
        duration = union_duration(intervals)
        if duration:
            cpu = sum(sim.tasks[tid].cpu * max(
                0.0, min(scheduled[tid]["finish"], sim.time) - sim._start_times[tid]) for tid in ids)
            memory = sum(sim.tasks[tid].memory * max(
                0.0, min(scheduled[tid]["finish"], sim.time) - sim._start_times[tid]) for tid in ids)
            output[node_id] = {"active_seconds": duration,
                               "cpu": cpu / (state.spec.cpu_capacity * duration),
                               "memory": memory / (state.spec.memory_capacity * duration)}
    return {
        "mean_active_cpu_utilization": statistics.mean(row["cpu"] for row in output.values()) if output else 0.0,
        "mean_active_memory_utilization": statistics.mean(row["memory"] for row in output.values()) if output else 0.0,
        "active_node_utilization": output,
    }


def evaluate_case(workload, tasks, dependencies, configuration, nodes, links,
                  delay, policy_name, agent=None, model=None):
    require(policy_name in POLICIES, "Unknown primary policy")
    fingerprint = canonical_fingerprint(tasks, dependencies)
    require(fingerprint == workload["fingerprint"], "Workload identity changed")
    seed = case_seed(fingerprint, configuration, delay)
    before_parameters = parameter_hash(agent) if agent is not None else None
    if agent is not None:
        require(model is not None and before_parameters == model["parameter_sha256"],
                "Frozen parameters changed before evaluation")
        require(policy_name == f"ppo_C_decay_seed_{model['seed']}", "Policy/checkpoint seed mismatch")
        policy = _ppo_action(agent)
    elif policy_name == "random_feasible":
        policy = random_feasible_policy_factory(seed)
    else:
        require(policy_name in BASELINE_POLICIES, "PPO policy requires a frozen model")
        policy = BASELINE_POLICIES[policy_name]
    started = time.perf_counter()
    env = EdgeCloudSchedulingEnv(
        observation_mode="observed_only_admission", max_decisions=MAX_DECISIONS,
        max_advance_steps=100000)
    observation = env.reset(nodes, tasks, dependencies, links=links, observation_delay=delay)
    decisions, decision_seconds = 0, 0.0
    with torch.inference_mode():
        while not observation["done"]:
            decision_start = time.perf_counter()
            action = policy(env, observation["candidates"])
            decision_seconds += time.perf_counter() - decision_start
            decisions += 1
            result = env.step(action)
            observation = result.observation
    wall = time.perf_counter() - started
    metrics = env.metrics()
    completed = metrics["completed_tasks"] == len(tasks)
    reason = None
    if not completed:
        reason = ("decision_budget" if decisions >= MAX_DECISIONS and env._truncated
                  else "advance_budget" if env._truncated else "unschedulable_or_event_exhausted")
    placements = Counter(env.sim.nodes[node_id].spec.tier for node_id in metrics["placements"].values())
    after_parameters = parameter_hash(agent) if agent is not None else None
    require(after_parameters == before_parameters, "Model weights changed during evaluation")
    require(all(math.isfinite(metrics[key]) for key in ("makespan", "communication_delay",
                                                       "transferred_bytes", "observation_wait_time")),
            "Non-finite simulation metric")
    return {
        "family": workload["family"], "source_instance": workload["instance"],
        "source_dataset_sha256": workload.get("source_dataset_sha256"),
        "workload_id": workload["workload_id"], "workflow_fingerprint": fingerprint,
        "task_count": len(tasks), "target_task_count": workload["target_size"],
        "dag_depth": workload["dag_depth"], "resource_configuration": configuration,
        "observation_delay": delay, "observation_mode": env.observation_mode,
        "policy": policy_name, "ppo_seed": model["seed"] if model else None,
        "checkpoint_sha256": model["checkpoint"]["sha256"] if model else None,
        "parameter_sha256_before": before_parameters, "parameter_sha256_after": after_parameters,
        "random_policy_seed": seed if policy_name == "random_feasible" else None,
        "makespan": metrics["makespan"], "simulation_time": env.sim.time,
        "completed_tasks": metrics["completed_tasks"], "completion_rate": metrics["completed_tasks"] / len(tasks),
        "completed": completed, "terminated": env._terminated, "truncated": env._truncated,
        "failure_reason": reason, **active_utilization(env.sim),
        "native_node_utilization": metrics["node_utilization"],
        "edge_tasks": placements["edge"], "cloud_tasks": placements["cloud"],
        "placements": metrics["placements"], "task_start_times": metrics["task_start_times"],
        "task_finish_times": metrics["task_finish_times"],
        "scheduled_finish_times": {row["task_id"]: row["finish"] for row in env.sim.trace
                                   if row["event"] == "scheduled"},
        "communication_delay": metrics["communication_delay"], "transferred_bytes": metrics["transferred_bytes"],
        "scheduling_decisions": decisions,
        "admission_attempts": metrics["admissions_accepted"] + metrics["admissions_rejected"],
        "admissions_accepted": metrics["admissions_accepted"], "rejected_admissions": metrics["admissions_rejected"],
        "rejection_reasons": metrics["rejection_reasons"], "observation_wait_time": metrics["observation_wait_time"],
        "scheduling_computation_seconds": decision_seconds,
        "mean_scheduling_decision_seconds": decision_seconds / decisions if decisions else None,
        "simulation_wall_clock_seconds": wall,
        "timing_note": "Policy time includes feature construction and tensor conversion, excludes env.step/reset; wall includes reset/steps, excludes hashing/loading/output.",
    }


def development_workloads():
    workloads, _ = load_corrected_workloads()
    selected = [
        next(row for row in workloads if row[1] == "synthetic" and row[3] == 10),
        next(row for row in workloads if row[1] == "montage_dev" and row[3] == 50),
    ]
    from Envs.workflow_extractor import _structure_stats
    return [({
        "family": row[1], "instance": "DEVELOPMENT_ONLY", "workload_id": row[0],
        "fingerprint": row[-1], "target_size": row[3],
        "dag_depth": _structure_stats({task.task_id: task for task in row[5]},
                                      [(dep.parent, dep.child) for dep in row[6]])[2],
    }, row[5], row[6]) for row in selected]


def run_evaluation(protocol_path, smoke=False, approved_sha256=None):
    if not smoke:
        require(approved_sha256 is not None and sha256_file(protocol_path) == approved_sha256,
                "Held-out execution requires the explicitly approved frozen protocol SHA-256")
        require(snapshot()["working_tree_clean"], "Held-out execution requires a clean committed tree")
    protocol, models, agents = load_protocol(protocol_path, include_heldout=not smoke)
    if smoke:
        workloads = development_workloads()
    else:
        manifest = read(ROOT / protocol["heldout_manifest"]["path"])
        verify_files(manifest["source_inputs"])
        require(manifest["matrix"] == matrix_cases(manifest["workloads"]), "Frozen matrix mismatch")
        require(manifest["primary_evaluations"] == protocol["primary_evaluations"] ==
                len(manifest["matrix"]) * len(POLICIES), "Frozen evaluation count mismatch")
        sources = {(row["family"], row["filename"]): row for row in read(ROOT / ACQUISITION)["datasets"]}
        workloads = []
        for row in manifest["workloads"]:
            extracted, _ = reconstruct(row, sources[(row["family"], row["instance"])])
            workloads.append((row, extracted.tasks, extracted.dependencies))
    guard = new_guard("phase10_heldout_smoke" if smoke else "phase10_heldout",
                      not smoke, {
                          "operation": "development_only_smoke" if smoke else "approved_heldout_evaluation",
                          "protocol": file_record(protocol_path), "approved_protocol_sha256": approved_sha256,
                      })
    guard.write_json(guard.output_root / "evaluation_metadata.json", {
        "protocol": protocol, "models": models, "pre_execution": guard.initial,
        "python": sys.version, "pytorch": str(torch.__version__), "platform": platform.platform(),
        "smoke_development_only": smoke,
    })
    model_by_seed = {row["seed"]: row for row in models["models"]}
    all_rows = []
    completed = []
    started = time.perf_counter()
    for workload, tasks, dependencies in workloads:
        guard.verify()
        verify_files([protocol["models"], *protocol["configuration_files"].values(),
                      *(model["checkpoint"] for model in models["models"])])
        if not smoke:
            verify_files([protocol["heldout_manifest"], protocol["dataset_audit"],
                          *manifest["source_inputs"]])
        for name, record in protocol["configuration_files"].items():
            nodes, _, _, links = load_config(ROOT / record["path"])
            for delay in DELAYS:
                for policy in POLICIES:
                    model = next((row for seed, row in model_by_seed.items()
                                  if policy == f"ppo_C_decay_seed_{seed}"), None)
                    try:
                        row = evaluate_case(
                            workload, tasks, dependencies, name, nodes, links, delay, policy,
                            agent=agents[model["seed"]] if model else None, model=model)
                    except (RuntimeError, ValueError, FloatingPointError) as error:
                        guard.write_json(guard.output_root / "campaign_failure.json", {
                            "workload_id": workload["workload_id"], "configuration": name,
                            "delay": delay, "policy": policy, "error_type": type(error).__name__,
                            "error": str(error), "completed_evaluations": len(all_rows),
                            "git_snapshot_at_failure": snapshot(),
                        })
                        raise
                    all_rows.append(row)
                    guard.write_json(guard.output_root / f"case_{len(all_rows):05d}.json", row)
        completed.append(workload["workload_id"])
        guard.record_state(completed, "running")
    for model in models["models"]:
        require(parameter_hash(agents[model["seed"]]) == model["parameter_sha256"],
                "Final frozen model identity mismatch")
        verify_files([model["checkpoint"]])
    if not smoke:
        verify_files(manifest["source_inputs"])
    expected = len(workloads) * len(CONFIGURATIONS) * len(DELAYS) * len(POLICIES)
    require(len(all_rows) == expected, "Incomplete evaluation matrix")
    guard.write_json(guard.output_root / "summary.json", {
        "development_only": smoke, "evaluations": len(all_rows),
        "completed": sum(row["completed"] for row in all_rows),
        "truncated": sum(row["truncated"] for row in all_rows),
        "failures": sum(row["failure_reason"] is not None for row in all_rows),
        "policy_computation_seconds": sum(row["scheduling_computation_seconds"] for row in all_rows),
        "simulation_wall_clock_seconds": sum(row["simulation_wall_clock_seconds"] for row in all_rows),
        "total_evaluation_wall_clock_seconds": time.perf_counter() - started,
        "model_parameters_unchanged": True, "final_git_snapshot": guard.verify(),
    })
    guard.record_state(completed, "completed")
    return guard.output_root


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-gate", action="store_true")
    mode.add_argument("--smoke-development", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--approved-protocol-sha256")
    parser.add_argument("--initial-state", type=Path)
    args = parser.parse_args(argv)
    if args.prepare_gate:
        require(args.protocol is None and args.approved_protocol_sha256 is None,
                "Gate preparation does not consume execution approval")
        result = prepare_gate(args.initial_state)
    else:
        require(args.initial_state is None, "--initial-state is only used during gate preparation")
        require(args.protocol is not None, "A frozen --protocol is required")
        require(args.execute or args.approved_protocol_sha256 is None,
                "Development smoke does not consume held-out execution approval")
        result = run_evaluation(
            args.protocol, smoke=args.smoke_development,
            approved_sha256=args.approved_protocol_sha256)
    print(result)


if __name__ == "__main__":
    main()
