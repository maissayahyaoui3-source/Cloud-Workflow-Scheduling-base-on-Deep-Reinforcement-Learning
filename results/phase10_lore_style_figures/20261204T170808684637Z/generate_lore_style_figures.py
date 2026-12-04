"""Generate Phase 10E figures from frozen records only; no scheduling or training."""

import argparse
import csv
import hashlib
import json
import math
import shutil
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parent
CID = "20261204T155317777695Z_9cc63d39"
TRAIN_ID = "campaign_20261204T130620149819Z_462faf24"
RAW = Path("results") / "phase10_heldout" / CID
REVIEWED = Path("results") / "phase10_heldout_analysis" / (CID + "_reviewed")
DEV = Path("results") / "phase10c_analysis" / TRAIN_ID
TRAIN = Path("results") / "phase10_ablations" / TRAIN_ID
GATE = Path("results") / "phase10_heldout_gate" / "20261204T153948128246Z_d7ea140a"
LORE_PDF = Path("descriptionFiles") / "Haosong Peng-Lore.pdf"
BASELINES = ["fcfs", "sjf", "independent_fcfs_min_finish",
             "independent_sjf_min_finish", "joint_min_finish", "random_feasible"]
PPOS = [f"ppo_C_decay_seed_{s}" for s in (1234, 2345, 3456)]
MEAN_PPO = "ppo_cross_seed_mean"
POLICIES = BASELINES + PPOS
REFERENCE = "independent_fcfs_min_finish"
TRACE_POLICIES = [REFERENCE, "joint_min_finish", "random_feasible"] + PPOS
SIZES = (10, 20, 26, 30, 40, 50)
CONFIG = {
    "version": "phase10e-v1",
    "reference_configuration": "C_constrained",
    "reference_delay_seconds": 5,
    "representative_rule": (
        "For montage/epigenomics prefer actual size 30; for 1000genome size 26. "
        "Within that family/size choose closest DAG depth to the median depth, "
        "then lexicographically smallest workload_id. Never use policy performance."
    ),
    "jitter_seed": 1005,
    "jitter_width": 0.16,
    "dpi": 320,
    "boxplot": "Q25/Q50/Q75, linear quantiles; whiskers at 1.5 IQR, all observations shown once",
    "pooled_weighting": "Equal weight per workflow/configuration/delay condition, not independent samples",
    "cross_seed_mean": "Arithmetic mean of three frozen seeds for each identical condition; not ensemble policy",
    "utilization": "Sum of demands of running tasks divided by sum of capacities in cluster/tier; half-open [start,finish)",
    "curve_horizon": "Each policy's own makespan; no extrapolation beyond completion",
    "reservation_utilization": "Unavailable: primary records omit admission/reservation timestamps",
    "observation_wait_time": "Unavailable: uninstrumented RL counter; never interpret raw zeros as measurements",
    "colors": dict(zip(POLICIES + [MEAN_PPO],
                       ["#0072B2", "#56B4E9", "#009E73", "#E69F00", "#D55E00",
                        "#777777", "#CC79A7", "#332288", "#882255", "#111111"])),
    "markers": dict(zip(POLICIES + [MEAN_PPO], ["o", "s", "^", "v", "D", "X", "o", "s", "^", "*"])),
}
LABELS = dict(zip(POLICIES + [MEAN_PPO],
                  ["FCFS", "SJF", "FCFS + MF", "SJF + MF", "Joint MF", "Random",
                   "PPO 1234", "PPO 2345", "PPO 3456", "PPO mean*"]))
LONG_LABELS = {**LABELS, REFERENCE: "Independent FCFS + Min-Finish",
               "independent_sjf_min_finish": "Independent SJF + Min-Finish",
               "joint_min_finish": "Joint Min-Finish", "random_feasible": "Random feasible",
               MEAN_PPO: "PPO descriptive cross-seed mean (not ensemble)"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def close(a, b):
    if not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-8):
        raise ValueError(f"Data mismatch: {a} versus {b}")


def condition(row):
    return row["workflow_fingerprint"], row["resource_configuration"], row["observation_delay"]


def grouped(rows, field):
    output = defaultdict(list)
    for row in rows:
        output[row[field]].append(row)
    return output


def descriptive_mean(rows):
    """Collapse seeds within a condition, without creating an ensemble policy."""
    output = []
    for key, subset in grouped([r for r in rows if r["policy"] in PPOS], "condition_key").items():
        if {r["policy"] for r in subset} != set(PPOS) or len(subset) != 3:
            raise ValueError(f"Incomplete cross-seed condition: {key}")
        output.append({**subset[0], "policy": MEAN_PPO,
                       "makespan": statistics.mean(r["makespan"] for r in subset),
                       "ppo_seed": None, "checkpoint_sha256": None, "source_record": None,
                       "source_records": ";".join(sorted(r.get("source_record", "") for r in subset))})
    return output


def normalized(rows, policy, reference):
    p = {condition(r): r["makespan"] for r in rows if r["policy"] == policy}
    b = {condition(r): r["makespan"] for r in rows if r["policy"] == reference}
    if p.keys() != b.keys() or not p:
        raise ValueError("Normalization requires identical nonempty paired conditions")
    keys = sorted(p)
    if any(b[k] <= 0 for k in keys):
        raise ValueError("Nonpositive normalization reference; ratio undefined")
    return statistics.mean(p.values()) / statistics.mean(b.values()), statistics.mean(p[k]/b[k] for k in keys)


def interval_curve(row, tasks, nodes, tier="cluster"):
    """Exact event intervals from actual running times, not reservation times."""
    specs = {n["node_id"]: n for n in nodes if tier == "cluster" or n["tier"] == tier}
    if not specs:
        raise ValueError(f"No nodes for tier {tier}")
    task_map = {t.task_id: t for t in tasks}
    if set(task_map) != set(row["placements"]) or set(task_map) != set(row["task_start_times"]) or set(task_map) != set(row["task_finish_times"]):
        raise ValueError("Incomplete task interval/placement evidence")
    events = defaultdict(lambda: [0.0, 0.0])
    horizon = row["makespan"]
    events[0.0]
    events[horizon]
    integrals = [0.0, 0.0]
    capacity = [sum(n["cpu_capacity"] for n in specs.values()),
                sum(n["memory_capacity"] for n in specs.values())]
    for tid, task in task_map.items():
        node = row["placements"][tid]
        start, finish = row["task_start_times"][tid], row["task_finish_times"][tid]
        if not 0 <= start <= finish <= horizon + 1e-8:
            raise ValueError("Invalid running interval")
        if node not in specs:
            continue
        for i, demand in enumerate((task.cpu, task.memory)):
            events[start][i] += demand
            events[finish][i] -= demand
            integrals[i] += demand*(finish-start)
    times = sorted(events)
    current = [0.0, 0.0]
    segments = []
    for left, right in zip(times, times[1:]):
        current = [v + delta for v, delta in zip(current, events[left])]
        for resource, value, cap in zip(("cpu", "memory"), current, capacity):
            if value < -1e-7 or value > cap + 1e-7:
                raise ValueError(f"Running {resource} exceeds {tier} capacity")
            segments.append({"tier": tier, "resource": resource, "start_seconds": left,
                             "end_seconds": right, "utilization_pct": max(0.0, value)/cap*100})
    averages = {}
    for index, resource in enumerate(("cpu", "memory")):
        selected = [s for s in segments if s["resource"] == resource]
        area = sum(s["utilization_pct"]*(s["end_seconds"]-s["start_seconds"]) for s in selected)
        avg = area/horizon
        close(avg, 100*integrals[index]/(capacity[index]*horizon))
        # Native counters integrate running demands: compare capacity-weighted, not node-mean.
        native = sum(row["native_node_utilization"][n][resource]*specs[n][resource+"_capacity"]
                     for n in specs)/capacity[index]*100
        close(avg, native)
        averages[resource] = avg
    return segments, averages


def select_representatives(workloads):
    selected = []
    for family, size in (("montage", 30), ("epigenomics", 30), ("1000genome", 26)):
        candidates = [r for r in workloads if r["family"] == family and r["actual_task_count"] == size]
        if not candidates:
            raise ValueError(f"No representative candidates for {family}/{size}")
        depth = statistics.median(r["dag_depth"] for r in candidates)
        row = min(candidates, key=lambda r: (abs(r["dag_depth"]-depth), r["workload_id"]))
        selected.append({**row, "selection_target_size": size, "candidate_count": len(candidates),
                         "median_candidate_depth": depth})
    return selected


class Publication:
    def __init__(self, root, output):
        self.root, self.output = root, output
        output.mkdir(parents=True, exist_ok=False)
        for name in ("figures", "tables", "figure_data"):
            (output/name).mkdir()
        self.inputs = {}
        self.catalog = []
        self.validations = []

    def input(self, relative):
        path = self.root/relative
        self.inputs[path.relative_to(self.root).as_posix()] = digest(path)
        return path

    def json(self, relative):
        return read(self.input(relative))

    def csv_input(self, relative):
        with self.input(relative).open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def dump(self, relative, value):
        with (self.output/relative).open("x", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, allow_nan=False, ensure_ascii=False)

    def csv(self, relative, rows):
        if not rows:
            raise ValueError(f"No figure data: {relative}")
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with (self.output/relative).open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fields)
            writer.writeheader()
            writer.writerows(rows)

    def save(self, fig, name, data, caption, result, calculation, hypothesis, limits):
        self.csv(Path("figure_data")/(name+".csv"), data)
        for ext in ("png", "pdf"):
            fig.savefig(self.output/"figures"/(name+"."+ext), dpi=CONFIG["dpi"], bbox_inches="tight")
        plt.close(fig)
        self.catalog.append({"figure": name, "caption_en": caption,
                             "explication_fr": {
                                 "representation": caption,
                                 "calcul": calculation, "resultat_observe": result,
                                 "hypothese_non_demontree": hypothesis, "limites": limits}})


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
        "axes.titlesize": 10, "legend.fontsize": 8, "figure.facecolor": "white",
        "axes.facecolor": "white", "axes.spines.right": False, "axes.spines.top": False,
        "axes.grid": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": CONFIG["dpi"],
    })


def audit(pub):
    seal = pub.json(REVIEWED/"delivery_sha256.json")
    for path, expected in seal.items():
        if digest(pub.root/path) != expected:
            raise ValueError(f"Authoritative analysis modified: {path}")
    manifest = pub.json(GATE/"heldout_evaluation_manifest.json")
    for item in manifest["source_inputs"]:
        if digest(pub.input(item["path"])) != item["sha256"]:
            raise ValueError(f"Frozen dataset/config input mismatch: {item['path']}")
    raw = []
    for path in sorted((pub.root/RAW).glob("case_*.json")):
        row = pub.json(path.relative_to(pub.root))
        row["condition_key"] = "|".join(map(str, condition(row)))
        row["source_record"] = path.relative_to(pub.root).as_posix()
        raw.append(row)
    expected = {(c["fingerprint"], c["configuration"], c["observation_delay"], p)
                for c in manifest["matrix"] for p in POLICIES}
    if len(raw) != 3078 or len(expected) != 3078 or {(*condition(r), r["policy"]) for r in raw} != expected:
        raise ValueError("Incomplete/unfair primary matrix")
    if not all(r["completed"] and not r["truncated"] for r in raw):
        raise ValueError("Unexpected incomplete case: explicit figure denominator handling required")
    reviewed = pub.csv_input(REVIEWED/"all_evaluations.csv")
    indexed = {(*condition(r), r["policy"]): r for r in raw}
    for row in reviewed:
        candidate = indexed[(row["workflow_fingerprint"], row["resource_configuration"],
                             int(row["observation_delay"]), row["policy"])]
        close(float(row["makespan"]), candidate["makespan"])
        if row["observation_wait_time"] != "":
            raise ValueError("Unavailable waiting counter must remain null in authoritative analysis")
    for row in pub.csv_input(REVIEWED/"policy_results.csv"):
        subset = [r["makespan"] for r in raw if r["policy"] == row["policy"]]
        close(statistics.mean(subset), float(row["makespan_mean"]))
    pub.validations.append("3078 raw records match frozen matrix and reviewed makespans; all paired policies complete")
    return raw, manifest


def distributions(pub, raw):
    means = descriptive_mean(raw)
    for pooled in (False, True):
        subset = raw if pooled else [r for r in raw if r["resource_configuration"] == CONFIG["reference_configuration"]
                                    and r["observation_delay"] == CONFIG["reference_delay_seconds"]]
        for compact in (True, False):
            methods = BASELINES+[MEAN_PPO] if compact else POLICIES
            subset_mean = means if pooled else [r for r in means if r["resource_configuration"] == CONFIG["reference_configuration"]
                                                and r["observation_delay"] == CONFIG["reference_delay_seconds"]]
            all_rows = [r for r in subset if r["policy"] in methods] + (subset_mean if compact else [])
            name = f"01_distribution_{'pooled' if pooled else 'fixed_C_delay5'}_{'compact' if compact else 'all9'}"
            fig, axes = plt.subplots(3, 2, figsize=(7.1, 10.1))
            plotted = []
            distribution_stats = []
            rng = np.random.default_rng(CONFIG["jitter_seed"])
            for panel, (ax, size) in enumerate(zip(axes.flat, SIZES)):
                data = [[r for r in all_rows if r["task_count"] == size and r["policy"] == p] for p in methods]
                identities = [{condition(r) for r in values} for values in data]
                if not all(s == identities[0] for s in identities):
                    raise ValueError("Distribution uses unmatched cases")
                box = ax.boxplot([[r["makespan"] for r in v] for v in data], widths=.53, showfliers=False,
                                 patch_artist=True, medianprops={"color": "black", "linewidth": 1.2})
                for i, (policy, values, patch) in enumerate(zip(methods, data, box["boxes"]), 1):
                    patch.set_facecolor(CONFIG["colors"][policy]); patch.set_alpha(.28)
                    for row, jitter in zip(sorted(values, key=lambda r: condition(r)), rng.uniform(-.16, .16, len(values))):
                        ax.scatter(i+jitter, row["makespan"], s=10 if not pooled else 5,
                                   alpha=.65 if not pooled else .35, color=CONFIG["colors"][policy],
                                   marker=CONFIG["markers"][policy], linewidths=0)
                        plotted.append({**{k: row[k] for k in ("workload_id", "workflow_fingerprint", "task_count",
                                                               "resource_configuration", "observation_delay", "policy", "makespan")},
                                        "plot_x": i+float(jitter), "source_record": row.get("source_record"),
                                        "mean_contributor_records": row.get("source_records"),
                                        "aggregation": "mean of three frozen seeds" if policy == MEAN_PPO else "original evaluation"})
                    ax.scatter(i, statistics.mean(r["makespan"] for r in values), marker="D", s=23,
                               color="white", edgecolor="black", linewidth=.7, zorder=5)
                    q25, median, q75 = np.quantile([r["makespan"] for r in values], [.25, .5, .75], method="linear")
                    distribution_stats.append({"task_count": size, "policy": policy, "n_conditions": len(values),
                                               "distinct_fingerprints": len({r["workflow_fingerprint"] for r in values}),
                                               "mean": statistics.mean(r["makespan"] for r in values),
                                               "median": float(median), "q25": float(q25), "q75": float(q75),
                                               "iqr": float(q75-q25)})
                n = len(data[0]); nwork = len({r["workflow_fingerprint"] for r in data[0]})
                ax.set_title(f"({chr(97+panel)}) N = {size}; n = {n}/method; {nwork} workflows", fontsize=8.5)
                ax.set_xticks(range(1, len(methods)+1), [LABELS[p] for p in methods], rotation=65, ha="right", fontsize=7)
                ax.set_ylabel("Makespan (s)"); ax.set_ylim(bottom=0); ax.grid(axis="y", alpha=.18)
            condition_text = ("Pooled A/B/C × delays 0/5/20 s; repeated conditions" if pooled else
                              "Fixed C_constrained; observation delay = 5 s")
            fig.suptitle("Held-out makespan distributions\n"+condition_text, fontsize=11)
            fig.legend(handles=[Line2D([], [], color="black", label="Median"),
                                Line2D([], [], marker="D", color="white", markeredgecolor="black", linestyle="", label="Mean"),
                                Line2D([], [], marker="o", color="grey", linestyle="", label="One observed condition")],
                       loc="lower center", ncol=3, bbox_to_anchor=(.5, .012), frameon=False)
            fig.tight_layout(rect=(0, .05, 1, .95))
            caption = (
                f"Held-out simulated makespan distributions by actual DAG size. {condition_text}. "
                "Data: original Phase 10D case records, with identical conditions for all methods. "
                "Boxes show Q25–Q75, horizontal lines medians, white diamonds arithmetic means, "
                "and whiskers the most extreme observations within 1.5 IQR; every actual observation is shown once "
                "with deterministic horizontal jitter, including outliers. Panel n is the number of observations "
                "per method; workflow counts denote distinct fingerprints, not independent source executions. "
                + ("PPO mean* is the per-condition arithmetic mean across all three frozen seeds, not an ensemble policy. "
                   if compact else "All three frozen PPO seeds are shown individually. ")
                + "There are nine original source executions; overlapping subgraphs and repeated conditions are dependent. "
                "No observations were manufactured. Different panels use separate zero-based y scales.")
            reference = [r for r in all_rows if r["policy"] == REFERENCE]
            ppo = subset_mean
            improvement = 100*(1-statistics.mean(r["makespan"] for r in ppo)/
                              statistics.mean(r["makespan"] for r in reference))
            pub.csv(Path("tables")/(name+"_summary.csv"), distribution_stats)
            pub.save(fig, name, plotted, caption,
                     f"Sur les conditions de cette figure, réduction agrégée du PPO cross-seed mean face à FCFS + MF : "
                     f"{improvement:.3f} %. Les distributions exposent aussi les cas défavorables, sans pooling de seeds en faux échantillons indépendants.",
                     "Boxplots et points calculés directement sur les mêmes fingerprints/configurations/délais ; moyenne PPO par condition seulement.",
                     "Les différences de priorisation et placement peuvent expliquer les écarts ; ce mécanisme n'est pas isolé causalement.",
                     "N réduit par taille ; chevauchement de subgraphs et répétitions non indépendantes ; tailles 26 uniquement 1000Genome.")
    pub.validations.append("All four distribution figures use identical method-condition sets; one scatter point per source condition")


def normalization_tables(pub, raw):
    rows = raw + descriptive_mean(raw)
    for ref, token in (("random_feasible", "random"), (REFERENCE, "fcfs_mf")):
        matrices = {}
        for estimator in ("ratio_of_means", "mean_of_ratios"):
            matrix, long = [], []
            for size in SIZES:
                subset = [r for r in rows if r["task_count"] == size]
                record = {"actual_task_count": size,
                          "paired_conditions": len({condition(r) for r in subset})}
                for policy in POLICIES+[MEAN_PPO]:
                    rom, mor = normalized(subset, policy, ref)
                    value = rom if estimator == "ratio_of_means" else mor
                    record[policy] = value
                    long.append({"size": size, "policy": policy, "reference": ref, "estimator": estimator,
                                 "normalized_makespan": value, "paired_conditions": record["paired_conditions"]})
                matrix.append(record)
            pub.csv(Path("tables")/f"normalized_{token}_{estimator}.csv", matrix)
            latex = [
                r"\begin{table}[htbp]", r"\centering", r"\scriptsize",
                r"\setlength{\tabcolsep}{2.0pt}", r"\begin{tabular}{r" + "r"*10 + "}",
                r"\hline", "N & " + " & ".join([LABELS[p].replace("*", r"$^{*}$") for p in POLICIES+[MEAN_PPO]])+r" \\",
                r"\hline",
            ]
            latex += [str(r["actual_task_count"])+" & "+" & ".join(f"{r[p]:.3f}" for p in POLICIES+[MEAN_PPO])+r" \\" for r in matrix]
            latex += [r"\hline", r"\end{tabular}",
                      r"\caption{Normalized held-out makespan; reference: "+LONG_LABELS[ref]+
                      "; estimator: "+estimator.replace("_", " ")+
                      r". Lower is better. All paired infrastructure/delay conditions are pooled. "
                      r"$^{*}$Descriptive per-condition PPO cross-seed mean, not an ensemble policy.}",
                      r"\end{table}"]
            (pub.output/"tables"/f"normalized_{token}_{estimator}.tex").write_text("\n".join(latex), encoding="utf-8")
            matrices[estimator] = (matrix, long)
        fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.6))
        all_data = []
        for panel, (estimator, (matrix, long)) in enumerate(matrices.items()):
            ax = axes[panel]; ax.axis("off")
            table = ax.table(cellText=[[str(r["actual_task_count"])]+[f"{r[p]:.3f}" for p in POLICIES+[MEAN_PPO]] for r in matrix],
                             colLabels=["N"]+[LABELS[p] for p in POLICIES+[MEAN_PPO]], loc="center",
                             cellLoc="center", colWidths=[.04]+[.096]*10)
            table.auto_set_font_size(False); table.set_fontsize(6.6); table.scale(1, 1.5)
            ax.set_title(f"({chr(97+panel)}) {estimator.replace('_', ' ').capitalize()}; lower is better", pad=10)
            for (i, j), cell in table.get_celld().items():
                cell.set_edgecolor("#bbbbbb"); cell.set_linewidth(.4)
                if i == 0: cell.set_facecolor("#eeeeee")
            all_data.extend(long)
        fig.suptitle(f"Normalized held-out makespan — reference: {LONG_LABELS[ref]}", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, .94))
        pub.save(fig, "02_normalized_"+token, all_data,
                 f"Normalized held-out makespan by actual task count, using {LONG_LABELS[ref]} as reference. "
                 "Data: Phase 10D original records; all A/B/C and 0/5/20 s conditions pooled and identically paired. "
                 "Panel (a) is mean(M_policy)/mean(M_reference); panel (b) is mean(M_policy,i/M_reference,i). "
                 "PPO mean* averages the three frozen seeds within each condition before normalization and is not an ensemble. "
                 "Values below one favor the displayed method. No uncertainty or independence of repeated conditions is implied.",
                 "La normalisation change le repère mais pas les makespans ; les deux estimateurs ne sont pas interchangeables.",
                 "Division des moyennes appariées ou moyenne des ratios individuels, publiées séparément en CSV/LaTeX.",
                 "Les écarts entre estimateurs reflètent des pondérations différentes des cas courts et longs, pas une nouvelle performance.",
                 "Pas de test de significance ; N=26 est un groupe de provenance particulier, non un point interpolé.")
    pub.validations.append("Four normalized tables verified on exact paired key sets; both ratio estimands explicitly separate")


def utilization(pub, raw, manifest):
    from rl.heldout_protocol import reconstruct, ACQUISITION
    from rl.phase10_validation import canonical_fingerprint
    selected = select_representatives(manifest["workloads"])
    pub.dump("selected_workflows.json", {"rule": CONFIG["representative_rule"],
                                         "configuration": CONFIG["reference_configuration"],
                                         "delay": CONFIG["reference_delay_seconds"], "workloads": selected})
    acquisition = pub.json(ACQUISITION)
    sources = {(r["family"], r["filename"]): r for r in acquisition["datasets"]}
    protocol = pub.json(GATE/"evaluation_protocol.json")
    config = pub.json(protocol["configuration_files"][CONFIG["reference_configuration"]]["path"])
    nodes = config["nodes"]
    all_segments, summaries, task_evidence = [], [], []
    for workload in selected:
        source = sources[(workload["family"], workload["instance"])]
        pub.input(source["local_path"]); pub.input(workload["manifest_path"])
        extracted, _ = reconstruct(workload, source)
        if canonical_fingerprint(extracted.tasks, extracted.dependencies) != workload["fingerprint"]:
            raise ValueError("Reconstructed resource-demand identity mismatch")
        records = [r for r in raw if r["workflow_fingerprint"] == workload["fingerprint"] and
                   r["resource_configuration"] == CONFIG["reference_configuration"] and
                   r["observation_delay"] == CONFIG["reference_delay_seconds"] and r["policy"] in TRACE_POLICIES]
        if len(records) != 6:
            raise ValueError("Unpaired utilization comparison")
        for row in records:
            for task in extracted.tasks:
                node = next(n for n in nodes if n["node_id"] == row["placements"][task.task_id])
                close(row["task_finish_times"][task.task_id]-row["task_start_times"][task.task_id], task.duration/node["speed"])
                task_evidence.append({"family": workload["family"], "workload_id": workload["workload_id"],
                                      "policy": row["policy"], "task_id": task.task_id,
                                      "cpu_demand": task.cpu, "memory_demand": task.memory, "node_id": node["node_id"],
                                      "start": row["task_start_times"][task.task_id], "finish": row["task_finish_times"][task.task_id],
                                      "reservation_time": None, "source_record": row["source_record"]})
            for tier in ("cluster", "edge", "cloud"):
                segments, avg = interval_curve(row, extracted.tasks, nodes, tier)
                metadata = {"family": workload["family"], "workload_id": workload["workload_id"],
                            "fingerprint": workload["fingerprint"], "task_count": len(extracted.tasks),
                            "policy": row["policy"], "makespan": row["makespan"],
                            "configuration": CONFIG["reference_configuration"], "observation_delay": 5,
                            "random_seed": row["random_policy_seed"], "source_record": row["source_record"]}
                all_segments.extend([{**metadata, **s} for s in segments])
                summaries.append({**metadata, "tier": tier,
                                  "cpu_time_weighted_pct": avg["cpu"], "memory_time_weighted_pct": avg["memory"]})
        for tiers, suffix in ((["cluster"], "cluster"), (["edge", "cloud"], "edge_cloud")):
            fig = plt.figure(figsize=(7.1, 7.7))
            grid = fig.add_gridspec(3, len(tiers), height_ratios=(1, 1, .7))
            axes = np.array([[fig.add_subplot(grid[r, c]) for c in range(len(tiers))] for r in range(2)])
            figure_rows = [r for r in all_segments if r["workload_id"] == workload["workload_id"] and r["tier"] in tiers]
            for col, tier in enumerate(tiers):
                for ri, resource in enumerate(("cpu", "memory")):
                    ax = axes[ri, col]
                    for pi, policy in enumerate(TRACE_POLICIES):
                        segments = [r for r in figure_rows if r["policy"] == policy and r["tier"] == tier and r["resource"] == resource]
                        summary = next(r for r in summaries if r["workload_id"] == workload["workload_id"] and r["policy"] == policy and r["tier"] == tier)
                        x = [r["start_seconds"] for r in segments]+[segments[-1]["end_seconds"]]
                        y = [r["utilization_pct"] for r in segments]+[0]
                        ax.step(x, y, where="post", linewidth=1.0, color=CONFIG["colors"][policy],
                                linestyle=["-", "--", ":", "-.", "--", "-"][pi],
                                marker=CONFIG["markers"][policy], markersize=2, markevery=max(1, len(x)//12),
                                label=LABELS[policy])
                    ax.set_ylim(0, 102); ax.set_xlim(left=0)
                    ax.set_ylabel(f"Active {resource.upper() if resource=='cpu' else 'memory'} (%)")
                    ax.set_xlabel("Simulation time (s)")
                    ax.set_title(f"({chr(97+ri*len(tiers)+col)}) {tier.capitalize()} {resource}")
                    ax.grid(alpha=.18)
            table_ax = fig.add_subplot(grid[2, :]); table_ax.axis("off")
            headers = ["Policy", "Makespan (s)"]+[f"{tier.title()} {resource} (%)" for tier in tiers for resource in ("CPU", "memory")]
            cells = []
            for policy in TRACE_POLICIES:
                stats = [next(r for r in summaries if r["workload_id"] == workload["workload_id"] and
                              r["policy"] == policy and r["tier"] == tier) for tier in tiers]
                cells.append([LABELS[policy], f"{stats[0]['makespan']:.2f}"]+
                             [f"{s[resource+'_time_weighted_pct']:.2f}" for s in stats for resource in ("cpu", "memory")])
            table = table_ax.table(cellText=cells, colLabels=headers, cellLoc="center", loc="center")
            table.auto_set_font_size(False); table.set_fontsize(7.5); table.scale(1, 1.35)
            for (r, c), cell in table.get_celld().items():
                cell.set_edgecolor("#bbbbbb"); cell.set_linewidth(.4)
                if r == 0: cell.set_facecolor("#eeeeee")
                elif c == 0: cell.get_text().set_color(CONFIG["colors"][TRACE_POLICIES[r-1]])
            table_ax.set_title("Time-weighted active utilization over each policy's own makespan", fontsize=9, y=1.08)
            fig.suptitle(f"{workload['family'].capitalize()}: N={workload['actual_task_count']}, C, delay=5 s", fontsize=11)
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .955), ncol=3, frameon=False, fontsize=8)
            fig.tight_layout(rect=(0, 0, 1, .90))
            pub.save(fig, f"03_utilization_{workload['family']}_{suffix}", figure_rows,
                     f"Event-driven active CPU and memory utilization for {workload['workload_id']} "
                     f"({workload['actual_task_count']} tasks), C_constrained, delay 5 s; "
                     f"{', '.join(tiers)} capacity-weighted aggregation. Data: original Phase 10D start/finish/placement records "
                     "and fingerprint-verified synthetic task demands, no policy replay. "
                     "U(t)=100 sum_running demand / sum of static node capacities, including idle nodes in the denominator. "
                     "Each curve ends at its own makespan T; the table gives T and exact time-weighted averages over [0,T]. "
                     "Tasks are active on [start,finish), not on pre-execution reservation intervals. "
                     "Selection uses median DAG depth proximity then identifier, never policy performance. "
                     "This single dependent case is illustrative, not an average or a causal explanation.",
                     "Makespans observés sur ce cas : "+ "; ".join(
                         f"{LABELS[p]} {next(r['makespan'] for r in summaries if r['workload_id']==workload['workload_id'] and r['policy']==p and r['tier']=='cluster'):.2f} s"
                         for p in TRACE_POLICIES)+
                     ". Les tableaux de chaque figure donnent les moyennes temporelles par ressource/tier, sans inférer une causalité depuis une seule courbe.",
                     "Somme des demandes des tâches en cours sur chaque intervalle événementiel, divisée par la capacité totale du cluster/tier ; intégration exacte.",
                     "Une occupation différente peut venir du parallélisme, placement ou temps d'attente ; la courbe ne départage pas causalement ces mécanismes.",
                     "Une seule extraction par famille ; resource demands synthétiques. Instants de réservation absents. Aucune courbe artificielle déduite d'un agrégat.")
    fig, axes = plt.subplots(3, 2, figsize=(7.1, 8))
    for ri, workload in enumerate(selected):
        for ci, resource in enumerate(("cpu", "memory")):
            ax = axes[ri, ci]
            segments = [s for s in all_segments if s["workload_id"] == workload["workload_id"] and
                        s["policy"] == "random_feasible" and s["tier"] == "cluster" and s["resource"] == resource]
            summary = next(r for r in summaries if r["workload_id"] == workload["workload_id"] and
                           r["policy"] == "random_feasible" and r["tier"] == "cluster")
            x = [s["start_seconds"] for s in segments]+[segments[-1]["end_seconds"]]
            y = [s["utilization_pct"] for s in segments]+[0]
            ax.step(x, y, where="post", color=CONFIG["colors"]["random_feasible"])
            ax.fill_between(x, y, step="post", alpha=.2, color=CONFIG["colors"]["random_feasible"])
            ax.axhline(summary[resource+"_time_weighted_pct"], color="black", linestyle="--", linewidth=.8)
            ax.set_ylim(0, 102); ax.set_xlim(left=0)
            ax.set_title(f"({chr(97+ri*2+ci)}) {workload['family']}, N={workload['actual_task_count']}\n"
                         f"T={summary['makespan']:.2f}s; avg={summary[resource+'_time_weighted_pct']:.2f}%", fontsize=9)
            ax.set_xlabel("Simulation time (s)"); ax.set_ylabel(f"Active {resource} (%)")
    fig.suptitle("Random feasible: original frozen per-case seeds; C, delay=5 s", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .95))
    pub.save(fig, "04_random_utilization", [s for s in all_segments if s["policy"] == "random_feasible" and s["tier"] == "cluster"],
             "Random feasible active cluster utilization for the same three representative workflows used in Figure 03. "
             "Original Phase 10D records and original frozen per-case random seeds, C_constrained and delay 5 s. "
             "Shaded event-step areas sum running demands over total cluster capacity. Dashed lines are exact own-makespan "
             "time-weighted averages, not aggregate Phase 10D active-node percentages. CPU and memory use separate capacities. "
             "The selected workflows and seeds are listed in selected_workflows.json and utilization_summary.csv. "
             "Random is not assumed to have lower utilization or worse makespan in every case.",
             "Random (CPU/memory time-weighted, makespan) : "+"; ".join(
                 f"{r['family']} {r['cpu_time_weighted_pct']:.2f}/{r['memory_time_weighted_pct']:.2f} %, {r['makespan']:.2f} s"
                 for r in summaries if r["policy"] == "random_feasible" and r["tier"] == "cluster")+
             ". Aucune hypothèse de moindre utilisation n'est imposée.",
             "Même reconstruction événementielle, mêmes workflows et conditions ; random seeds originales préservées.",
             "Le placement aléatoire peut concentrer ou disperser le travail ; une utilisation plus élevée ne garantit pas un meilleur makespan.",
             "Une seule réalisation random par condition, pas une distribution de seeds random ; pas de mesures matérielles.")
    pub.csv(Path("tables")/"utilization_summary.csv", summaries)
    pub.csv(Path("tables")/"running_task_evidence.csv", task_evidence)
    pub.dump("trace_availability_audit.json", {
        "actual_start_finish_placement": "available in all original records",
        "demands": "reconstructed from frozen source manifests, seed7; fingerprints and runtime/speed identities verified",
        "capacity": "frozen configuration capacities and tiers",
        "reservation_admission_timestamp": "not stored; reserved utilization unavailable",
        "observation_wait_time": CONFIG["observation_wait_time"], "diagnostic_replay_executed": False,
        "active_curves_sufficient_without_replay": True,
        "optional_future_replay": "Not required for active curves. To study reservations, request approval for only these 3 workflows x 6 policies = 18 diagnostic replays at C/delay5, original checkpoints/seeds, separate outputs; instrument scheduled-event admission times, never tune or overwrite primary records.",
    })
    pub.validations.append("All reconstructed event integrals equal independently summed demand-time and capacity-weighted native counters")


def ablations(pub):
    agents = pub.csv_input(DEV/"per_agent_results.csv")
    pub.json(DEV/"scientific_comparison.json")
    colors = {"A_control": "#777777", "B_mixed": "#E69F00", "C_decay": CONFIG["colors"][MEAN_PPO]}
    arms = list(colors); seeds = (1234, 2345, 3456)
    final = {}; curves = []; summary_data = []; differences = []
    reference_values = []
    for arm in arms:
        for seed in seeds:
            directories = list((pub.root/TRAIN/arm).glob(f"seed_{seed}_*"))
            if len(directories) != 1:
                raise ValueError("Ambiguous Phase10C run")
            directory = directories[0].relative_to(pub.root)
            log = pub.json(directory/"validation_log.json")
            baseline = pub.json(directory/"baseline_validation.json")
            reference = baseline[REFERENCE]["summary"]["mean_makespan_completed"]
            reference_values.append(reference)
            for checkpoint in log:
                if len(checkpoint["per_case"]) != 96 or not all(r["completed"] for r in checkpoint["per_case"]):
                    raise ValueError("Development validation denominator changed")
                close(statistics.mean(r["makespan"] for r in checkpoint["per_case"]), checkpoint["summary"]["mean_makespan_completed"])
                curves.append({"arm": arm, "seed": seed, "episode": checkpoint["after_episode"],
                               "mean_makespan": checkpoint["summary"]["mean_makespan_completed"]})
            final[(arm, seed)] = {(r["fingerprint"], r["delay"]): r for r in log[-1]["per_case"]}
            record = next(r for r in agents if r["arm"] == arm and int(r["seed"]) == seed)
            final_mean = log[-1]["summary"]["mean_makespan_completed"]
            best = min(r["summary"]["mean_makespan_completed"] for r in log)
            sustained = statistics.median(r["summary"]["mean_makespan_completed"] for r in log[-9:])
            close(final_mean, float(record["final_mean_makespan"]))
            close(best, float(record["best_mean_makespan"]))
            close(sustained, float(record["median_final_nine_mean_makespan"]))
            summary_data.append({"arm": arm, "seed": seed, "best": best, "final": final_mean,
                                 "best_to_final": final_mean-best, "sustained": sustained, "heuristic": reference})
    for r in reference_values:
        close(r, reference_values[0])
    for arm in ("B_mixed", "C_decay"):
        for seed in seeds:
            control, treated = final[("A_control", seed)], final[(arm, seed)]
            if control.keys() != treated.keys():
                raise ValueError("Unpaired ablation development cases")
            for fingerprint in sorted({k[0] for k in control}):
                keys = [k for k in control if k[0] == fingerprint]
                differences.append({"arm": arm, "seed": seed, "fingerprint": fingerprint,
                                    "conditions_averaged": len(keys),
                                    "delta_vs_control_seconds": statistics.mean(treated[k]["makespan"]-control[k]["makespan"] for k in keys)})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7))
    for seed, marker in zip(seeds, ("o", "s", "^")):
        y = [next(r["final"] for r in summary_data if r["arm"] == a and r["seed"] == seed) for a in arms]
        axes[0, 0].plot(range(3), y, marker=marker, label=f"Seed {seed}", linewidth=1,
                       color=CONFIG["colors"][f"ppo_C_decay_seed_{seed}"])
    axes[0, 0].axhline(reference_values[0], color="#009E73", linestyle="--", label="FCFS + MF")
    axes[0, 0].set_xticks(range(3), ["A control", "B mixed", "C decay"])
    axes[0, 0].set_title("(a) Paired final development means"); axes[0, 0].set_ylabel("Makespan (s)")
    axes[0, 0].legend(fontsize=7)
    data = [[r["delta_vs_control_seconds"] for r in differences if r["arm"] == arm and r["seed"] == seed]
            for arm in ("B_mixed", "C_decay") for seed in seeds]
    axes[0, 1].boxplot(data, tick_labels=[f"{arm[0]}-{s}" for arm in ("B_mixed", "C_decay") for s in seeds],
                      showfliers=False)
    rng = np.random.default_rng(CONFIG["jitter_seed"])
    for i, values in enumerate(data, 1):
        axes[0, 1].scatter(i+rng.uniform(-.15, .15, len(values)), values, s=5, alpha=.5, color="black")
    axes[0, 1].axhline(0, color="black", linewidth=.7, linestyle="--")
    axes[0, 1].tick_params(axis="x", rotation=60)
    axes[0, 1].set_title("(b) Per-workload Δ vs A (n=32/box)")
    axes[0, 1].set_ylabel("Δ makespan (s); negative favors intervention")
    for col, (metric, title) in enumerate((("best_to_final", "Best-to-final degradation"), ("sustained", "Sustained validation"))):
        ax = axes[1, col]
        for si, seed in enumerate(seeds):
            values = [next(r[metric] for r in summary_data if r["arm"] == a and r["seed"] == seed) for a in arms]
            ax.scatter(np.arange(3)+(si-1)*.16, values, marker=("o", "s", "^")[si], s=32, label=str(seed),
                       color=CONFIG["colors"][f"ppo_C_decay_seed_{seed}"])
        ax.set_xticks(range(3), ["A control", "B mixed", "C decay"])
        ax.set_title(f"({chr(99+col)}) {title}"); ax.set_ylabel("Seconds")
        if metric == "sustained":
            ax.axhline(reference_values[0], color="#009E73", linestyle="--")
        ax.legend(title="Seed", fontsize=7)
    for ax in axes.flat:
        if ax != axes[0, 1]: ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=.18)
    fig.suptitle("Controlled PPO ablations — development data only", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .96))
    combined = [{"record_type": "agent_summary", **r} for r in summary_data]+[{"record_type": "per_workload_difference", **r} for r in differences]
    pub.save(fig, "05_controlled_ablations", combined,
             "Phase 10C controlled PPO ablations on the corrected 32-workflow development grid, three delays and "
             "C_constrained (96 conditions per checkpoint), seeds 1234/2345/3456. A_control uses the original "
             "curriculum and constant learning rate; B_mixed changes the curriculum; C_decay changes learning-rate decay only. "
             "(a) Final episode-1000 means paired by training seed; (b) intervention-minus-A differences for each fingerprint "
             "after averaging its three delays, 32 points per seed/arm; (c) final-minus-best development mean; "
             "(d) median of the final nine checkpoint means (episodes 800–1000). Dashed green lines show the fixed "
             "FCFS + Min-Finish mean. These are not MCTS ablations and contain no held-out outcomes. "
             "B_mixed failed the predefined screening; C_decay passed development screening but its final mean "
             "does not beat the strongest heuristic.",
             "C_decay améliore le contrôle et satisfait les critères development ; B_mixed ne satisfait pas le seuil. "
             "C final moyen 76.539 s reste supérieur à FCFS + Min-Finish 74.285 s.",
             "Moyennes finales vérifiées contre les 96 cas ; différences appariées puis moyennées par fingerprint ; sustained = médiane des neuf validations finales.",
             "Le learning-rate decay est compatible avec une meilleure stabilité empirique, sans preuve de convergence ni mécanisme causal supplémentaire.",
             "Trois seeds, grille development réutilisée pour sélection ; aucun held-out dans cette figure ; pas d'architecture GCN/MCTS.")
    fig, axes = plt.subplots(3, 1, figsize=(7.1, 7.3), sharex=True, sharey=True)
    for index, (ax, arm) in enumerate(zip(axes, arms)):
        for seed, style_line in zip(seeds, ("-", "--", ":")):
            subset = [r for r in curves if r["arm"] == arm and r["seed"] == seed]
            color = CONFIG["colors"][f"ppo_C_decay_seed_{seed}"]
            ax.plot([r["episode"] for r in subset], [r["mean_makespan"] for r in subset],
                    color=color, linestyle=style_line, label=str(seed), linewidth=1)
        ax.axhline(reference_values[0], color="#009E73", linestyle="-.", label="FCFS + MF")
        ax.set_title(f"({chr(97+index)}) {arm}"); ax.set_ylim(bottom=0)
        ax.set_ylabel("Validation makespan (s)"); ax.legend(ncol=4, fontsize=7); ax.grid(alpha=.18)
    axes[-1].set_xlabel("Training episode"); fig.tight_layout()
    pub.save(fig, "06_learning_curves", curves,
             "Original Phase 10C development-validation curves, with no smoothing or retraining. Each point is "
             "the mean of the same 96 corrected validation conditions at episodes 25,50,...,1000; curves show all "
             "three seeds separately for A_control, B_mixed and C_decay. The heuristic reference is fixed. "
             "Repeated checkpoint evaluations are dependent; lower validation means do not establish convergence "
             "or guarantee held-out superiority.",
             "Les trajectoires development diffèrent entre seeds ; le gain de C_decay en validation ne garantit pas une supériorité held-out.",
             "Lecture des validation_log.json historiques ; chaque moyenne recalculée et vérifiée contre ses 96 cas, sans lissage.",
             "La décroissance du learning rate peut réduire certaines oscillations, hypothèse non démontrée par la seule figure.",
             "Évaluations répétées de la même grille development ; pas de convergence prouvée.")
    pub.csv(Path("tables")/"ablation_agent_summary.csv", summary_data)
    pub.validations.append("All 360 development checkpoint means and nine final/best/sustained summaries verified against original records")


def project_figures(pub, raw):
    conditions = raw + descriptive_mean(raw)
    methods = BASELINES+[MEAN_PPO]
    data = []
    fig, axes = plt.subplots(3, 1, figsize=(7.1, 8))
    for panel, (ax, field, title) in enumerate(zip(axes, ("resource_configuration", "observation_delay", "family"),
                                                 ("Infrastructure capacity", "Observation delay", "Workflow family"))):
        values = sorted({r[field] for r in raw})
        x = np.arange(len(values))
        for index, policy in enumerate(methods):
            y = []
            for value in values:
                subset = [r for r in conditions if r["policy"] == policy and r[field] == value]
                result = statistics.mean(r["makespan"] for r in subset)
                y.append(result)
                data.append({"panel": field, "group": value, "policy": policy, "mean_makespan": result,
                             "conditions": len(subset), "workflows": len({r["workflow_fingerprint"] for r in subset})})
            ax.bar(x+(index-3)*.11, y, .11, color=CONFIG["colors"][policy], label=LABELS[policy])
        labels = [str(v).replace("_", "\n") for v in values]
        ax.set_xticks(x, labels); ax.set_title(f"({chr(97+panel)}) {title}"); ax.set_ylabel("Mean makespan (s)")
        ax.grid(axis="y", alpha=.18)
        if field == "observation_delay": ax.set_xlabel("Delay (s)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, 0))
    fig.tight_layout(rect=(0, .06, 1, 1))
    pub.save(fig, "07_pressure_delay_family", data,
             "Held-out makespan sensitivity to (a) infrastructure capacity, (b) naturally pessimistic observation delay "
             "and (c) scientific workflow family. Original Phase 10D evaluations; each bar pools the other approved "
             "conditions with equal condition weights. PPO mean* is the descriptive mean of three frozen seeds per "
             "condition, not an ensemble. All methods use identical conditions within each panel/group. "
             "Family groups have different size/runtime compositions; bars are descriptive, not isolated causal family effects.",
             "PPO collectif reste défavorable à FCFS + MF ; le déficit agrégé est de 32.545/20.400/7.201 % en A/B/C et maximal sur 1000Genome.",
             "Moyennes des conditions appariées, puis trois seeds moyennées pour PPO ; aucune suppression de cas.",
             "La pression peut réduire la liberté de placement ; cela pourrait limiter certains mauvais choix, sans identification causale.",
             "Pooling de mesures répétées, composition variable entre familles ; pas d'incertitude IID.")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.8))
    project_data = []
    for index, policy in enumerate(POLICIES):
        subset = [r for r in raw if r["policy"] == policy]
        edge = statistics.mean(r["edge_tasks"]/r["task_count"] for r in subset)
        comm = statistics.mean(r["communication_delay"] for r in subset)
        payload = statistics.mean(r["transferred_bytes"]/1e6 for r in subset)
        axes[0].bar(index, edge*100, color=CONFIG["colors"][policy])
        axes[0].bar(index, (1-edge)*100, bottom=edge*100, facecolor="white", edgecolor=CONFIG["colors"][policy], hatch="//", linewidth=.5)
        axes[1].bar(index, comm, color=CONFIG["colors"][policy])
        axes[2].bar(index, payload, color=CONFIG["colors"][policy])
        project_data.append({"policy": policy, "mean_edge_pct": edge*100, "mean_cloud_pct": (1-edge)*100,
                             "mean_cumulative_communication_seconds": comm, "mean_transferred_MB": payload,
                             "conditions": len(subset)})
    for ax, title, ylabel in zip(axes, ("(a) Edge / Cloud placement", "(b) Cumulative communication", "(c) Transferred payload"),
                                ("Mean task fraction (%)", "Sum of dependency delays (s)", "MB (decimal)")):
        ax.set_xticks(range(9), [LABELS[p] for p in POLICIES], rotation=75, ha="right", fontsize=6)
        ax.set_title(title, fontsize=8); ax.set_ylabel(ylabel); ax.grid(axis="y", alpha=.18)
    axes[0].set_ylim(0, 100)
    axes[0].text(.04, .94, "Solid: Edge\nHatched: Cloud", transform=axes[0].transAxes, va="top", fontsize=7)
    fig.tight_layout()
    pub.save(fig, "08_placement_communication", project_data,
             "Placement and communication on all 342 held-out conditions per policy. (a) Mean per-case Edge task "
             "fraction, with Cloud as its complement (not a pooled task-count ratio); (b) mean per-case sum of simulated "
             "dependency transfer delays; (c) mean per-case transferred payload in decimal MB. All three PPO seeds are "
             "shown. Communication sums are not critical-path durations, network congestion measurements or real "
             "Kubernetes traffic. Original Phase 10D records, no new execution.",
             "PPO moyen transfère 52.821 MB contre 47.472 MB pour FCFS + MF, avec davantage de placement Edge ; pas de gain global de communication.",
             "Fractions Edge calculées par cas puis moyennées ; sommes de dépendances déjà enregistrées, moyennées entre conditions.",
             "Un placement plus réparti peut multiplier les transferts, mais les graphes et décisions individuels sont nécessaires pour expliquer chaque cas.",
             "Demandes et réseau simulés ; cumul de délais non équivalent au temps critique ; pas de congestion mesurée.")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.7))
    timings = []
    for i, policy in enumerate(POLICIES):
        subset = [r for r in raw if r["policy"] == policy]
        ms = sum(r["scheduling_computation_seconds"] for r in subset)/sum(r["scheduling_decisions"] for r in subset)*1000
        wall = statistics.mean(r["simulation_wall_clock_seconds"] for r in subset)*1000
        axes[0].bar(i, ms, color=CONFIG["colors"][policy]); axes[1].bar(i, wall, color=CONFIG["colors"][policy])
        timings.append({"policy": policy, "policy_ms_per_decision": ms, "simulation_wall_ms_per_case": wall,
                        "decision_count": sum(r["scheduling_decisions"] for r in subset), "conditions": len(subset)})
    for ax, title, ylabel in zip(axes, ("(a) Scheduling computation", "(b) Simulation wall-clock time"),
                                ("ms per decision (log scale)", "ms per case (log scale)")):
        ax.set_yscale("log"); ax.set_xticks(range(9), [LABELS[p] for p in POLICIES], rotation=65, ha="right", fontsize=7)
        ax.set_title(title); ax.set_ylabel(ylabel); ax.grid(axis="y", alpha=.18)
    fig.tight_layout()
    pub.save(fig, "09_computation_overhead", timings,
             "Measured software overhead in the single Phase 10D campaign on a shared CPU. (a) Total measured policy "
             "computation divided by total decisions; (b) arithmetic mean of per-case simulation wall time. "
             "Logarithmic axes are explicitly marked. Policy time includes feature construction and tensor conversion "
             "but excludes environment reset/step; simulation wall time includes reset/step but excludes checkpoint "
             "loading, hashes and output I/O. These real times are distinct from simulated makespan. "
             "All 342 cases per policy; fixed method order, no dedicated hardware timing replication.",
             "PPO moyen 0.8413 ms/décision contre 0.0153 ms pour FCFS + MF, soit environ 55 fois plus.",
             "Ratio des sommes temps/décisions, et moyenne wall-clock par cas ; pas de confusion avec makespan.",
             "Feature engineering et inférence neurale expliquent plausiblement une part du surcoût, sans profilage causal séparé.",
             "CPU partagé et ordre fixe ; pas de benchmark Kubernetes, GPU, énergie ou coût réel.")
    lookup = {(*condition(r), r["policy"]): r for r in raw}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.6), sharey=True)
    paired_data = []
    for ax, policy in zip(axes, PPOS):
        data = []
        for family in ("montage", "epigenomics", "1000genome"):
            values = []
            for row in raw:
                if row["policy"] != policy or row["family"] != family:
                    continue
                base = lookup[(*condition(row), REFERENCE)]["makespan"]
                value = 100*(1-row["makespan"]/base)
                values.append(value)
                paired_data.append({"policy": policy, "family": family, "fingerprint": row["workflow_fingerprint"],
                                    "configuration": row["resource_configuration"], "delay": row["observation_delay"],
                                    "relative_reduction_pct": value})
            data.append(values)
        box = ax.boxplot(data, tick_labels=["Montage", "Epigen.", "1000Gen."], showfliers=False, patch_artist=True)
        for patch in box["boxes"]: patch.set_facecolor(CONFIG["colors"][policy]); patch.set_alpha(.35)
        rng = np.random.default_rng(CONFIG["jitter_seed"])
        for i, values in enumerate(data, 1):
            ax.scatter(i+rng.uniform(-.15, .15, len(values)), values, s=4, alpha=.25, color=CONFIG["colors"][policy])
        ax.axhline(0, color="black", linestyle="--", linewidth=.8)
        ax.tick_params(axis="x", rotation=30); ax.set_title(LABELS[policy]); ax.grid(axis="y", alpha=.18)
    axes[0].set_ylabel("Paired reduction vs FCFS + MF (%)")
    fig.tight_layout()
    pub.save(fig, "10_heldout_paired_improvements", paired_data,
             "Paired held-out relative makespan reductions versus the predefined Independent FCFS + Min-Finish reference, "
             "shown for every frozen PPO seed and workflow family. Each point is 100(1−M_PPO,i/M_ref,i) for the same "
             "fingerprint, infrastructure and delay; positive favors PPO. Original Phase 10D records, 342 conditions "
             "per seed. Boxes show median and IQR with 1.5-IQR whiskers; all original points are shown with deterministic "
             "jitter, without manufacturing independent samples. Overlapping subgraphs and repeated conditions are dependent.",
             "237 comparaisons favorables, 228 égales et 561 défavorables face à la référence sur 1026 seed-conditions ; déficit marqué sur 1000Genome.",
             "Ratio apparié par condition, pas ratio des moyennes ; toutes les trois seeds et tous les outcomes retenus.",
             "Le décalage entre training synthétique et certains scientific workflows est une hypothèse, non une cause établie par ces distributions.",
             "Trois source instances/famille et trois seeds ; aucune inference IID ni significance revendiquée.")
    pub.validations.append("All project-specific figure bars/ratios directly recomputed from original condition records")


def documentation(pub, raw):
    lines = [
        "# Phase 10E — Lore-inspired visualization: supervisor guide", "",
        "## Audit de la source Lore", "",
        "Référence vérifiée : Haosong Peng, Chuge Wu, Yufeng Zhan et Yuanqing Xia, "
        "*Lore: a learning-based approach for workflow scheduling in clouds*, RACS 2022, pp. 47–52, "
        "DOI https://doi.org/10.1145/3538641.3561487.", "",
        "**PDF original fourni par l'utilisateur et inspecté** : `descriptionFiles\\Haosong Peng-Lore.pdf`, "
        "six pages. Section 4.1 et Table 1 p. 50 ; Figures 5–7 et Section 4.2/4.3 p. 51 ; Figure 8 p. 52. "
        "Le texte et les images des figures ont été examinés ; seules des descriptions méthodologiques "
        "sont utilisées, aucune valeur ni image de Lore n'est réutilisée comme résultat du projet. "
        "Le qualificatif Lore-inspired concerne la présentation et l'interprétation, pas l'identité des protocoles "
        "ni une comparaison numérique inter-articles. Le PDF fourni est hashé parmi les inputs.", "",
        "Sources bibliographiques consultées :", "",
        "- https://api.crossref.org/works?query.bibliographic=Lore%20Haosong%20Peng%202022&rows=3",
        "- https://api.openalex.org/works/https://doi.org/10.1145/3538641.3561487",
        "- https://api.semanticscholar.org/graph/v1/paper/DOI:10.1145/3538641.3561487?fields=title,openAccessPdf,url", "",
        "## Correspondance vérifiée avec Section 4 de Lore", "",
        "| Lore inspecté | Mesure / axes | Raw data requis | Adaptation produite | Différences de protocole |",
        "|---|---|---|---|---|",
        "| Figure 5, p.51 | Distributions makespan : cinq panels N=10/20/30/40/50 ; X=méthodes et positions/indices des points dans chaque région, Y=makespan(s). Boxplots, points, ligne rouge de moyenne | Makespans de 1000 DAGs par taille ; chaque point de Lore moyenne 10 mêmes workflows | 01 : quatre figures fixed/pooled, compact/all9 ; six tailles réelles incluant 26, points individuels et diamant de moyenne | Nos effectifs 9/9/3/6/6/5 par taille ne sont pas artificiellement multipliés ni regroupés par dix ; neuf sources scientifiques, pas 1000 DAGs synthétiques par taille |",
        "| Figure 6, p.51 | Aires CPU et memory : X=Time(s), Y=usage(%), PPO vs Lore sur le même N=30 ; lignes de moyennes | Série temporelle d'occupation de chaque ressource et makespan | 03 : step curves exactes cluster et Edge/Cloud, trois représentants et six policies | Running-only et capacity-weighted explicites ; modèles task-node PPO figés, pas Lore/GCN/MCTS ; courbes événementielles plutôt qu'interpolation visuelle |",
        "| Figure 7, p.51 | Aires CPU/memory de Random : X=Time(s), Y=usage(%), moyennes horizontales ; même exemple N=30 dans le contexte de 4.2 | Intervalles Random et condition identique | 04 : Random sur exactement les mêmes représentants, C/delay5, original per-case seed | Une réalisation random par condition ; pas d'hypothèse imposée de moindre utilisation |",
        "| Figure 8, p.52 | Deux régions MCTS avec/sans guide DRL ; X=DAG Index, Y=Makespan(s), cercles indexés, boxplots et moyennes ; 100 workflows identiques et budget MCTS identique | Makespans appariés par workflow avec/sans composant | 05 : trois interventions A/B/C, final apparié par seed, différences par fingerprint, dégradation et sustained ; 06 : learning curves | Curriculum/LR ablations development-only ; pas d'ablation MCTS ni nouvelle architecture |",
        "| Table 1, p.50 | Lignes=tailles 10/20/30/40/50 ; colonnes=Lore/AC/PPO/Tetris/SJF/Random ; normalized makespans, Random=1 | Makespans appariés policy/Random | 02 : Random reference et FCFS+MF, six tailles réelles, trois seeds et moyenne descriptive | Le texte dit average normalized makespan mais ne précise pas sans ambiguïté ratio des moyennes ou moyenne des ratios : nous publions les deux séparément |", "",
        "### Protocole Lore versus notre protocole", "",
        "Lore génère les DAGs synthétiques avec nombre de tâches, longueur, max out-degree, shape et regularity "
        "(Section 3.1), et attribue aléatoirement runtimes et demandes CPU/memory (3.2). "
        "Section 4.1 utilise 1000 DAGs par taille et regroupe dix workflows par point. Ses comparateurs sont "
        "Lore, AC, PPO, Tetris, SJF et Random. Le modèle expose des ressources de cluster agrégées "
        "(2.1) et des choix de tâches ; notre action est directement task-node, sur nodes Edge/Cloud de vitesses "
        "et capacités différentes, avec communication explicite et observations retardées. "
        "Notre held-out utilise recorded runtimes/file payloads mais synthetic CPU/memory, trois frozen training seeds "
        "et neuf source executions. Nous ne transférons ni les classements ni les conclusions favorables de Lore. "
        "L'article illustre des aires et moyennes d'utilisation ; il ne spécifie pas assez précisément dans 4.2 "
        "le calcul de la pondération temporelle pour supposer une équivalence avec notre intégration exacte. "
        "La forme publiée de ses courbes n'autorise pas à inventer des mesures intermédiaires dans nos traces.", "",
        "## Disponibilité des données et limites sémantiques", "",
        "Les 3 078 cases held-out restent inchangés. Tous sont complets. Les courbes reposent sur "
        "task_start_times, task_finish_times, placements, demandes récupérées des manifests figés et capacités "
        "de C_constrained. Les fingerprints, runtimes/speed et intégrales resource-time sont vérifiés. "
        "Aucun env.reset(), sim.run(), entraînement ou checkpoint inference n'est exécuté par ce script.", "",
        "Les instants d'admission/réservation ne sont pas sauvegardés ; les courbes de **reserved utilization** "
        "sont indisponibles. Le début d'exécution n'est pas assimilé à l'instant de réservation. "
        "Les active curves sont suffisantes sans diagnostic replay. Un éventuel protocole optionnel de "
        "18 replays figés est décrit dans trace_availability_audit.json, mais n'a pas été lancé.", "",
        "`observation_wait_time` reste unavailable : les zéros bruts du chemin RL ne sont pas des mesures "
        "d'absence d'attente. Ils ne sont jamais tracés ni interprétés ici.", "",
        "## Conditions et pondération", "",
        "Comparaison fixed : **C_constrained, delay 5 s**, tous les fingerprints disponibles pour chaque taille. "
        "Comparaison pooled : A/B/C × 0/5/20 s ; une observation par condition réelle et par méthode. "
        "Effectifs fixed par taille : 9/9/3/6/6/5 ; pooled : 81/81/27/54/54/45. "
        "Ces points ne sont pas des scientific executions indépendantes. Les subgraphs se recouvrent ; "
        "neuf sources principales et seulement trois par famille.", "",
        "PPO mean = (M_1234,i + M_2345,i + M_3456,i)/3 dans chaque condition i, "
        "**descriptive cross-seed average, not ensemble policy**. Les figures supplémentaires exposent les trois seeds.", "",
        "Normalisation 1 : R_ratio = mean(M_policy)/mean(M_reference). "
        "Normalisation 2 : R_case = mean(M_policy,i/M_reference,i). Lower is better. "
        "Les méthodes utilisent les mêmes clés (fingerprint, infrastructure, delay). "
        "Le ratio des moyennes n'est pas la moyenne des ratios. Chaque CSV/LaTeX identifie son estimateur.", "",
        "Utilisation active : U_resource(t)=100×sum(demand des tâches running)/sum(capacités), "
        "avec intervalles [start,finish), idle nodes inclus. Moyenne temporelle = intégrale U(t)dt / makespan "
        "propre à chaque policy. Ce n'est pas la moyenne non pondérée des active nodes utilisée par une "
        "autre métrique Phase 10D. Pas de prolongement d'une policy après son makespan.", "",
        "Sélection représentative : N=30 Montage et Epigenomics, N=26 1000Genome ; "
        "plus proche profondeur médiane de la famille/taille, puis workload_id lexicographique. "
        "Règle sans makespan PPO ; publiée dans plotting_configuration.json et selected_workflows.json.", "",
        "## Résultat global à préserver", "",
        "PPO collectif : **106.560 s**, FCFS + Min-Finish : **91.412 s**. "
        "Aggregate reduction −16.571 %, mean case reduction −16.799 %. "
        "Les trois PPO battent Random en moyenne mais aucune seed ne bat la référence fixe en moyenne globale. "
        "C_decay final development 76.539 s reste au-dessus de la meilleure heuristic 74.285 s. "
        "B_mixed échoue au screening approuvé. Aucun résultat négatif caché.", "",
        "## Guide français par figure", "",
    ]
    captions = ["# English scientific captions", ""]
    for record in pub.catalog:
        explanation = record["explication_fr"]
        lines += [f"### {record['figure']}", "",
                  "**1. Représentation :** " + {
                      "01": "Distributions de makespan par taille réelle ; boxplots, médianes, moyennes et points réels.",
                      "02": "Tableaux de makespan normalisé selon deux estimateurs appariés.",
                      "03": "Utilisation CPU/memory active au cours du temps pour un workflow sélectionné sans performance.",
                      "04": "Utilisation active de Random sur les mêmes workloads et conditions.",
                      "05": "Comparaison contrôlée des interventions PPO sur development uniquement.",
                      "06": "Learning curves development par arm et seed.",
                      "07": "Makespan selon infrastructure, délai et famille.",
                      "08": "Placement Edge/Cloud et coûts cumulés de communication.",
                      "09": "Temps réel de calcul du scheduler et de simulation.",
                      "10": "Réductions relatives appariées held-out, toutes seeds et familles.",
                  }[record["figure"][:2]], "",
                  "**2. Calcul :** "+explanation["calcul"], "",
                  "**3. Résultat observé :** "+explanation["resultat_observe"], "",
                  "**4. Pourquoi ? Hypothèse, non preuve :** "+explanation["hypothese_non_demontree"], "",
                  "**5. Limites :** "+explanation["limites"], ""]
        captions += [f"## {record['figure']}", "", record["caption_en"], ""]
    lines += [
        "## Reproduction et contrôle", "",
        "Depuis la racine du dépôt (un nouveau dossier timestampé est créé à chaque exécution) :", "",
        "```powershell",         "python -B generate_lore_style_figures.py",
        "python -B generate_lore_style_figures.py --verify-output " + str(pub.output.relative_to(pub.root)),
        "python -B -m unittest discover -s tests -p test_lore_figures.py", "```", "",
        "Tous les CSV source des figures sont dans figure_data ; les quatre tables normalisées CSV/LaTeX dans tables. "
        "Input/output SHA-256, versions, règle de sélection, palettes, jitter et commandes sont enregistrés. "
        "Le script refuse un dossier existant. Les artifacts historiques ne sont jamais réécrits.", "",
        "**Assessment : PASS pour la visualisation demandée et l'analyse du PDF fourni**, sous les contrôles de validation. "
        "Les reserved utilization curves restent indisponibles, sans bloquer les courbes actives demandées. "
        "Les courbes actives ne nécessitent aucune collecte supplémentaire. "
        "Simulation scientifique uniquement, pas de déploiement Kubernetes réel, pas de preuve de convergence ni "
        "statistical significance. Aucune rédaction/modification de Chapter 4, aucun commit/push.", "",
    ]
    (pub.output/"SUPERVISOR_GUIDE_FR.md").write_text("\n".join(lines), encoding="utf-8")
    (pub.output/"CAPTIONS_EN.md").write_text("\n".join(captions), encoding="utf-8")
    pub.dump("figure_catalog.json", pub.catalog)


def verify_output(directory, root=ROOT):
    """Independently recompute published numerical values without rendering or replay."""
    directory = Path(directory).resolve()
    for relative, expected in read(directory/"delivery_sha256.json").items():
        if digest(directory/relative) != expected:
            raise ValueError(f"Delivery changed: {relative}")
    for relative, expected in read(directory/"input_sha256.json").items():
        if digest(root/relative) != expected:
            raise ValueError(f"Source input changed: {relative}")
    for relative, expected in read(directory/"historical_result_sha256.json").items():
        if digest(root/relative) != expected:
            raise ValueError(f"Historical result changed: {relative}")

    def csv_rows(path):
        with Path(path).open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    raw = [read(p) for p in sorted((root/RAW).glob("case_*.json"))]
    keyed = {(*condition(r), r["policy"]): r for r in raw}

    def source_value(record, policy=None):
        case = (record["workflow_fingerprint"], record["resource_configuration"], int(record["observation_delay"]))
        policy = policy or record["policy"]
        return (statistics.mean(keyed[(*case, p)]["makespan"] for p in PPOS) if policy == MEAN_PPO
                else keyed[(*case, policy)]["makespan"])

    point_count = 0
    for path in (directory/"figure_data").glob("01_*.csv"):
        rows = csv_rows(path); identities = set()
        for row in rows:
            identity = (row["workflow_fingerprint"], row["resource_configuration"], row["observation_delay"], row["policy"])
            if identity in identities:
                raise ValueError("Duplicated scatter observation")
            identities.add(identity)
            close(float(row["makespan"]), source_value(row))
            point_count += 1
        compact = "compact" in path.name
        expected = 342 if "pooled" in path.name else 38
        if len(rows) != expected*(7 if compact else 9):
            raise ValueError("Scatter denominator mismatch")
        for summary in csv_rows(directory/"tables"/(path.stem+"_summary.csv")):
            values = [float(r["makespan"]) for r in rows if r["policy"] == summary["policy"] and r["task_count"] == summary["task_count"]]
            close(statistics.mean(values), float(summary["mean"]))
            for name, value in zip(("q25", "median", "q75"), np.quantile(values, [.25, .5, .75], method="linear")):
                close(value, float(summary[name]))
    ratio_count = 0
    for path in (directory/"tables").glob("normalized_*.csv"):
        ref = "random_feasible" if "normalized_random_" in path.name else REFERENCE
        for row in csv_rows(path):
            subset = [r for r in raw if r["task_count"] == int(row["actual_task_count"])]
            reference = [r for r in subset if r["policy"] == ref]
            for policy in POLICIES+[MEAN_PPO]:
                values = [source_value(r, policy) for r in reference]
                baseline = [r["makespan"] for r in reference]
                ratio = (statistics.mean(p/b for p, b in zip(values, baseline)) if "mean_of_ratios" in path.name
                         else statistics.mean(values)/statistics.mean(baseline))
                close(ratio, float(row[policy])); ratio_count += 1
    demands = csv_rows(directory/"tables"/"running_task_evidence.csv")
    configs = read(root/"configs"/"edge_cloud_pegasus_c_constrained.json")
    node_specs = {r["node_id"]: r for r in configs["nodes"]}
    summaries = csv_rows(directory/"tables"/"utilization_summary.csv")
    selected = read(directory/"selected_workflows.json")["workloads"]
    for row in demands:
        source = read(root/row["source_record"])
        close(float(row["start"]), source["task_start_times"][row["task_id"]])
        close(float(row["finish"]), source["task_finish_times"][row["task_id"]])
        if row["node_id"] != source["placements"][row["task_id"]] or row["reservation_time"] != "":
            raise ValueError("Running/reservation evidence mismatch")
    interval_count = 0
    for path in list((directory/"figure_data").glob("03_*.csv")) + list((directory/"figure_data").glob("04_*.csv")):
        for row in csv_rows(path):
            tier, resource = row["tier"], row["resource"]
            midpoint = (float(row["start_seconds"])+float(row["end_seconds"]))/2
            actual = [r for r in demands if r["workload_id"] == row["workload_id"] and r["policy"] == row["policy"]
                      and (tier == "cluster" or node_specs[r["node_id"]]["tier"] == tier)
                      and float(r["start"]) <= midpoint < float(r["finish"])]
            capacity = sum(n[resource+"_capacity"] for n in node_specs.values() if tier == "cluster" or n["tier"] == tier)
            close(float(row["utilization_pct"]), 100*sum(float(r[resource+"_demand"]) for r in actual)/capacity)
            interval_count += 1
    for row in summaries:
        relevant = [r for r in demands if r["workload_id"] == row["workload_id"] and r["policy"] == row["policy"]
                    and (row["tier"] == "cluster" or node_specs[r["node_id"]]["tier"] == row["tier"])]
        for resource in ("cpu", "memory"):
            capacity = sum(n[resource+"_capacity"] for n in node_specs.values() if row["tier"] == "cluster" or n["tier"] == row["tier"])
            integral = sum(float(r[resource+"_demand"])*(float(r["finish"])-float(r["start"])) for r in relevant)
            close(float(row[resource+"_time_weighted_pct"]), 100*integral/capacity/float(row["makespan"]))
    expected_representatives = select_representatives(read(root/GATE/"heldout_evaluation_manifest.json")["workloads"])
    if [r["workload_id"] for r in selected] != [r["workload_id"] for r in expected_representatives]:
        raise ValueError("Representative rule changed")
    learning = csv_rows(directory/"figure_data"/"06_learning_curves.csv")
    ablation_rows = csv_rows(directory/"figure_data"/"05_controlled_ablations.csv")
    for arm in ("A_control", "B_mixed", "C_decay"):
        for seed in (1234, 2345, 3456):
            log = read(next((root/TRAIN/arm).glob(f"seed_{seed}_*/validation_log.json")))
            for checkpoint in log:
                record = next(r for r in learning if r["arm"] == arm and int(r["seed"]) == seed and int(r["episode"]) == checkpoint["after_episode"])
                close(float(record["mean_makespan"]), statistics.mean(c["makespan"] for c in checkpoint["per_case"]))
            summary = next(r for r in ablation_rows if r["record_type"] == "agent_summary" and r["arm"] == arm and int(r["seed"]) == seed)
            values = [statistics.mean(c["makespan"] for c in point["per_case"]) for point in log]
            for field, value in (("final", values[-1]), ("best", min(values)), ("best_to_final", values[-1]-min(values)),
                                 ("sustained", statistics.median(values[-9:]))):
                close(float(summary[field]), value)
    final_logs = {}
    for arm in ("A_control", "B_mixed", "C_decay"):
        for seed in (1234, 2345, 3456):
            final_logs[(arm, seed)] = read(next((root/TRAIN/arm).glob(f"seed_{seed}_*/validation_log.json")))[-1]["per_case"]
    for row in ablation_rows:
        if row["record_type"] != "per_workload_difference":
            continue
        treatment = {r["delay"]: r["makespan"] for r in final_logs[(row["arm"], int(row["seed"]))]
                     if r["fingerprint"] == row["fingerprint"]}
        control = {r["delay"]: r["makespan"] for r in final_logs[("A_control", int(row["seed"]))]
                   if r["fingerprint"] == row["fingerprint"]}
        if treatment.keys() != control.keys() or len(treatment) != 3:
            raise ValueError("Unpaired ablation per-workload differences")
        close(float(row["delta_vs_control_seconds"]), statistics.mean(treatment[d]-control[d] for d in control))
    for row in csv_rows(directory/"figure_data"/"07_pressure_delay_family.csv"):
        pool = [r for r in raw if str(r[row["panel"]]) == row["group"] and
                (r["policy"] in PPOS if row["policy"] == MEAN_PPO else r["policy"] == row["policy"])]
        close(float(row["mean_makespan"]), statistics.mean(r["makespan"] for r in pool))
    for row in csv_rows(directory/"figure_data"/"08_placement_communication.csv"):
        pool = [r for r in raw if r["policy"] == row["policy"]]
        close(float(row["mean_edge_pct"]), 100*statistics.mean(r["edge_tasks"]/r["task_count"] for r in pool))
        close(float(row["mean_cumulative_communication_seconds"]), statistics.mean(r["communication_delay"] for r in pool))
        close(float(row["mean_transferred_MB"]), statistics.mean(r["transferred_bytes"]/1e6 for r in pool))
    for row in csv_rows(directory/"figure_data"/"09_computation_overhead.csv"):
        pool = [r for r in raw if r["policy"] == row["policy"]]
        close(float(row["policy_ms_per_decision"]), 1000*sum(r["scheduling_computation_seconds"] for r in pool)/sum(r["scheduling_decisions"] for r in pool))
        close(float(row["simulation_wall_ms_per_case"]), 1000*statistics.mean(r["simulation_wall_clock_seconds"] for r in pool))
    for row in csv_rows(directory/"figure_data"/"10_heldout_paired_improvements.csv"):
        case = (row["fingerprint"], row["configuration"], int(row["delay"]))
        close(float(row["relative_reduction_pct"]), 100*(1-keyed[(*case, row["policy"])]["makespan"]/keyed[(*case, REFERENCE)]["makespan"]))
    return {"assessment": "PASS", "scatter_points_verified": point_count, "normalized_cells_verified": ratio_count,
            "event_interval_values_independently_verified": interval_count, "representatives": [r["workload_id"] for r in selected],
            "development_learning_points_verified": len(learning), "all_hashes_verified": True,
            "no_policy_replay": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, help="New directory only; default is timestamped under results\\phase10_lore_style_figures")
    mode.add_argument("--verify-output", type=Path, help="Read-only independent numerical and hash verification")
    args = parser.parse_args(argv)
    if args.verify_output:
        print(json.dumps(verify_output(args.verify_output), indent=2))
        return
    identifier = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = (args.output or ROOT/"results"/"phase10_lore_style_figures"/identifier).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    # Protect every historical result byte, including already-staged user outputs.
    historical = {p.relative_to(ROOT).as_posix(): digest(p) for p in (ROOT/"results").rglob("*") if p.is_file()}
    git_status = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT).decode()
    style()
    pub = Publication(ROOT, output)
    pub.input(Path(__file__).relative_to(ROOT))
    pub.input(LORE_PDF)
    for path in ("rl/heldout_protocol.py", "Envs/workflow_extractor.py", "Envs/wfcommons_importer.py"):
        if (ROOT/path).exists():
            pub.input(path)
    pub.dump("plotting_configuration.json", CONFIG)
    raw, manifest = audit(pub)
    distributions(pub, raw)
    normalization_tables(pub, raw)
    utilization(pub, raw, manifest)
    ablations(pub)
    project_figures(pub, raw)
    documentation(pub, raw)
    shutil.copyfile(__file__, output/"generate_lore_style_figures.py")
    for name, value in historical.items():
        if digest(ROOT/name) != value:
            raise ValueError(f"Historical result modified: {name}")
    for name, value in pub.inputs.items():
        if digest(ROOT/name) != value:
            raise ValueError(f"Input changed during visualization: {name}")
    from PIL import Image
    for image_path in (output/"figures").glob("*.png"):
        with Image.open(image_path) as image:
            if min(image.info["dpi"]) < 300:
                raise ValueError("Insufficient PNG resolution")
            image.verify()
    for pdf_path in (output/"figures").glob("*.pdf"):
        if b"/Subtype /Image" in pdf_path.read_bytes():
            raise ValueError(f"Raster content in required vector PDF: {pdf_path}")
    pub.dump("input_sha256.json", pub.inputs)
    pub.dump("historical_result_sha256.json", historical)
    pub.dump("validation.json", {
        "assessment": "PASS actual-data visualization and original Lore inspection; reservation curves explicitly unavailable",
        "verified_checks": pub.validations, "figures": len(pub.catalog),
        "png_300dpi_or_higher": True, "pdf_vector_no_embedded_images": True,
        "historical_result_files_unchanged": len(historical),
        "all_input_hashes_unchanged": True, "no_training_or_scheduling_replay": True,
        "raw_case_count": len(raw), "unique_workflows": len(manifest["workloads"]),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip(),
        "initial_git_status_porcelain": git_status,
        "software": {"python": sys.version, "numpy": np.__version__, "matplotlib": matplotlib.__version__},
        "limitations": ["Lore does not unambiguously specify ratio-of-means versus mean-of-ratios normalization",
                        "Reservation timestamps unavailable; no reserved-resource curves",
                        "observation_wait_time unavailable, raw zeros never interpreted as measurements",
                        "Dependent subgraphs/conditions; no IID inference or statistical significance claims"],
    })
    pub.dump("reproduction_commands.json", {
        "executed": subprocess.list2cmdline([sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:]]),
        "fresh_default": "python -B generate_lore_style_figures.py",
        "verify_output": "python -B generate_lore_style_figures.py --verify-output " + str(output.relative_to(ROOT)),
        "explicit_new_directory": "python -B generate_lore_style_figures.py --output results\\phase10_lore_style_figures\\NEW_UNIQUE_RUN",
        "tests": "python -B -m unittest discover -s tests -p test_lore_figures.py",
    })
    pub.dump("delivery_sha256.json", {p.relative_to(output).as_posix(): digest(p)
                                     for p in sorted(output.rglob("*")) if p.is_file()})
    print(json.dumps({"output": str(output), "figures": len(pub.catalog),
                      "historical_files_preserved": len(historical), "assessment": "PASS; see explicit limitations in validation.json"}, indent=2))


if __name__ == "__main__":
    main()
