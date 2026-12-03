"""Phase 8, Task 11 -- one diagnostic plot from actual smoke-training data
(NOT a final scientific comparison figure)."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

log = json.loads(Path("results/ppo_smoke/training_log.json").read_text())
episodes = [e["episode"] for e in log]
rewards = [e["episode_reward"] for e in log]
policy_loss = [e["policy_loss"] for e in log]
value_loss = [e["value_loss"] for e in log]

fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
axes[0].plot(episodes, rewards, marker="o")
axes[0].set_ylabel("Episode reward\n(= -makespan)")
axes[0].set_title("PPO smoke training diagnostics (functional check only, not a scientific result)")
axes[1].plot(episodes, policy_loss, marker="o", color="tab:orange")
axes[1].set_ylabel("PPO policy loss")
axes[2].plot(episodes, value_loss, marker="o", color="tab:green")
axes[2].set_ylabel("Value loss")
axes[2].set_xlabel("Episode")
fig.tight_layout()

out_dir = Path("results/ppo_smoke")
fig.savefig(out_dir / "smoke_training_diagnostics.png", dpi=150)
fig.savefig(out_dir / "smoke_training_diagnostics.pdf")
print("saved diagnostic plot to", out_dir)
