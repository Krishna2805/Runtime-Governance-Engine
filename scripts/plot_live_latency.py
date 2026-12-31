"""Bar chart of the live runs: mean model-call time and mean governance decision time per scenario.

Run from the repository root:  python scripts/plot_live_latency.py [output.png]
Reads results/paper_eval_v2/summary_live.json and uses the same averaging as benchmark/v2_graphs.py.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import benchmark.v2_graphs as g  # noqa: E402

out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "_scratch" / "live_latency.png"
with open(ROOT / "results" / "paper_eval_v2" / "summary_live.json", encoding="utf-8") as f:
    metrics = g._extract_mode_metrics(json.load(f), "live")
ids = sorted(metrics)
llm = [metrics[i]["mean_llm_ms"] for i in ids]
gov = [metrics[i]["overall_gov_mean"] for i in ids]

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10})
fig, ax = plt.subplots(figsize=(3.2, 2.3), dpi=600)
w, gap = 0.36, 0.04  # bar width and half the space between the two bars of a scenario
bars = [ax.bar([k - w / 2 - gap for k in range(len(ids))], llm, w, label="Model call", color="#3b6fb6", edgecolor="black", linewidth=0.5),
        ax.bar([k + w / 2 + gap for k in range(len(ids))], gov, w, label="Governance decision", color="#e8a33d", edgecolor="black",
               linewidth=0.5, hatch="///")]
for group, form, shift in zip(bars, ("{:.0f}", "{:.2f}"), (0, 1.5)):  # shift keeps the short bars' labels off the tall bars
    for b in group:
        ax.annotate(form.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(shift, 1.5),
                    textcoords="offset points", ha="center", va="bottom", fontsize=10)
ax.set_yscale("log")
ax.set_ylim(0.02, 60000)
ax.set_ylabel("Mean time (ms, log scale)")
ax.set_xticks(range(len(ids)))
ax.set_xticklabels([f"S{i}" for i in ids])
ax.set_xlabel("Scenario")
ax.grid(axis="y", linewidth=0.4, alpha=0.5)
ax.set_axisbelow(True)
ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=10, handlelength=1.0, handletextpad=0.4, columnspacing=0.8, borderaxespad=0.2)
fig.tight_layout(pad=0.3)
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out)
print("model call, ms:", [round(v, 1) for v in llm])
print("governance decision, ms:", [round(v, 4) for v in gov])
print("wrote", out)
