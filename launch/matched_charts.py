"""Render the matched RTX comparisons from the checked-in timing samples."""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
COLORS = {"native": "#75a1ff", "vllm": "#e3a26c"}
LABELS = {"native": "Native Inkling", "vllm": "vLLM + DSpark"}
BACKGROUND = "#0b0c10"
TEXT = "#f2f4fa"


def percentile(samples):
    return sorted(samples)[math.ceil(0.95 * len(samples)) - 1]


def render(name, title, subtitle, panels, note):
    with plt.rc_context({
        "figure.facecolor": BACKGROUND, "axes.facecolor": BACKGROUND,
        "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT,
        "ytick.color": TEXT, "font.family": "DejaVu Sans", "font.size": 11,
        "svg.hashsalt": name,
    }):
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.1))
        fig.subplots_adjust(left=0.08, right=0.97, bottom=0.21, top=0.69, wspace=0.30)
        fig.text(0.075, 0.94, title, color=TEXT, fontsize=22, weight="bold")
        fig.text(0.075, 0.87, subtitle, color="#aeb7c7")
        fig.legend([Patch(color=COLORS[k]) for k in COLORS], LABELS.values(), loc="upper left",
                   bbox_to_anchor=(0.065, 0.84), frameon=False, ncols=2, labelcolor=TEXT)
        for ax, (heading, labels, values, unit, precision) in zip(axes, panels):
            ax.set_title(heading, color=TEXT, loc="left", pad=10, fontsize=13, weight="bold")
            ax.set_xticks(range(len(labels)), labels)
            ax.set_ylabel(unit)
            ax.set_ylim(0, max(max(group) for group in values.values()) * 1.18)
            ax.spines[:].set_visible(False)
            ax.grid(axis="y", color="#2a3040", linewidth=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
            for offset, backend in zip((-0.18, 0.18), COLORS):
                bars = ax.bar([i + offset for i in range(len(labels))], values[backend],
                              color=COLORS[backend], width=0.33)
                ax.bar_label(bars, fmt=f"%.{precision}f", padding=4, color=TEXT, fontsize=10)
        fig.text(0.075, 0.07, note, color="#aeb7c7", fontsize=9)
        for suffix in ("png", "svg"):
            metadata = {"Date": None} if suffix == "svg" else {}
            path = ROOT / "charts" / f"{name}.{suffix}"
            fig.savefig(path, dpi=200, metadata=metadata)
            if suffix == "svg":
                path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
        plt.close(fig)


def render_matched():
    data = json.loads((ROOT / "rtx_matched_results.json").read_text())
    batch = data["batch_one"]["results"]
    workloads = ("ring_boundary", "retrieval_2k_early", "retrieval_4k_late")
    render(
        "02_vs_vllm", "The same GPU, the same prompts",
        "Inkling 2 Mini on one RTX PRO 6000 Blackwell Server Edition",
        (
            ("First-token latency", ("1K", "2K", "4K"),
             {key: [row["workloads"][w]["ttft_ms"] for w in workloads] for key, row in batch.items()}, "ms", 0),
            ("Decode throughput", ("Seven workloads",),
             {key: [row["decode_tps"]] for key, row in batch.items()}, "tokens/s", 1),
        ),
        "Batch one, greedy decoding, three timing pairs per workload. Both engines passed 12/12 regressions.",
    )
    cache = data["cached_turns"]
    rows = cache["results"]
    labels = [f"{row['prefix_tokens'] // 1000}K" for row in rows]

    def cached(metric):
        return {key: [percentile(row[key][metric]) for row in rows] for key in COLORS}

    render(
        "07_cached_tool_turns", "Cached tool turns under concurrency",
        f"{cache['concurrency']} sessions on one RTX PRO 6000, with all declared prefix tokens reused",
        (
            ("First token, p95", labels, cached("first_token_ms"), "ms", 0),
            ("Full response, p95", labels, cached("turn_ms"), "ms", 0),
        ),
        f"{cache['output_tokens']} output tokens per turn, 21 steady samples per engine and context. Both passed 21/21 retrieval checks.",
    )


if __name__ == "__main__":
    render_matched()
