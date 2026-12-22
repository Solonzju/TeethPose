"""Create the experiment plot and measured section of the presentation notes."""
import csv
import json
import os

import numpy as np

from prepare import ROOT

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "work" / "tmp" / "matplotlib"))
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def main():
    results = ROOT / "results"
    measured = json.loads((results / "test" / "metrics.json").read_text(encoding="utf-8"))
    mesh = json.loads((results / "demo" / "mesh_checks.json").read_text(encoding="utf-8"))
    with (results / "history.csv").open(encoding="utf-8") as stream:
        epochs = list(csv.DictReader(stream))
    with (results / "test" / "per_trial.csv").open(encoding="utf-8") as stream:
        trials = list(csv.DictReader(stream))
    with (results / "validation_comparison.csv").open(encoding="utf-8-sig") as stream:
        comparison = list(csv.DictReader(stream))

    figure = Figure(figsize=(11, 4.1), layout="constrained")
    FigureCanvasAgg(figure)
    convergence, distribution = figure.subplots(1, 2)
    x = [int(row["epoch"]) for row in epochs]
    for key, label in (("val_mean_deg", "Mean"), ("val_median_deg", "Median")):
        convergence.plot(x, [float(row[key]) for row in epochs], label=label)
    convergence.axvline(measured["checkpoint_epoch"], linestyle=":", color="#777", label="Best checkpoint")
    convergence.set(xlabel="Epoch", ylabel="Rotation error (deg)", title="Validation convergence")
    convergence.legend()
    for key, label in (("input_error_deg", "Rotated input"), ("corrected_error_deg", "Corrected")):
        values = np.sort([float(row[key]) for row in trials])
        distribution.step(values, 100 * np.arange(1, len(values) + 1) / len(values), where="post", label=label)
    distribution.set(xlim=(0, 180), ylim=(0, 101), xlabel="Rotation error (deg)",
                     ylabel="Trials at or below error (%)", title="Test error distribution")
    distribution.legend(loc="lower right")
    for axes in (convergence, distribution):
        axes.grid(alpha=.18)
    figure.savefig(results / "curves.png", dpi=160)

    lines = [
        "# 05 · 实验结果",
        "",
        "## 验证集对照",
        "",
        "三组均训练 75 轮。各组先在每模型 2 个固定验证旋转上选权重，随后用验证集全部 1440 个旋转比较。"
        "正式权重按全量验证集平均误差选定。",
        "",
        "| 模型配置 | 入选轮次 | 平均角误差 | 中位数 | ≤10° |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in comparison:
        lines.append(f"| {row['model']} | {row['epoch']} | {float(row['mean_deg']):.2f}° | "
                     f"{float(row['median_deg']):.2f}° | {float(row['within_10_pct']):.1f}% |")
    lines += [
        "",
        "## 独立测试",
        "",
        f"本次共训练 {len(epochs)} 轮，按验证集平均角误差选中第 {measured['checkpoint_epoch']} 轮权重。"
        f"独立测试覆盖 {measured['scans']} 个牙颌，每个 8 个固定旋转。",
        "",
        "| 集合 | 试次 | 平均角误差 | 中位数 | P95 | ≤5° | ≤10° | >90° |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = [("input_without_correction", "旋转输入"), ("overall", "网络摆正"),
              ("upper", "上颌"), ("lower", "下颌")]
    for key, name in labels:
        group = measured[key]
        lines.append(f"| {name} | {group['count']} | {group['mean_deg']:.2f}° | "
                     f"{group['median_deg']:.2f}° | {group['p95_deg']:.2f}° | "
                     f"{group['within_5_pct']:.1f}% | {group['within_10_pct']:.1f}% | {group['over_90_pct']:.1f}% |")
    lines += ["", "![验证集收敛与测试误差分布](../results/curves.png)", "",
              "## 完整网格演示", "",
              "| 扫描 | 旋转后误差 | 摆正后误差 | 三角面数 | 导出前最大边长变化（原始网格单位） |",
              "|---|---:|---:|---:|---:|"]
    for item in mesh:
        lines.append(f"| {item['scan_id']} | {item['before_deg']:.2f}° | {item['after_deg']:.2f}° | "
                     f"{item['triangle_count']} | {item['max_edge_length_change']:.2e} |")
    errors = sorted(trials, key=lambda row: float(row["corrected_error_deg"]), reverse=True)
    worst = errors[0]
    affected = len({row["scan_id"] for row in trials if float(row["corrected_error_deg"]) > 10})
    lines += [
        "",
        f"最大测试误差为 {float(worst['corrected_error_deg']):.2f}°（{worst['scan_id']}，旋转编号 {worst['trial']}）。"
        f"共有 {affected} 个测试模型至少一次误差超过 10°。同一模型的多个旋转共享几何形状。",
        "",
        "本实验衡量原始方向恢复。模型范围为同分布的牙颌网格，输出保留几何尺寸与三角面连接。"
        "镜像增强关闭，文件导出仅保留顶点与面。",
        "",
        "- [互动演示与 OBJ 文件的生成方法](../README.md#复现)",
        "- [完整统计](../results/test/metrics.json)",
        "- [验证集对照](../results/validation_comparison.csv)",
        "- [逐次测试记录](../results/test/per_trial.csv)",
        "- [训练历史](../results/history.csv)",
        "- 网格几何校验明细由演示脚本随本地示例生成（`mesh_checks.json`）。",
    ]
    (ROOT / "报告说明" / "05_实验结果.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
