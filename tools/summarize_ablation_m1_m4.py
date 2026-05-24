"""Summarize M1-M4 event-level ablation results."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


EXPERIMENTS = [
    ("M1", "m1_dynamic_roi_no_stability", "动态ROI无稳定+简单事件统计"),
    ("M2", "m2_dynamic_roi_stable_no_reconnect", "动态ROI稳定+无事件重连"),
    ("M3", "m3_dynamic_roi_stable_reconnect", "动态ROI稳定+事件重连"),
    ("M4", "m4_full_filters", "完整方法+伪目标过滤"),
]


def main() -> int:
    base = Path("docs/experiments")
    out_csv = base / "\u4e8b\u4ef6\u7ea7\u6d88\u878d\u5b9e\u9a8c\u7ed3\u679c_M1-M4.csv"
    out_xlsx = base / "\u4e8b\u4ef6\u7ea7\u6d88\u878d\u5b9e\u9a8c\u7ed3\u679c_M1-M4.xlsx"
    out_md = base / "\u4e8b\u4ef6\u7ea7\u6d88\u878d\u5b9e\u9a8c\u62a5\u544a_M1-M4.md"

    summary_rows = []
    group_rows = []
    video_rows = []
    missing_rows = []

    for exp_id, name, desc in EXPERIMENTS:
        eval_dir = base / f"eval_{name}"
        group_path = eval_dir / "group_summary.csv"
        video_path = eval_dir / "video_summary.csv"
        if not group_path.exists() or not video_path.exists():
            raise FileNotFoundError(f"Missing eval files for {name}")

        group_df = pd.read_csv(group_path, encoding="utf-8-sig")
        video_df = pd.read_csv(video_path, encoding="utf-8-sig")

        all_row = group_df[(group_df["group_type"] == "all") & (group_df["group_name"] == "all")].iloc[0].to_dict()
        normal_row = group_df[(group_df["group_type"] == "sample_level") & (group_df["group_name"] == "normal")].iloc[0].to_dict()
        hard_row = group_df[(group_df["group_type"] == "sample_level") & (group_df["group_name"] == "hard")].iloc[0].to_dict()

        summary_rows.append(
            {
                "experiment_id": exp_id,
                "experiment_name": name,
                "description": desc,
                "gt_count": int(all_row["gt_count"]),
                "pred_count": int(all_row["pred_count"]),
                "tp": int(all_row["tp"]),
                "fp": int(all_row["fp"]),
                "fn": int(all_row["fn"]),
                "precision": float(all_row["precision"]),
                "recall": float(all_row["recall"]),
                "f1": float(all_row["f1"]),
                "strict_tp": int(all_row["strict_tp"]),
                "strict_fp": int(all_row["strict_fp"]),
                "strict_fn": int(all_row["strict_fn"]),
                "strict_precision": float(all_row["strict_precision"]),
                "strict_recall": float(all_row["strict_recall"]),
                "strict_f1": float(all_row["strict_f1"]),
                "normal_f1": float(normal_row["f1"]),
                "hard_f1": float(hard_row["f1"]),
                "normal_strict_f1": float(normal_row["strict_f1"]),
                "hard_strict_f1": float(hard_row["strict_f1"]),
                "event_count_error": int(all_row["event_count_error"]),
            }
        )

        for _, group in group_df.iterrows():
            group_rows.append(
                {
                    "experiment_id": exp_id,
                    "experiment_name": name,
                    "description": desc,
                    **group.to_dict(),
                }
            )

        for _, video in video_df.iterrows():
            video_dict = video.to_dict()
            video_rows.append(
                {
                    "experiment_id": exp_id,
                    "experiment_name": name,
                    "description": desc,
                    **video_dict,
                }
            )
            if not str(video_dict.get("prediction_csv", "")).strip():
                missing_rows.append(
                    {
                        "experiment_id": exp_id,
                        "experiment_name": name,
                        "video_name": video_dict.get("video_name"),
                        "gt_count": video_dict.get("gt_count"),
                        "pred_count": video_dict.get("pred_count"),
                        "fn": video_dict.get("fn"),
                    }
                )

    summary_df = pd.DataFrame(summary_rows)
    group_df_all = pd.DataFrame(group_rows)
    video_df_all = pd.DataFrame(video_rows)
    missing_df = pd.DataFrame(missing_rows)

    summary_df["delta_f1_prev"] = summary_df["f1"].diff().round(4)
    summary_df["delta_precision_prev"] = summary_df["precision"].diff().round(4)
    summary_df["delta_recall_prev"] = summary_df["recall"].diff().round(4)
    summary_df["delta_fp_prev"] = summary_df["fp"].diff().fillna(0).astype(int)
    summary_df["delta_fn_prev"] = summary_df["fn"].diff().fillna(0).astype(int)
    summary_df["strict_delta_f1_prev"] = summary_df["strict_f1"].diff().round(4)

    summary_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        summary_df.to_excel(writer, index=False, sheet_name="overall_ablation")
        group_df_all.to_excel(writer, index=False, sheet_name="group_summary")
        video_df_all.to_excel(writer, index=False, sheet_name="video_summary")
        missing_df.to_excel(writer, index=False, sheet_name="missing_csv")

    lines = []
    lines.append("# 事件级消融实验报告（M1-M4）")
    lines.append("")
    lines.append("## 1. 总体对比")
    lines.append("")
    lines.append("| 实验 | 方法 | GT | Pred | TP | FP | FN | Precision | Recall | F1 | 严格F1 | 正常F1 | 困难F1 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, row in summary_df.iterrows():
        lines.append(
            f"| {row['experiment_id']} | {row['description']} | {int(row['gt_count'])} | {int(row['pred_count'])} | "
            f"{int(row['tp'])} | {int(row['fp'])} | {int(row['fn'])} | {row['precision']:.4f} | "
            f"{row['recall']:.4f} | {row['f1']:.4f} | {row['strict_f1']:.4f} | "
            f"{row['normal_f1']:.4f} | {row['hard_f1']:.4f} |"
        )

    lines.append("")
    lines.append("## 2. 相邻实验变化")
    lines.append("")
    lines.append("| 对比 | F1变化 | Precision变化 | Recall变化 | FP变化 | FN变化 | 严格F1变化 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for idx in range(1, len(summary_df)):
        prev = summary_df.iloc[idx - 1]
        cur = summary_df.iloc[idx]
        lines.append(
            f"| {prev['experiment_id']} -> {cur['experiment_id']} | {cur['delta_f1_prev']:+.4f} | "
            f"{cur['delta_precision_prev']:+.4f} | {cur['delta_recall_prev']:+.4f} | "
            f"{int(cur['delta_fp_prev']):+d} | {int(cur['delta_fn_prev']):+d} | {cur['strict_delta_f1_prev']:+.4f} |"
        )

    lines.append("")
    lines.append("## 3. 分组结果")
    groups = [
        ("sample_level", "normal"),
        ("sample_level", "hard"),
        ("difficulty_type", "normal"),
        ("difficulty_type", "night"),
        ("difficulty_type", "occlusion"),
        ("difficulty_type", "low_quality"),
        ("difficulty_type", "congestion_overlap"),
        ("difficulty_type", "mixed"),
    ]
    for group_type, group_name in groups:
        rows = group_df_all[(group_df_all["group_type"] == group_type) & (group_df_all["group_name"] == group_name)]
        if rows.empty:
            continue
        lines.append("")
        lines.append(f"### {group_type}: {group_name}")
        lines.append("")
        lines.append("| 实验 | GT | Pred | TP | FP | FN | Precision | Recall | F1 | 严格F1 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for _, row in rows.iterrows():
            lines.append(
                f"| {row['experiment_id']} | {int(row['gt_count'])} | {int(row['pred_count'])} | "
                f"{int(row['tp'])} | {int(row['fp'])} | {int(row['fn'])} | "
                f"{float(row['precision']):.4f} | {float(row['recall']):.4f} | "
                f"{float(row['f1']):.4f} | {float(row['strict_f1']):.4f} |"
            )

    lines.append("")
    lines.append("## 4. 无预测 CSV 的视频")
    lines.append("")
    if missing_df.empty:
        lines.append("无。")
    else:
        lines.append("| 实验 | 视频 | GT | Pred | FN |")
        lines.append("|---|---|---:|---:|---:|")
        for _, row in missing_df.iterrows():
            lines.append(
                f"| {row['experiment_id']} | {row['video_name']} | "
                f"{int(row['gt_count'])} | {int(row['pred_count'])} | {int(row['fn'])} |"
            )

    lines.append("")
    lines.append("## 5. 初步结论")
    lines.append("")
    lines.append("- M1 到 M2 主要观察 ROI 稳定和事件起止约束带来的变化。")
    lines.append("- M2 到 M3 主要观察事件重连带来的变化。")
    lines.append("- M3 到 M4 主要观察车辆白名单、边缘框过滤、重复框过滤和静态伪目标过滤对 FP 的抑制效果。")
    lines.append("- 若某组缺少预测 CSV，评估脚本按该视频预测事件数 0 处理。")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"wrote {out_csv}")
    print(f"wrote {out_xlsx}")
    print(f"wrote {out_md}")
    print(summary_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
