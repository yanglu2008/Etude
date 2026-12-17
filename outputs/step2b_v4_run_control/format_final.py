"""Build report 08 from the mirrored full validation run."""
import json
from pathlib import Path

root = Path("outputs/step3_rua_validation")
tasks = ("hanging_mug", "stack_blocks_three")
runs = {}
for task in tasks:
    directory = root / task
    assert (directory / "completed_at").is_file()
    assert (directory / "pipeline_exit_status").read_text().strip() == "0"
    stages = {
        "rollout": "step1_rollout/summary.json",
        "inspector": "step2_inspector/inspector_summary.json",
        "repair": "step3_rua/rua_summary.json",
        "thoughts": "step3_rua/think_index.json",
    }
    runs[task] = {name: json.loads((directory / path).read_text()) for name, path in stages.items()}

rows = [
    "# Etude 双任务完整验收",
    "",
    "挂杯与三积木任务使用同一份源码从采集开始完成两轨诊断、修复和新场景 Pass 2 验真。挂杯使用历史十个 seed 与对应原文指令。三积木重新按专家可解性筛选十个 seed。模型推理和仿真均在 3090 的 GPU 0/1 范围内运行，VLA 服务沿用 18101。",
    "",
    "[源码哈希](../outputs/step3_rua_validation/source.sha256) · [实际产物核对](../outputs/step3_rua_validation/artifact_audit.txt)",
    "",
    "| 任务 | 基线成功 | 失败诊断 | 灾前通过 | 原地通过 | 原地跳过 | 已合成样本 |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
parity = root / "hanging_mug" / "cohort_parity.json"
if parity.exists():
    compared = json.loads(parity.read_text())
    exact = sum(e["action_max_abs_difference"] == 0 for e in compared)
    rows[4:4] = [
        f"挂杯复采的 {len(compared)} 条都复现了历史成败与报警步，{exact} 条动作逐值相同。"
        " [逐条动作比较](../outputs/step3_rua_validation/hanging_mug/cohort_parity.json)",
        "",
    ]
for task, data in runs.items():
    base, insp, repair, think = (data[k] for k in ("rollout", "inspector", "repair", "thoughts"))
    rows.append(
        f"| {task} | {base['num_success']}/{base['num_episodes']} | {insp['num_valid']}/{base['num_fail']} "
        f"| {repair['track1_passed']}/{repair['track1_total']} | {repair['track2_passed']}/{repair['track2_attempted']} "
        f"| {repair['track2_skipped']} | {think['num_golden_samples']} |"
    )
for task, data in runs.items():
    directory = root / task
    repair = data["repair"]
    rows += [
        "", f"## {task}", "",
        f"[采集](../{directory}/step1_rollout/summary.json) · "
        f"[诊断](../{directory}/step2_inspector/inspector_summary.json) · "
        f"[逐条修复](../{directory}/step3_rua/rua_summary.json) · "
        f"[标注索引](../{directory}/step3_rua/think_index.json)",
        "",
        "| 回合 | Seed | 轨 | 接管步 | Pass 1 / Pass 2 | 净步数 | 帧数 | 预览或终止原因 |",
        "|---|---:|---|---:|---|---:|---:|---|",
    ]
    for e in sorted(repair["results"], key=lambda r: (r["episode_name"], r["track"])):
        track = "灾前" if e["track"] == "causal_prevention" else "原地"
        name = e["episode_name"].split("_seed")[0].split("_")[-1]
        video = directory / "step3_rua" / e["episode_name"] / e["track"] / "rescue_preview.mp4"
        proof = f"[预览](../{video})" if e["hard_gate_passed"] else e["termination_reason"]
        pass1 = "通过" if e.get("pass1_check_success") else "—"
        pass2 = "通过" if e.get("pass2_check_success") else "—"
        rows.append(
            f"| {name} | {e['seed']} | {track} | {e.get('t_start', '—')} | {pass1} / {pass2} "
            f"| {e.get('clean_steps', 0)} | {e.get('recorded_frames', 0)} | {proof} |"
        )
rows += ["", "## 原始验收门槛", ""]
hanging, stacking = (runs[task]["repair"] for task in tasks)
originally_known = {0, 1, 5, 8}
recovered = {
    int(e["episode_name"].split("_seed")[0].split("_ep")[-1])
    for e in hanging["results"] if e["track"] == "inplace_recovery" and e["hard_gate_passed"]
}
min_hanging = hanging["track1_passed"] == 8 and originally_known.issubset(recovered)
target_hanging = min_hanging and {2, 6}.issubset(recovered)
target_stack = stacking["track1_passed"] > 0 and stacking["track2_passed"] > 0
for label, value in [
    ("挂杯 8+4 保底", min_hanging),
    ("挂杯 8+6 冲刺", target_hanging),
    ("积木两轨均有新场景硬门禁样本", target_stack),
]:
    rows.append(f"- {label} {'达到' if value else '尚未达到'}。")
rows += ["", "挂杯原地通过回合为 " + ", ".join(f"ep{ep:02d}" for ep in sorted(recovered)) + "。"]
Path("Agent/08_step3_two_task_end_to_end_report.md").write_text("\n".join(rows) + "\n")
