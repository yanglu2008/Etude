"""Complete report 07 from local mirrors of the fixed model comparison runs."""
from pathlib import Path
import json

base = Path("outputs")
runs = {
    "v1": "step2b_rua_harness_hanging_mug", "v2": "step2b_v2_rua_harness_hanging_mug",
    "v3": "step2b_v3_cleanup_hanging_mug", "v4 deepseek-flash": "step2b_v4_deepseek_flash_hanging_mug",
    "v4 qwen-flash": "step2b_v4_qwen_flash_hanging_mug",
}

def read(path):
    return json.loads(path.read_text())

def per_case(root, row):
    path = root / row["episode_name"] / row["track"]
    traces = [path / "conversation_trace.json", *path.glob("attempt*/conversation_trace.json")]
    n = sum(t.get("finish_reason") == "length" for p in traces if p.is_file() for t in read(p)["turns"])
    return path, n

summaries = {version: (base / folder, read(base / folder / "rua_summary.json")) for version, folder in runs.items()}
lines = [
    "两个 v4 批次使用同一套冻结源码、Inspector v2 输出、预算和三路 Worker。模型按批次串行。墙钟包含远程模型响应及网关限流等待。",
    "",
    "| 版本 | 轨 1 | 轨 2 | 轨 1∶轨 2 | 黄金样本 | 平均截断次数 | 批次墙钟 s | Token 总消耗 |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
]
for version, (root, s) in summaries.items():
    rows = [r for r in s["results"] if not r.get("skipped")]
    assert len(rows) == 15
    count1, count2 = s["track1_passed"], s["track2_passed"]
    truncs = sum(per_case(root, r)[1] for r in rows)
    tokens = sum(r.get("total_tokens",{}).get("total",0) + ((r.get("attempt1_summary") or {}).get("total_tokens") or {}).get("total",0) for r in rows)
    wall = s.get("batch_wall_sec", s.get("batch_elapsed_sec", "历史汇总未存"))
    lines.append(f"| {version} | {count1}/8 | {count2}/7 | {count1}∶{count2} | {count1+count2} | {truncs/len(rows):.2f} | {wall} | {tokens:,} |")
lines += ["", "截断均值按 15 个可运行项统计，含同一项的灾前重试。Token 使用已归档的模型计数，纳入可用的首次重试统计。", ""]
for version in ("v4 deepseek-flash", "v4 qwen-flash"):
    root,s = summaries[version]
    lines += [f"### {version} 逐条结果","",
        "| Episode | 轨 | 门禁 | 净步数 | 显式/自动回滚 | Pass 2 模式 | 截断 | 本次墙钟 s | 预览或终止原因 |",
        "|---|---|---|---:|---:|---|---:|---:|---|",
    ]
    for row in s["results"]:
        path, truncs = per_case(root,row)
        preview=path/"rescue_preview.mp4"
        track="T1" if row["track"]=="causal_prevention" else "T2"
        gate="跳过" if row.get("skipped") else ("通过" if row["hard_gate_passed"] else "失败")
        end=f"[预览](../{preview})" if preview.exists() else row["termination_reason"]
        state=f'{int(bool(row.get("pass1_check_success")))}/{int(bool(row.get("pass2_check_success")))}'
        episode=row["episode_name"].split("_seed")[0].split("_")[-1]
        lines.append(f"| {episode} | {track} | {gate} ({state}) | {row.get('clean_steps',0)} | {row.get('explicit_rollbacks',0)}/{row.get('auto_plan_rollbacks',0)} | {row.get('pass2_replay_mode') or '—'} | {truncs} | {row.get('total_wall_sec',0):.1f} | {end} |")
    lines += ["", "门禁括号内依次为 Pass 1 和 Pass 2。v4 以新场景为主路径。逐条墙钟为最终尝试，含重试的批次墙钟见上表。", ""]
best=max(("v4 deepseek-flash","v4 qwen-flash"), key=lambda k:(summaries[k][1]["track1_passed"],summaries[k][1]["track2_passed"]))
best_root,s=summaries[best]
idx=read(best_root/"think_index.json")
assert idx["num_golden_samples"]==s["track1_passed"]+s["track2_passed"]
lines += [f"## {best} 的全部黄金样本","",f"[标注索引](../{best_root}/think_index.json)",""]
for e in idx["samples"]:
    lines.append(f"- **{e['episode_name']}** · {e['track']} · 第 {e['t_start']} 步  ")
    lines.append("  "+e["think_sentence"].replace("<think>","&lt;think&gt;").replace("</think>","&lt;/think&gt;"))
report=Path("Agent/07_step2b_v4_track2_fix_and_model_ablation_report.md")
prefix=report.read_text().split("## 双轨全量对照",1)[0]
report.write_text(prefix+"## 双轨全量对照\n\n"+"\n".join(lines)+"\n")
