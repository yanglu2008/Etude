# Etude 本轮运行记录

## 全量对照

- 3090 上的比较脚本为 outputs/step2b_v4_run_control/run_models.sh，监控 PID 791343。读取结果前确认脚本或进程仍活跃，并检查两个目录的 batch_exit_status、think_exit_status、rua_summary.json 和 think_index.json。
- 按 qwen-flash、deepseek-flash 顺序运行，每批 15 项，两个模型共用同一版源码和三个 worker。18101 始终保留。冻结源码及哈希已复制到本地当前目录。
- Qwen 已完成原地轨，1/7 通过。已观察到 ep02:T1 通过，灾前轨其余结果继续在跑。报告 07 已写诊断、实现、接口和物理冒烟，最终对照表待两个完整批次结束。
- 对照后的源码有本地改动供最终重跑。当前 Git HEAD 仍为 4a7682b。新增源码文件已登记为 intent-to-add。

## 双任务准备和验真

- stack_blocks_three 候选数据已采集 10 条，5 成功、5 失败，两轨 Inspector 5/5 结构校验通过。候选采集使用旧快照契约，最终版本需要重采。
- 独立仿真器发现整数点位矩阵与浮点缩放相乘时的转换异常。兼容性修正后，一条积木失败的灾前与原地两路都通过新场景 Pass 2，预览已同步本地。
- 实测验证了积木独立 ID、颜色、位姿，未抓住对象的摆放预览拒绝，以及非零检查点回滚恢复。挂杯 ep00 与 ep01 的已知路径以具名功能点放置，两例均新场景重放成功。固定路径只是接口实测，不能算进模型成绩。
- 原子 OBB 测试中，ep02 在左右臂均成功建立目标接触并抬高。ep05 两侧有接触，但测试中的抬升不足以确认稳握。ep06 右臂确认接触，尚无端到端恢复证据。
- 已准备最终两任务顺序运行脚本 run_final_validation.sh 与验收脚本 audit_validation.py。等 v4 结束并完成报告 07 后，选模型并部署最终同一版源码，重启仿真池，完整运行两个任务。最后镜像 outputs/step3_rua_validation，逐条验收模型结果，写报告 08。

## 12 月 17 日接续

- 两轮冻结 v4 已完成并镜像。DeepSeek 为 8/8+2/7，Qwen 为 7/8+1/7。报告 07 已补齐逐条对照和原始文本，挂杯 ep00 的桌面误写仍如实标注。18 条成功轨迹的张量、录制帧数、预览和三端文本一致性已复核。
- GPU 0/1 三路仿真池已切到双任务版本，旧 18101 服务保持。首次复采发现随机生成的任务文本会改变失败集，已停止自己的两进程并把产物保存在 outputs/step3_rua_validation_instruction_probe。新增 --cohort-summary，固定历史十个 seed 与原始文本。
- 新双任务完整批次在 3090 运行，PID 2170959。入口 outputs/step2b_v4_run_control/run_final_validation.sh，正式目录 outputs/step3_rua_validation。前台进程曾确认持有 --cohort-summary。最终使用实际硬门禁判断 8+4 和积木两轨，观察失败后仍须继续修正。
- 正式挂杯复采的 10/10 动作、成败、报警步与历史一致，逐条比较已镜像至 hanging_mug/cohort_parity.json。新版 Inspector 的 8/8 都通过证据验证。新判定把 ep09 的原地恢复列为不确定，实际派发 16 项，含原地 8 项，和历史 v4 的固定 15 项对照分别记账。
- 3090 最终批次 PID 2170959 已进入挂杯两轨 RUA，A800 镜像与产物核对现在使用本地 PID 2508915。积木完整复采在同一批次排队。
