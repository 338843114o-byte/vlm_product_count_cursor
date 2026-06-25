# 本版本修改内容

1. 新增 `run_order_folder_benchmark.py`：读取“大目录/订单编号/图片”结构。
2. 每个订单按自然顺序最多处理三张图片。
3. 整批任务复用同一个 Cursor/VLLM 推理后端。
4. 从 `dataset_manifest_cap_gt2_to_3.json` 按订单编号读取标准答案。
5. 新增 `order_result_writer.py`：聚合最多三次结果并计算订单级准确率。
6. 输出精简为：
   - `result_summary.json`
   - `实验结果.md`
   - `orders/<订单编号>/order_result.json`
   - 每个订单最多三张主 VLM 输入图
7. 默认清理原流水线的中间文件；使用 `--keep_pipeline_outputs` 可保留。
8. 原来的单层图片批处理入口仍保留，避免破坏已有实验。

## 安全整图确认修订

- 第二轮 A/B 局部关系不再直接改变整图数量；
- 1→2/3 必须经过整图独立数量确认；
- 2→1 必须满足 A/B 同实体、候选簇条件以及整图确认三重条件；
- 候选簇大于2时，即使 A/B 同实体也保留2；
- 新增 Round3 整图确认记录和相关字段。
