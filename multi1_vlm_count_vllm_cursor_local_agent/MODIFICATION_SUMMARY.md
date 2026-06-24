# 本版本修改内容

1. 新增 `run_order_folder_benchmark.py`，读取“大目录/订单编号/图片”结构。
2. 每个订单按图片文件名自然排序，最多处理三张图片。
3. 整批任务复用同一个 Cursor 或 VLLM 推理后端。
4. 从 `dataset_manifest_cap_gt2_to_3.json` 按订单编号读取标准答案，其中大于 2 的答案统一记为 3。
5. 新增 `order_result_writer.py`，聚合每个订单最多三次结果并计算订单级准确率。
6. 正式记录输出为：
   - `result_summary.json`
   - `实验结果.md`
   - `orders/<订单编号>/order_result.json`
   - 每个订单最多三张从图片大目录读取的原始完整输入图
7. 默认清理单图流水线中间结果；添加 `--keep_pipeline_outputs` 可保留。
8. 原有 `run_batch_yolo_crop_vlm_record.py`、提示词和单图推理逻辑均保留不变。


## 本次修正：订单图片保存方式

- `orders/<订单编号>/attempt_*.jpg` 现在复制 `source_image_path` 指向的完整输入图。
- 不再复制 `vlm_input_image_path` 指向的 YOLO 裁剪图或带框裁剪图。
- VLM 推理流程、提示词、聚合规则和准确率统计均未改动。
