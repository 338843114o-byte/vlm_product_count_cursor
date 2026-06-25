# 无法判断时回退到 YOLO 数量

本版本在 VLM 无法形成确定结论时，使用 YOLO 检测数量作为最终预测。

## 单张图片

当出现以下任一情况时触发回退：

- VLM 输出解析失败；
- 最终数量为 `None`；
- `final_uncertain=true`；
- `decision_resolved=false`。

回退数量优先使用 `selected_detection_count`，并限制到 `0/1/2/3`，其中 `3` 表示三个或更多。

结果记录新增：

- `yolo_fallback_applied`
- `yolo_fallback_count`
- `yolo_fallback_source`
- `vlm_original_final_count`
- `vlm_original_final_uncertain`
- `vlm_original_decision_rule`

## 订单多图聚合

正常情况下仍优先使用 VLM 的一致结果或多数投票。

若出现：

- 没有任何有效 VLM 结果；
- 多张图片的 VLM 结果相互冲突；

则统计各张图片的 YOLO 数量：

1. 优先使用 `selected_detection_count`；
2. 字段缺失时使用 `included_detection_count`；
3. 再缺失时使用 `all_detection_count`；
4. 多张图取众数；
5. 众数并列时取较大数量。

只有所有图片都没有可用 YOLO 数量时，订单才仍可能显示无法判断。
