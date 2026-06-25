# Multi 模式：原版 single 初判 + 新视觉证据复审

## 决策流程

```text
原版 single 第一轮
├─ count != 1 → 直接结束
└─ count == 1
   ├─ 未找到真实第二候选 → 保持1
   ├─ 新视觉证据生成失败 → 保持1
   └─ 生成三张新证据图 → 第二轮独立判断A/B
      ├─ 两个独立实体 + 不确定=false + 至少2类证据 → 升级为2
      └─ 其它情况 → 保持1
```

## 真实第二候选判定

- 先按 IoU 去除高重叠重复框；
- 普通次候选若基本被主候选包含，不触发；
- `occluded` 候选允许位于主框内部，但必须有有效面积且不能是高 IoU 重复框；
- 只有一个检测候选时不触发第二轮。

## 新增视觉证据

第二轮仅发送重新从原图生成的 PNG：

1. `{stem}_second_item_context_raw.png`：无框联合上下文；
2. `{stem}_second_item_candidates_ab.png`：A红框、B蓝框；
3. `{stem}_second_item_candidate_b_zoom.png`：候选B局部放大。

这些图片会同时复制到实验记录的：

```text
图片/图片N/第二轮新增视觉证据/
```

## 推荐参数

```bash
--prompt_mode multi \
--second_item_trigger_mode candidate_only \
--second_item_duplicate_iou_threshold 0.75 \
--second_item_secondary_containment_threshold 0.85 \
--second_item_context_scale 1.6 \
--second_item_zoom_scale 2.5 \
--second_item_evidence_min_side 512
```
