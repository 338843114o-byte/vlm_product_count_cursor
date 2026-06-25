# 安全版第二轮与整图确认逻辑

默认仍使用：

```bash
--second_item_trigger_mode adaptive_bidirectional
```

## 设计目标

旧逻辑的问题是把“候选 A 与候选 B 属于同一实体”直接等同于“整张图只有 1 件商品”。
这在图中还有第三个候选、或者 A/B 只是同一商品的两个重复框时，会造成大量少计。

新版本将“局部候选关系判断”和“整图商品总数判断”分开：

1. 第二轮只判断 A/B 是否独立；
2. 第二轮不能直接修改最终数量；
3. 只有当第二轮支持改判时，才使用第一轮原始整图再执行一次独立数量确认；
4. 整图确认也支持改判时，才真正改变最终数量；
5. 任一确认失败、解析失败或 uncertain=true，均保留第一轮结果。

## 第一轮预测为 1

流程：

```text
第一轮=1
→ YOLO 存在可信第二候选
→ 第二轮判断 A/B 是否为两个独立实体
→ relation=two_independent_entities
  且 uncertain=false
  且独立证据类型不少于2
→ 第三轮使用第一轮整图独立重数
→ 整图明确输出2或3且 uncertain=false
→ 才允许 1→2/3
```

第二轮只看到局部 A/B 并不足以升级，因为局部放大可能把背景、封口、手指缝或包装局部误认为第二件商品。

## 第一轮预测为 2

### 情况一：YOLO 去重后不足两个候选簇

这是强多计风险，使用完整图独立重数一次。只有整图明确输出1且 uncertain=false 时，才允许 2→1。

### 情况二：存在两个或更多候选簇

流程：

```text
第一轮=2
→ 存在小框、高包含、高重叠、低置信度等风险
→ 第二轮判断 A/B 关系
→ relation=same_entity 且 uncertain=false
→ 检查去重后候选簇数量
```

- 候选簇数量大于2：即使 A/B 属于同一商品，图中仍可能有其他商品，直接保留2；
- 候选簇数量正好为2：再使用完整图独立重数；
- 只有完整图明确输出1且 uncertain=false 时，才允许 2→1。

因此：

```text
A/B相同 ≠ 整图只有1件商品
```

## 新增记录字段

```text
count_change_confirmation_triggered
count_change_confirmation_count
count_change_confirmation_uncertain
count_change_confirmation_error
round3_input_image_paths
round3
```

其中 Round3 是“整图数量确认”，只在第二轮结果可能改变第一轮数量时调用。

## 稳定性原则

- 第一轮结果是默认基准；
- 局部关系复核只产生“改判建议”，没有直接改判权；
- 整图确认拥有最终改判权；
- 第二轮或整图确认失败时不改判；
- 不对所有图片调用第三轮，仅在确实可能改判时调用；
- YOLO 无法判断回退逻辑保持原样。
