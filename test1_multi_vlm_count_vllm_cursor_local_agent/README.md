# YOLO + VLM 商品计数（vLLM / 本地 Cursor Agent 双后端）

本项目保留 YOLO OBB 检测、四图生成、single/multi Prompt、单图 JSON、Ground Truth 对比和实验记录。

推理后端通过 `--backend` 选择：

- `--backend vllm`：使用本地 vLLM 服务；
- `--backend cursor`：启动本机 Cursor CLI 的 `agent acp`，整批复用同一个会话。

Cursor 本地调用说明见 [CURSOR_LOCAL_AGENT.md](CURSOR_LOCAL_AGENT.md)。

## single 模式

`--prompt_mode single` 保持原逻辑：只把带框裁剪图发送给 Cursor，输出：

```text
实际拿了N个商品。
依据：……
```

## multi 模式：single 基线 + 新视觉证据复审

`--prompt_mode multi` 不再使用简化 JSON 第一轮，也不会仅凭“第一轮=1”重复发送同一张图。

流程：

1. 第一轮完全复用原版 single 提示词、单图消息格式和自然语言解析；
2. 第一轮不是1时直接采用第一轮结果；
3. 第一轮为1时，程序利用已有 YOLO 检测结果寻找几何上可区分的候选A/B；
4. 只有找到候选B并成功生成三张新增视觉证据图时，才执行第二轮；
5. 第二轮不告知第一轮数量，独立判断A/B是同一实体还是两个独立实体；
6. 只有 `two_independent_entities + uncertain=false + 至少2种证据类型` 时，才从1升级为2。

第二轮新增证据图：

- 无框联合上下文；
- 候选A红框、候选B蓝框的A/B关系图；
- 候选B及交界区域的局部放大图。

没有真实候选B、无法生成新图、第二轮证据不足或解析失败时，都保持第一轮结果1，因此不会破坏 single 基线。

详细说明见 [MULTI_PROMPT_NEW_VISUAL_EVIDENCE.md](MULTI_PROMPT_NEW_VISUAL_EVIDENCE.md)。

---

## 订单目录标准测试（新增）

新增入口：

```text
run_order_folder_benchmark.py
```

输入图片目录必须是：

```text
order_frame_inputs/
├── 订单编号A/
│   ├── frame_001.jpg
│   ├── frame_002.jpg
│   └── frame_003.jpg
└── 订单编号B/
    └── frame_001.jpg
```

程序按订单文件夹读取图片，使用自然顺序排序，每个订单最多处理前三张。标准答案从 `dataset_manifest.json` 按 `order_id` 读取；大于 2 的答案统一按 3（即三个或更多）处理。

推荐命令：

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 \
python /home/xyj/vlm_product_count_cursor/test_multi_vlm_count_vllm_cursor_local_agent/run_order_folder_benchmark.py \
  --images_root /home/xyj/vlm_product_count_cursor/work/order_frame_inputs \
  --manifest /home/xyj/vlm_product_count_cursor/dataset_manifest_cap_gt2_to_3.json \
  --backend cursor \
  --cursor_model composer-2.5 \
  --cursor_workspace /home/xyj/vlm_product_count_cursor \
  --yolo_model_path /home/xyj/vlm_product_count_cursor/yolo11x.pt \
  --record_root /home/xyj/vlm_product_count_cursor/work/experiment_records \
  --record_version 3.0 \
  --max_images_per_order 3 \
  --prompt_mode multi \
  --vlm_input_mode annotated_only \
  --conf 0.15 \
  --max_items 3 \
  --max_tokens 256 \
  --overwrite
```

输出：

```text
work/experiment_records/3.0/
├── result_summary.json
├── 实验结果.md
└── orders/
    └── 订单编号/
        ├── order_result.json
        └── 最多三张主VLM输入图
```

聚合规则：

- 只有一个有效结果：直接使用；
- 两个或三个结果一致：使用一致结果；
- 三次中两次一致：多数投票；
- 两次冲突且没有第三次，或三次全部不同：标记为无法判断；
- 无法判断在总体准确率中按错误计入。

默认只保留精简订单记录。需要保留压缩包原有的完整单图中间结果时，添加：

```bash
--keep_pipeline_outputs
```
