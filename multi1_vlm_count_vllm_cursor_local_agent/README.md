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

## 订单文件夹标准测试入口

本版本新增 `run_order_folder_benchmark.py`，支持如下输入：

```text
图片大目录/
├── 订单编号1/
│   ├── 图片1.jpg
│   ├── 图片2.jpg
│   └── 图片3.jpg
└── 订单编号2/
    └── 图片1.jpg
```

每个订单最多处理自然排序后的前三张图片，并使用 `dataset_manifest_cap_gt2_to_3.json` 中的标准答案生成订单级准确率记录。

详细参数、输入与输出格式请查看 `ORDER_FOLDER_BENCHMARK.md`。
