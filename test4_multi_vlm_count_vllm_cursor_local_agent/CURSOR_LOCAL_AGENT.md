# 使用本机 Cursor Agent CLI

本版本的 `cursor` 后端不再使用 `cursor-sdk` 或 Cloud Agent API。程序会启动一个本机 `agent acp` 子进程，通过 ACP（stdio + JSON-RPC）发送提示词和图片。

## 1. 安装并登录 Cursor CLI

```bash
curl https://cursor.com/install -fsS | bash
source ~/.bashrc
agent update
agent --version
agent login
agent status
```

如果 `agent` 安装在自定义位置，可设置：

```bash
export CURSOR_AGENT_CLI=/绝对路径/agent
```

单轮最长等待时间默认为 1200 秒，可修改：

```bash
export CURSOR_AGENT_TIMEOUT=1800
```

已执行 `agent login` 时，不需要再传 API Key。也可以通过 `CURSOR_API_KEY` 或 `--cursor_api_key` 提供。

## 2. 批量运行

在项目环境中执行原批处理脚本，只需选择 `cursor` 后端：

```bash
cd /home/jiangfan/vlm_product_vllm_httpx_fix404

python vlm_count_vllm_cursor_compatible/run_batch_yolo_crop_vlm_record.py \
  --backend cursor \
  --cursor_model composer-2.5 \
  --cursor_workspace /home/jiangfan/vlm_product_vllm_httpx_fix404 \
  --image_dir work/带框裁剪图 \
  --pattern "*.jpg" \
  --yolo_model_path /home/jiangfan/vlm_product_vllm_httpx_fix404/yolo11x.pt \
  --output_dir work/yolo_crop_cursor_count_auto_record
```

其余 YOLO、四图生成、提示词、多轮判断、结果 JSON/Markdown 和实验记录参数仍沿用原脚本。

## 3. 当前本地 Agent 行为

- 整个批次只启动一次 `agent acp`。
- 整个批次只创建一个 ACP Session，所有图片复用该 Session。
- 图片以 Base64 ACP image block 直接附加，不让 Agent 自行读取路径。
- 会话创建后先切换到 Ask 模式，避免执行命令或修改文件。
- 会话创建后自动发送一次 `/max-mode off`。
- 程序结束时只关闭本机 `agent acp` 进程，不调用 Cloud Agent DELETE API。
- Cursor 模型推理仍由 Cursor 的云端模型完成；本机 Agent 本身不会加载大模型到 GPU。

## 4. 常见错误

### 未找到 agent

```text
未找到本机 Cursor Agent CLI
```

检查：

```bash
which agent
agent --version
```

### 认证失败

```bash
agent login
agent status
```

### 当前 CLI 不支持图片 ACP 输入

```bash
agent update
```

### 查看协议日志

运行时增加：

```bash
--cursor_debug
```

## 5. 使用双证据门控多轮模式

运行时增加：

```bash
--prompt_mode multi \
--vlm_input_mode annotated_only
```

该模式仅在第一轮判断为 `1` 时调用第二轮。第二轮必须确认候选A、候选B为两个独立实体，并提供至少两种不同类型的视觉证据，程序才会把最终结果升级为 `2`；否则保持第一轮结果 `1`。
