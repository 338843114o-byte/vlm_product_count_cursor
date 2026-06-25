# 订单文件夹标准测试说明

## 输入

```text
一个图片大目录/
├── 订单编号1/
│   ├── 要传入的图1.jpg
│   ├── 要传入的图2.jpg
│   └── 要传入的图3.jpg
└── 订单编号2/
    └── 要传入的图1.jpg
```

图片必须直接放在订单编号目录下。支持 `jpg/jpeg/png/webp/bmp`。

程序不会重新从视频选帧；它会把当前目录中已经选好的帧送入原有 YOLO→裁剪→VLM 流水线。每个订单最多取自然排序后的前三张。

## Manifest

```json
{
  "orders": [
    {
      "order_id": "ORDER_000001",
      "video_urls": [],
      "ground_truth_count": 1
    }
  ]
}
```

订单编号必须与图片子目录名称完全一致。

## 输出

```text
experiment_records/3.0/
├── result_summary.json
├── 实验结果.md
└── orders/
    └── ORDER_000001/
        ├── order_result.json
        ├── attempt_01_原图文件名.jpg
        └── ...
```

保存的 attempt 图片不是原始输入图，而是该次流水线的主 VLM 输入图。

## 无图片订单

默认以 manifest 为完整测试集：manifest 中存在但图片根目录中没有对应订单文件夹的订单，也会生成 `order_result.json`，最终记为无法判断。

只想处理实际存在图片的订单时添加：

```bash
--only_orders_with_images
```

## 没有输入图时是否预测 0

默认无图订单记为无法判断。只有当上游选帧程序能够保证“没有任何图进入本程序”等价于“订单商品数为 0”时，才添加：

```bash
--no_image_prediction zero
```
