# Training Project Structure

```
Training/
├── .vscode/
│   └── launch.json
├── datasets/
│   ├── images/          # 4531 .jpg，命名: {action}_{person}_{index}.jpg
│   └── labels/          # 4531 .txt，与 images/ 一一对应
├── images/              # 训练结果可视化
│   ├── accuracy.png
│   ├── loss_mean.png
│   ├── loss_raw.png
│   └── loss_variance.png
├── logs/
│   └── 20260517_205151/
│       ├── ckpt_iter000000.pt ~ ckpt_iter019900.pt  # 200 个检查点（步长100）
│       └── events.out.tfevents.*                     # TensorBoard 日志
├── modules/
│   └── vit.py           # Vision Transformer 模型定义
├── play_logs/
│   └── 20260517_234902/ # 9513 个推理结果 .txt
├── runners/
│   └── trainer.py       # 训练循环
├── scripts/
│   ├── dataset_utils.py # 数据集加载/预处理
│   ├── play.py          # 推理脚本
│   ├── test.py          # 测试评估
│   └── train.py         # 训练入口
├── test_logs/           # (空)
└── AGENT.md
```

## 项目概述

基于 Vision Transformer (ViT) 的行为识别分类项目。

**分类任务（4类）**

| 类别 | 含义 |
|------|------|
| `book_close` | 书本合上 |
| `book_open` | 书本打开 |
| `laptop_close` | 笔记本合上 |
| `laptop_open` | 笔记本打开 |

**数据集**: ~65 名学生，每人每类 15~30 张，共 4531 张带标注图像。

**训练记录**: `logs/20260517_205151`，共 200 个检查点（iter 0~19900）。
