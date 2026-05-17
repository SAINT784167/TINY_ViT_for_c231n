import sys
import argparse
import random
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from scripts.dataset_utils import ImageLabelDataset, CLASSES, TRANSFORM
from modules.vit import TinyViT
from PIL import Image

IMAGE_DIR = Path(__file__).parent.parent / 'datasets/images'
LABEL_DIR = Path(__file__).parent.parent / 'datasets/labels'
PLAY_LOGS = Path(__file__).parent.parent / 'play_logs'


def run(ckpt_path, val_ratio=0.2):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = TinyViT().to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    # 推理时不加数据增强（train=False 默认）
    dataset = ImageLabelDataset(IMAGE_DIR, LABEL_DIR)
    # 从训练集随机采样 val_ratio 比例作为验证集
    indices = random.sample(range(len(dataset)), max(1, int(len(dataset) * val_ratio)))

    # 按时间戳建子文件夹保存本次验证结果
    out_dir = PLAY_LOGS / datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir.mkdir(parents=True, exist_ok=True)

    correct = 0
    for idx in indices:
        img_path, lbl_path = dataset.samples[idx]
        image = TRANSFORM(Image.open(img_path).convert('RGB')).unsqueeze(0).to(device)
        with torch.no_grad():
            pred_idx = model(image).argmax(dim=1).item()
        pred_class = CLASSES[pred_idx]
        gt_class = lbl_path.read_text(encoding='utf-8').strip()
        # 保存预测标签，格式与训练标签相同（单行类别名）
        (out_dir / (img_path.stem + '.txt')).write_text(pred_class, encoding='utf-8')
        if pred_class == gt_class:
            correct += 1

    acc = correct / len(indices) * 100
    print(f'Validated {len(indices)} samples | Accuracy: {correct}/{len(indices)} = {acc:.2f}%')
    print(f'Labels saved to: {out_dir}')


# logs/ 下递归搜索 checkpoint，只需传文件名无需完整路径
LOG_DIR = Path(__file__).parent.parent / 'logs'

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('ckpt_name', help='checkpoint filename (e.g. ckpt_iter000100.pt)')
    parser.add_argument('--val_ratio', type=float, default=0.2)
    args = parser.parse_args()
    ckpt = next(LOG_DIR.rglob(args.ckpt_name))
    run(ckpt, args.val_ratio)
