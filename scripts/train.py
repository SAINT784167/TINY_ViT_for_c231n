import sys
import argparse
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.dataset_utils import ImageLabelDataset
from modules.vit import TinyViT
from runners.trainer import Trainer

IMAGE_DIR = Path(__file__).parent.parent / 'datasets/images'
LABEL_DIR = Path(__file__).parent.parent / 'datasets/labels'
LOG_BASE  = Path(__file__).parent.parent / 'logs'

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # --iters 控制训练总 iteration 数（非 epoch 数）
    parser.add_argument('--iters', type=int, default=5000)
    args = parser.parse_args()

    # 每次训练在 logs/ 下按时间戳建子文件夹，避免覆盖历史结果
    log_dir = LOG_BASE / datetime.now().strftime('%Y%m%d_%H%M%S')
    dataset = ImageLabelDataset(IMAGE_DIR, LABEL_DIR, train=True)  # 训练集启用数据增强
    model   = TinyViT()
    trainer = Trainer(model, dataset, log_dir=log_dir, batch_size=32, lr=5e-4)
    trainer.train(num_iters=args.iters)
