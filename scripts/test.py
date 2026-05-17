import sys
import argparse
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from scripts.dataset_utils import CLASSES, TRANSFORM
from modules.vit import TinyViT
from PIL import Image

TEST_LOGS = Path(__file__).parent.parent / 'test_logs'
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def run(ckpt_path, test_image_dir):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = TinyViT().to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    # 按时间戳建子文件夹保存本次测试结果
    out_dir = TEST_LOGS / datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir.mkdir(parents=True, exist_ok=True)

    img_paths = [p for p in Path(test_image_dir).glob('*') if p.suffix.lower() in IMAGE_EXTS]
    for img_path in sorted(img_paths):
        # 推理时不加数据增强，使用标准 TRANSFORM
        image = TRANSFORM(Image.open(img_path).convert('RGB')).unsqueeze(0).to(device)
        with torch.no_grad():
            pred_idx = model(image).argmax(dim=1).item()
        # 保存预测标签，格式与训练标签相同（单行类别名）
        (out_dir / (img_path.stem + '.txt')).write_text(CLASSES[pred_idx], encoding='utf-8')

    print(f'Predicted {len(img_paths)} images | Labels saved to: {out_dir}')


# logs/ 下递归搜索 checkpoint，只需传文件名无需完整路径
LOG_DIR = Path(__file__).parent.parent / 'logs'

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('ckpt_name', help='checkpoint filename (e.g. ckpt_iter000100.pt)')
    parser.add_argument('test_dir', help='path to test image directory')
    args = parser.parse_args()
    ckpt = next(LOG_DIR.rglob(args.ckpt_name))
    run(ckpt, args.test_dir)
