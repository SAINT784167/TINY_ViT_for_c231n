from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

# 4个分类，顺序对应数字标签 0~3
CLASSES = ['book_close', 'book_open', 'laptop_close', 'laptop_open']
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# 推理用 transform：只做 resize + 归一化，不加数据增强
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 训练用 transform：在推理基础上加随机翻转、旋转、颜色抖动提升泛化
TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class ImageLabelDataset(Dataset):
    def __init__(self, image_dir, label_dir, train=False):
        # train=True 时使用带数据增强的 transform
        self.transform = TRAIN_TRANSFORM if train else TRANSFORM
        self.samples = []
        for img_path in sorted(Path(image_dir).glob('*.jpg')):
            lbl_path = Path(label_dir) / (img_path.stem + '.txt')
            if lbl_path.exists():
                self.samples.append((img_path, lbl_path))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, lbl_path = self.samples[idx]
        image = self.transform(Image.open(img_path).convert('RGB'))
        label = CLASS_TO_IDX[lbl_path.read_text(encoding='utf-8').strip()]
        # 返回图像张量、数字标签、文件名 stem（play/test 保存结果时用）
        return image, label, img_path.stem
