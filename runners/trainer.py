import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path


class Trainer:
    def __init__(self, model, dataset, log_dir, batch_size=32, lr=1e-3, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        # shuffle=True 保证每轮数据顺序随机，提升泛化
        self.loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        self.criterion = nn.CrossEntropyLoss()
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        # TensorBoard writer，用 tensorboard --logdir=logs 查看
        self.writer = SummaryWriter(log_dir=str(self.log_dir))

    def train(self, num_iters):
        self.model.train()
        iteration = 0
        # 循环遍历数据集直到达到目标 iteration 数
        while iteration < num_iters:
            for images, labels, _ in self.loader:
                if iteration >= num_iters:
                    break
                images, labels = images.to(self.device), labels.to(self.device)
                self.optimizer.zero_grad()
                loss = self.criterion(self.model(images), labels)
                loss.backward()
                self.optimizer.step()

                self.writer.add_scalar('Loss/train', loss.item(), iteration)
                # 每 100 iter 保存一次 checkpoint
                if iteration % 100 == 0:
                    ckpt = self.log_dir / f'ckpt_iter{iteration:06d}.pt'
                    torch.save(self.model.state_dict(), ckpt)
                    print(f'[iter {iteration}] loss={loss.item():.4f}  saved {ckpt.name}')
                iteration += 1

        self.writer.close()
