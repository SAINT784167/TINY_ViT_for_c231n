import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    # 固定正弦/余弦位置编码，不参与训练
    def __init__(self, embed_dim, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        assert embed_dim % 2 == 0
        pe = torch.zeros(1, max_len, embed_dim)
        positions = torch.arange(max_len).unsqueeze(1)
        dims = torch.arange(0, embed_dim, 2)
        # 偶数维用 sin，奇数维用 cos
        pe[0, :, 0::2] = torch.sin(positions / 10000 ** (dims / embed_dim))
        pe[0, :, 1::2] = torch.cos(positions / 10000 ** (dims / embed_dim))
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (N, S, D)，加上对应长度的位置编码
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    # 标准多头注意力，支持可选的 attn_mask
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.key = nn.Linear(embed_dim, embed_dim)
        self.query = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.n_head = num_heads
        self.head_dim = embed_dim // num_heads

    def forward(self, query, key, value, attn_mask=None):
        N, S, E = query.shape
        N, T, _ = value.shape
        H, D = self.n_head, self.head_dim

        # 拆分多头：(N, S, E) -> (N, H, S, D)
        q = self.query(query).view(N, S, H, D).transpose(1, 2)
        k = self.key(key).view(N, T, H, D).transpose(1, 2)
        v = self.value(value).view(N, T, H, D).transpose(1, 2)

        # 缩放点积注意力
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(D)
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, float('-inf'))
        attn = self.attn_drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(N, S, E)
        return self.proj(out)


class TransformerEncoderLayer(nn.Module):
    # Pre-LN 结构：LayerNorm 在残差之前，训练更稳定
    def __init__(self, embed_dim, num_heads, dim_feedforward, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, embed_dim),
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x):
        # 自注意力块 + 残差
        x = self.norm1(x + self.drop1(self.self_attn(x, x, x)))
        # FFN 块 + 残差
        x = self.norm2(x + self.drop2(self.ffn(x)))
        return x


class TinyViT(nn.Module):
    # 超小型 ViT：图像 -> patch 切分 -> 线性投影 -> 位置编码 -> Transformer -> CLS token -> 分类头
    def __init__(self, img_size=224, patch_size=16, in_channels=3,
                 embed_dim=128, num_layers=4, num_heads=4,
                 dim_feedforward=256, num_classes=4, dropout=0.1):
        super().__init__()
        assert img_size % patch_size == 0
        num_patches = (img_size // patch_size) ** 2   # 224/16=14，共 196 个 patch
        patch_dim = patch_size * patch_size * in_channels  # 每个 patch 展平后的维度

        self.patch_size = patch_size
        self.patch_proj = nn.Linear(patch_dim, embed_dim)   # patch 线性投影到 embed_dim
        self.pos_enc = PositionalEncoding(embed_dim, dropout=dropout, max_len=num_patches + 1)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))  # 可学习的分类 token

        self.layers = nn.ModuleList([
            TransformerEncoderLayer(embed_dim, num_heads, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)  # 最终分类层

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.zeros_(m.bias)
                nn.init.ones_(m.weight)

    def forward(self, x):
        N, C, H, W = x.shape
        p = self.patch_size
        # 将图像切成 patch 并展平：(N, C, H, W) -> (N, num_patches, C*p*p)
        x = x.reshape(N, C, H // p, p, W // p, p)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
        x = x.reshape(N, (H // p) * (W // p), C * p * p)
        x = self.patch_proj(x)

        # 在序列头部拼接 CLS token，用于汇聚全局分类信息
        cls = self.cls_token.expand(N, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.pos_enc(x)

        for layer in self.layers:
            x = layer(x)

        # 取 CLS token 的输出做分类，忽略其余 patch token
        x = self.norm(x[:, 0])
        return self.head(x)
