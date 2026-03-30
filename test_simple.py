import torch
from PIL import Image
from torchvision import transforms
import numpy as np

# 加载模型
print("加载模型中...")
model = torch.jit.load("sscd_disc_mixup.torchscript.pt")
model.eval()
print("✓ 模型加载成功")

# 预处理
normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)
preprocess = transforms.Compose([
    transforms.Resize(288),
    transforms.ToTensor(),
    normalize,
])

# 测试函数
def get_descriptor(image_path):
    img = Image.open(image_path).convert('RGB')
    batch = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        desc = model(batch)[0, :]
    return desc.numpy()

print("✓ 环境配置完成")

# 如果你有测试图片，可以取消下面的注释
# desc = get_descriptor("test.jpg")
# print(f"描述子维度: {desc.shape}")
