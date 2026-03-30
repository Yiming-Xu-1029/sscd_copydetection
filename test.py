import torch
import os
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

#这里也用sscd来做一下image retrieval，发现效果不尽如人意，这个也和sscd的最初目的有关，他本来就是用来做copy detection的


# 1. 加载模型
print("加载 SSCD 模型...")
model = torch.jit.load("sscd_disc_mixup.torchscript.pt")
model.eval()

# 2. 预处理
normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)
preprocess = transforms.Compose([
    transforms.Resize(288),
    transforms.ToTensor(),
    normalize,
])

# 3. 提取特征函数
def extract_descriptor(image_path):
    image = Image.open(image_path).convert('RGB')
    batch = preprocess(image).unsqueeze(0)
    with torch.no_grad():
        desc = model(batch)[0, :]
    return desc.numpy()

# 4. 余弦相似度
def cosine_similarity(desc1, desc2):
    desc1_norm = desc1 / (np.linalg.norm(desc1) + 1e-8)
    desc2_norm = desc2 / (np.linalg.norm(desc2) + 1e-8)
    return np.dot(desc1_norm, desc2_norm)

# 5. 配置路径
QUERY_IMAGE = "medical image_test/brain1.jpeg"
DATABASE_FOLDER = "medical image_test"
OUTPUT_DIR = "./retrieval_results_medical"
TOP_K = 8

os.makedirs(OUTPUT_DIR, exist_ok=True)

# 6. 提取查询图像特征
print("提取查询图像特征...")
query_desc = extract_descriptor(QUERY_IMAGE)

# 7. 提取数据库所有图像特征
print("提取数据库图像特征...")
database = []  # [(path, name, descriptor), ...]

for filename in os.listdir(DATABASE_FOLDER):
    if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        filepath = os.path.join(DATABASE_FOLDER, filename)
        try:
            desc = extract_descriptor(filepath)
            database.append((filepath, filename, desc))
            print(f"  ✓ {filename}")
        except Exception as e:
            print(f"  ✗ {filename}: {e}")

print(f"\n共加载 {len(database)} 张图片")

# 8. 计算相似度并排序
print("\n计算相似度...")
results = []
for filepath, filename, desc in database:
    sim = cosine_similarity(query_desc, desc)
    results.append((filepath, filename, sim))

results.sort(key=lambda x: x[2], reverse=True)

# 9. 打印结果
print("\n" + "=" * 50)
print(f"Top-{TOP_K} 检索结果")
print("=" * 50)
for i, (_, filename, sim) in enumerate(results[:TOP_K], 1):
    print(f"{i}. {filename}: {sim:.4f}")

# 10. 可视化（简单版）
print("\n生成可视化...")

# 加载查询图片
query_img = Image.open(QUERY_IMAGE).convert('RGB')

# 创建画布
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()

# 显示查询图片
axes[0].imshow(query_img)
axes[0].set_title('QUERY', fontsize=12, fontweight='bold', color='red')
axes[0].axis('off')

# 显示检索结果
for i, (filepath, filename, sim) in enumerate(results[:TOP_K-1], 1):
    img = Image.open(filepath).convert('RGB')
    axes[i].imshow(img)
    axes[i].set_title(f'#{i}: {filename}\n{sim:.4f}', fontsize=10)
    axes[i].axis('off')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'results.png'), dpi=150)
print(f"可视化保存至: {OUTPUT_DIR}/results.png")

# 11. 保存文本结果
with open(os.path.join(OUTPUT_DIR, 'results.txt'), 'w') as f:
    f.write("=" * 50 + "\n")
    f.write(f"Query: {Path(QUERY_IMAGE).name}\n")
    f.write("=" * 50 + "\n")
    for i, (_, filename, sim) in enumerate(results[:TOP_K], 1):
        f.write(f"{i}. {filename}: {sim:.4f}\n")

print(f"文本结果保存至: {OUTPUT_DIR}/results.txt")
print("\n完成！")