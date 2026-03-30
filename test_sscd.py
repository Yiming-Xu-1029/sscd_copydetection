import torch
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from torchvision import transforms
import numpy as np
import os
import random
from datetime import datetime

# 1. 加载模型
print("加载模型中...")
model = torch.jit.load("sscd_disc_mixup.torchscript.pt")
model.eval()
print("✓ 模型加载成功\n")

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


def get_descriptor(image):
    """提取图像描述子"""
    if isinstance(image, str):
        image = Image.open(image).convert('RGB')
    elif isinstance(image, Image.Image):
        image = image.convert('RGB')

    batch = preprocess(image).unsqueeze(0)
    with torch.no_grad():
        desc = model(batch)[0, :]
    return desc.numpy()


def compare_images(desc1, desc2):
    """比较两个描述子的相似度"""
    similarity = np.dot(desc1, desc2)
    return similarity


# 3. 图像增强函数
def generate_augmentations(image_path, output_dir="augmented"):
    """生成10种增强版本"""

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 加载原图
    original = Image.open(image_path).convert('RGB')
    original.save(f"{output_dir}/00_original.jpg")

    # 提取原图描述子
    print("提取原图描述子...")
    desc_original = get_descriptor(original)

    augmentations = []

    # 1. 旋转
    print("1. 生成旋转版本...")
    rotated = original.rotate(15)  # 旋转15度
    rotated.save(f"{output_dir}/01_rotated_15deg.jpg")
    augmentations.append(rotated)

    rotated_90 = original.rotate(90)
    rotated_90.save(f"{output_dir}/02_rotated_90deg.jpg")
    augmentations.append(rotated_90)

    # 2. 模糊
    print("2. 生成模糊版本...")
    blurred = original.filter(ImageFilter.GaussianBlur(radius=3))
    blurred.save(f"{output_dir}/03_blurred.jpg")
    augmentations.append(blurred)

    # 3. 添加文字
    print("3. 生成添加文字版本...")
    with_text = original.copy()
    draw = ImageDraw.Draw(with_text)
    # 尝试添加文字（如果没有字体，会用默认）
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 40)
    except:
        font = ImageFont.load_default()
    draw.text((50, 50), "DOG", fill=(255, 255, 0), font=font)
    with_text.save(f"{output_dir}/04_with_text.jpg")
    augmentations.append(with_text)

    # 4. JPEG 压缩
    print("4. 生成JPEG压缩版本...")
    compressed_path = f"{output_dir}/05_jpeg_compressed.jpg"
    original.save(compressed_path, quality=50, optimize=True)
    compressed = Image.open(compressed_path)
    augmentations.append(compressed)

    # 5. 颜色抖动
    print("5. 生成颜色抖动版本...")
    # 调整亮度和对比度
    from PIL import ImageEnhance
    enhancer = ImageEnhance.Brightness(original)
    brighter = enhancer.enhance(1.5)
    brighter.save(f"{output_dir}/06_brighter.jpg")
    augmentations.append(brighter)

    enhancer = ImageEnhance.Color(original)
    more_color = enhancer.enhance(1.5)
    more_color.save(f"{output_dir}/07_more_color.jpg")
    augmentations.append(more_color)

    # 6. 裁剪
    print("6. 生成裁剪版本...")
    width, height = original.size
    cropped = original.crop((width * 0.2, height * 0.2, width * 0.8, height * 0.8))
    cropped = cropped.resize((width, height))
    cropped.save(f"{output_dir}/08_cropped.jpg")
    augmentations.append(cropped)

    # 7. 缩放
    print("7. 生成缩放版本...")
    scaled = original.resize((int(width * 0.8), int(height * 0.8)))
    scaled = scaled.resize((width, height))
    scaled.save(f"{output_dir}/09_scaled.jpg")
    augmentations.append(scaled)

    # 8. 添加噪点
    print("8. 生成添加噪点版本...")
    import numpy as np
    noisy = original.copy()
    np_img = np.array(noisy)
    noise = np.random.normal(0, 30, np_img.shape).astype(np.int16)
    np_img = np.clip(np_img + noise, 0, 255).astype(np.uint8)
    noisy = Image.fromarray(np_img)
    noisy.save(f"{output_dir}/10_noisy.jpg")
    augmentations.append(noisy)

    print(f"\n✓ 已生成 {len(augmentations)} 张增强图片到 {output_dir}/ 目录\n")

    return original, augmentations


# 4. 计算所有增强版本的相似度
def evaluate_similarities(original, augmentations, output_dir="augmented"):
    """计算原图与所有增强版本的相似度"""

    # 提取原图描述子
    desc_original = get_descriptor(original)

    results = []

    # 计算每个增强版本的相似度
    for i, aug in enumerate(augmentations, 1):
        desc_aug = get_descriptor(aug)
        similarity = compare_images(desc_original, desc_aug)

        results.append({
            'index': i,
            'similarity': similarity,
            'is_copy': similarity > 0.75
        })

    # 排序（按相似度从高到低）
    results.sort(key=lambda x: x['similarity'], reverse=True)

    return results


# 5. 打印结果
def print_results(results):
    """打印相似度结果"""
    print("\n" + "=" * 60)
    print("相似度测试结果")
    print("=" * 60)
    print(f"{'排名':<6} {'相似度':<12} {'判断':<15} {'说明'}")
    print("-" * 60)

    for i, r in enumerate(results, 1):
        is_copy_str = "✓ 是拷贝" if r['is_copy'] else "✗ 不是拷贝"
        # 添加星级评价
        if r['similarity'] > 0.85:
            stars = "★★★★★"
        elif r['similarity'] > 0.75:
            stars = "★★★★☆"
        elif r['similarity'] > 0.6:
            stars = "★★★☆☆"
        elif r['similarity'] > 0.4:
            stars = "★★☆☆☆"
        else:
            stars = "★☆☆☆☆"

        print(f"{i:<6} {r['similarity']:.4f}   {is_copy_str:<15} {stars}")

    print("=" * 60)

    # 统计
    copy_count = sum(1 for r in results if r['is_copy'])
    print(f"\n统计:")
    print(f"  - 总测试数量: {len(results)}")
    print(f"  - 识别为拷贝: {copy_count}")
    print(f"  - 拷贝率: {copy_count / len(results) * 100:.1f}%")
    print(f"  - 平均相似度: {sum(r['similarity'] for r in results) / len(results):.4f}")
    print(f"  - 最高相似度: {results[0]['similarity']:.4f}")
    print(f"  - 最低相似度: {results[-1]['similarity']:.4f}")

    # 推荐阈值
    print("\n推荐阈值:")
    print("  - 高精度(90%): > 0.75")
    print("  - 保守策略: > 0.85")
    print("  - 高召回: > 0.60")


# 6. 主函数
def main():
    # 请修改这里为你的狗的照片路径
    image_path = "self_dataset/dog2.jpeg"  # 替换成你的图片路径

    # 检查图片是否存在
    if not os.path.exists(image_path):
        print(f"错误: 找不到图片 {image_path}")
        print("请将你的狗的照片重命名为 'dog.jpg' 放在当前目录，或修改代码中的路径")
        return

    print(f"处理图片: {image_path}\n")

    # 生成增强版本
    original, augmentations = generate_augmentations(image_path)

    # 评估相似度
    print("计算相似度...")
    results = evaluate_similarities(original, augmentations)

    # 打印结果
    print_results(results)

    print("\n✓ 所有增强图片已保存到 'augmented/' 文件夹")
    print("你可以打开查看这些图片的视觉效果")


if __name__ == "__main__":
    main()