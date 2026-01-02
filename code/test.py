"""
测试集预测脚本
对 test1 文件夹的图片进行预测，给出预测标签，保存预测结果拼图
"""
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import os
from torch.autograd import Variable
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
# 解决中文字体显示问题
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial']  # 支持中文显示
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
import random
import csv

from models import resnet101
from dataset import DogCat

def main():
    parser = argparse.ArgumentParser(description='Predict on test set (test1 folder)')
    parser.add_argument('--num_workers', type=int, default=0, help='Number of data loading workers')
    parser.add_argument('--batchSize', type=int, default=64, help='Batch size')
    parser.add_argument('--gpu', type=str, default='0', help='GPU ID (use -1 for CPU)')
    parser.add_argument('--model_path', type=str, default='../results/best_model.pth', help='Path to model weights')
    parser.add_argument('--num_samples', type=int, default=8, help='Number of samples for visualization (at least 6-8, default: 8)')
    parser.add_argument('--test_dir', type=str, default='../data/test1', help='Test directory')
    opt = parser.parse_args()
    print("="*60)
    print("测试集预测脚本")
    print("="*60)
    print(opt)

    # 自动选择设备
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu
    print(f"Using device: {device}")

    # 数据变换
    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    # 用于可视化原始图片的transform（不归一化）
    transform_vis = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    # 加载测试集
    print(f"\n加载测试集: {opt.test_dir}")
    testset = DogCat(opt.test_dir, transform=transform_test, train=False, test=True)
    testloader = torch.utils.data.DataLoader(testset, batch_size=opt.batchSize, shuffle=False, num_workers=opt.num_workers)
    print(f"测试集大小: {len(testset)}")

    # 加载模型
    model = resnet101(pretrained=True)
    model.fc = nn.Linear(2048, 2)

    # 检查模型文件是否存在，优先使用 best_model.pth
    if not os.path.exists(opt.model_path):
        # 如果默认的 best_model.pth 不存在，尝试使用 model.pth
        if opt.model_path == '../results/best_model.pth':
            print(f"警告: 最佳模型文件 {opt.model_path} 不存在，尝试使用 ../results/model.pth")
            if os.path.exists('../results/model.pth'):
                opt.model_path = '../results/model.pth'
                print(f"已切换到: {opt.model_path}")
            else:
                raise FileNotFoundError(f"找不到模型文件: ../results/best_model.pth 或 ../results/model.pth")
        else:
            raise FileNotFoundError(f"找不到指定的模型文件: {opt.model_path}")

    print(f"加载模型权重: {opt.model_path}")
    model.load_state_dict(torch.load(opt.model_path, map_location=device))
    model = model.to(device)
    model.eval()

    # ========== 1. 对测试集进行预测 ==========
    print("\n" + "="*60)
    print("开始对测试集进行预测...")
    
    results = []
    all_predictions = []
    all_probs_list = []
    all_ids = []

    with torch.no_grad():
        for batch_idx, (image, label_id) in enumerate(testloader):
            image = Variable(image.to(device))
            out = model(image)
            probs = torch.softmax(out, dim=1)
            _, predicted = torch.max(out.data, 1)
            
            predicted_list = predicted.cpu().numpy().tolist()
            label_id_list = label_id.numpy().tolist()
            probs_list = probs.cpu().numpy().tolist()
            
            # 保存预测结果
            for i, (img_id, pred) in enumerate(zip(label_id_list, predicted_list)):
                results.append([img_id, pred])
                all_predictions.append(pred)
                all_probs_list.append(probs_list[i])
                all_ids.append(img_id)
            
            if (batch_idx + 1) % 10 == 0:
                print(f"已处理 {batch_idx + 1}/{len(testloader)} batches ({len(results)}/{len(testset)} 样本)")

    print(f"\n预测完成！共处理 {len(results)} 张图片")
    
    # 统计预测结果
    num_cats = sum(1 for p in all_predictions if p == 0)
    num_dogs = sum(1 for p in all_predictions if p == 1)
    print(f"预测为猫 (Cat): {num_cats} 张 ({num_cats/len(results)*100:.2f}%)")
    print(f"预测为狗 (Dog): {num_dogs} 张 ({num_dogs/len(results)*100:.2f}%)")

    # 保存预测结果到CSV
    results_dir = '../results/logs'
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, 'test_predictions.csv')
    
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        csv_writer = csv.writer(f, delimiter=',')
        csv_writer.writerow(['id', 'label'])
        for img_id, pred in results:
            csv_writer.writerow([img_id, pred])
    
    print(f"\n预测结果已保存到: {csv_path}")

    # ========== 2. 生成预测结果拼图 ==========
    print("\n" + "="*60)
    print("生成测试集预测结果拼图...")

    # 先随机选择8张图片的索引（基于已有的预测结果）
    num_figures = max(6, opt.num_samples)
    num_figures = min(num_figures, len(all_ids))
    
    print(f"从 {len(all_ids)} 张图片中随机选择 {num_figures} 张进行可视化...")
    
    # 根据预测结果分类索引（确保有猫有狗）
    cat_indices = [i for i, p in enumerate(all_predictions) if p == 0]
    dog_indices = [i for i, p in enumerate(all_predictions) if p == 1]
    
    selected_indices = []
    if len(cat_indices) > 0 and len(dog_indices) > 0:
        # 至少选择 4 张猫和 4 张狗
        num_cats = min(4, len(cat_indices), num_figures // 2)
        num_dogs = min(4, len(dog_indices), num_figures // 2)
        selected_indices.extend(random.sample(cat_indices, num_cats))
        selected_indices.extend(random.sample(dog_indices, num_dogs))
        
        # 如果还需要更多，随机选择剩余的
        remaining = num_figures - len(selected_indices)
        if remaining > 0:
            remaining_indices = [i for i in range(len(all_ids)) if i not in selected_indices]
            if len(remaining_indices) >= remaining:
                selected_indices.extend(random.sample(remaining_indices, remaining))
            else:
                selected_indices.extend(remaining_indices)
    else:
        # 如果没有足够的猫或狗，就随机选择
        selected_indices = random.sample(range(len(all_ids)), num_figures)
    
    selected_indices = sorted(selected_indices[:num_figures])  # 排序以便按顺序加载
    print(f"已选择图片索引: {selected_indices}")
    
    # 重新加载测试集，这次不进行归一化（用于显示原始图片）
    testset_vis = DogCat(opt.test_dir, transform=transform_vis, train=False, test=True)
    
    # 只加载选中的图片
    selected_images = []
    selected_predictions = []
    selected_probs = []
    selected_ids = []
    
    print("加载选中的图片并进行预测...")
    with torch.no_grad():
        for idx in selected_indices:
            # 获取对应的图片和ID
            image, img_id = testset_vis[idx]
            image_tensor = Variable(image.unsqueeze(0).to(device))  # 添加batch维度
            out = model(image_tensor)
            probs = torch.softmax(out, dim=1)
            _, predicted = torch.max(out.data, 1)
            
            # 反归一化图片用于显示
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            image_denorm = image * std + mean
            image_denorm = torch.clamp(image_denorm, 0, 1)
            
            selected_images.append(image_denorm.cpu())
            selected_predictions.append(predicted.cpu().item())
            selected_probs.append(probs.cpu().numpy()[0])
            selected_ids.append(img_id)
    
    # 转换为tensor
    test_selected_images = torch.stack(selected_images)
    test_selected_predictions = selected_predictions
    test_selected_probs = selected_probs
    test_selected_ids = selected_ids

    # 创建可视化网格
    num_cols = 4
    num_rows = (num_figures + num_cols - 1) // num_cols

    fig, axes = plt.subplots(num_rows, num_cols, figsize=(16, 4 * num_rows))
    if num_figures == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    class_names = ['Cat', 'Dog']

    for idx in range(num_figures):
        ax = axes[idx]
        img = test_selected_images[idx].permute(1, 2, 0).numpy()
        pred = test_selected_predictions[idx]
        prob = test_selected_probs[idx]
        img_id = test_selected_ids[idx]
        
        ax.imshow(img)
        ax.axis('off')
        
        # 显示预测结果和置信度
        pred_class = class_names[pred]
        confidence = prob[pred] * 100
        cat_prob = prob[0] * 100
        dog_prob = prob[1] * 100
        
        # 根据预测类别选择颜色（猫=绿色，狗=蓝色）
        color = 'green' if pred == 0 else 'blue'
        # 格式化标题：显示图片ID、预测类别、置信度和各类别概率
        title = f"ID: {img_id}\nPred: {pred_class}\nConf: {confidence:.1f}%\nCat: {cat_prob:.1f}%  Dog: {dog_prob:.1f}%"
        ax.set_title(title, fontsize=11, color=color, fontweight='bold', pad=10, family='sans-serif')

    # 隐藏多余的子图
    for idx in range(num_figures, len(axes)):
        axes[idx].axis('off')

    plt.suptitle(f'Test Set Predictions (test1 folder) - Model: {os.path.basename(opt.model_path)}', 
                 fontsize=16, fontweight='bold', y=0.995, family='sans-serif')
    plt.tight_layout(rect=[0, 0, 1, 0.99])

    # 保存到 results/figures/ 目录
    results_fig_dir = '../results/figures'
    os.makedirs(results_fig_dir, exist_ok=True)
    figure_path = os.path.join(results_fig_dir, 'test_predictions.png')
    plt.savefig(figure_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"✓ 测试集预测结果拼图已保存到: {figure_path}")
    print(f"  包含 {num_figures} 张图片（ID: {', '.join(map(str, test_selected_ids[:10]))}{'...' if len(test_selected_ids) > 10 else ''}）")

    # 统计信息
    num_cats_pred = sum(1 for p in test_selected_predictions if p == 0)
    num_dogs_pred = sum(1 for p in test_selected_predictions if p == 1)
    print(f"  预测为猫: {num_cats_pred} 张, 预测为狗: {num_dogs_pred} 张")
    print("="*60)
    print("测试集预测完成！")
    print("="*60)

if __name__ == '__main__':
    main()
