# 操作文档

项目结构

```text
项目根目录/
├── code/                          # 代码
│   ├── train.py                   # 训练脚本
│   ├── test.py                    # 测试/推理脚本
│   ├── dog_rename.py              # 训练集重命名工具（首次准备数据用）
│   ├── dataset.py                 # 数据集加载与划分
│   ├── models.py                  # 模型定义（ResNet 系列）
│   ├── requirements.txt           # 依赖列表
│   └── README.md                  # 代码使用说明
├── data/                          # 数据（需自行下载）
│   ├── README.md                  # 数据下载与放置说明
│   ├── train/                     # 训练集
│   └── test1/                     # 测试集
├── results/                       # 训练/推理输出与素材
│   ├── best_model.pth             # 最佳模型权重
│   ├── figures/                   # 项目截图（训练/验证、预测可视化）
│   │   ├── 1-TensorBoard_Train_Results.png
│   │   ├── 1-Train.png
│   │   ├── 1-Validation_Confusion Matrix.png
│   │   ├── 1-Validation_Smaples.png
│   │   ├── 2-test_predictions.png
│   │   └── 2-Test.png
│   ├── logs/                      # 训练与预测日志
│   │   ├── tensorboard/
│   │   │   └── train/
│   │   │       └── events.out.tfevents.*
│   │   └── test_predictions.csv
│   ├── samples/                   # 预测结果截图
│   │   └── test_predictions.png
│   └── video/                     # 项目演示视频
│       └── Cat or Dog_ Image Classification Challenge.mp4
├── doc/                           # 文档
│   └── 操作文档.md
└── PROJECT_STRUCTURE.md           # 项目结构说明
```

## 1. 运行环境

- 操作系统：Windows 11
- Python：3.12（Anaconda base）
- 深度学习框架：PyTorch 2.9.1，TorchVision 0.24.1
- GPU：可选。CPU 可运行；若有 NVIDIA GPU（如 RTX 3060 12GB），会自动使用 CUDA，否则自动回退到 CPU。

## 2. 依赖安装

```bash
cd code
pip install -r requirements.txt
```

- 已包含：torch、torchvision、numpy、matplotlib、Pillow、scikit-learn、tensorboard。
- 无额外特殊依赖。

## 3. 数据准备

1) 从 Kaggle 下载竞赛数据（([Dogs vs. Cats | Kaggle](https://www.kaggle.com/competitions/dogs-vs-cats/data)）。  
2) 解压后得到 `train/` 和 `test1/` 两个文件夹。训练集包含25,000张狗和猫的图片，用于训练算法，预测test1测试集的标签（1=狗，0=猫）。  
3) 将它们放到项目根目录的 `data/` 下，结构示例：

```text
项目根目录/
├── data/
│   ├── train/   # 25,000 张训练图片
│   └── test1/   # 12,500 张测试图片
```

代码已使用相对路径，无需额外配置；如需自定义路径，可通过命令行参数 `--test_dir` / 修改 `data/` 位置自行适配。

> **重要：数据重命名步骤**  
> 如遇到原始 `train` 目录中狗类文件命名不一致，可先运行一次重命名脚本（仅需首次准备数据时执行）：
>
> ```bash
> cd code
> python dog_rename.py
> ```
>
> **作用说明**：`dog_rename.py` 会将 `train` 训练集中所有狗类图片的文件名统一重命名为 `dog.数字.jpg` 格式（从 `dog.12500.jpg` 开始递增）。
>
> 这样做的目的是：
>
> - 统一狗类数据的标签名称格式，与猫类图片的 `cat.数字.jpg` 命名规范保持一致
> - 确保数据集加载时能正确识别和排序图片文件
> - 避免因命名不统一导致的读取错误
>
> 注意：此脚本会直接修改文件系统中的文件名，请确保已备份原始数据。

### 数据集划分与样本数量

- 默认划分：运行code/dataset.py，代码内置 7:3 划分（训练:验证）。  
  - 训练集约 17,500 张（猫约 8,750，狗约 8,750）  
  - 验证集约 7,500 张（猫约 3,750，狗约 3,750）  
  数据本身猫/狗各 12,500 张，划分后类别保持平衡。
- 如需 8:2 划分，可在 `code/dataset.py` 中将 `0.7` 改为 `0.8`（两处：训练集切分和验证集切分），即可得到训练集约 20,000 张、验证集约 5,000 张，猫/狗仍保持近似平衡（取决于随机打乱）。

## 4. 训练命令与流程

### 模型架构说明

- **神经网络模型类型**：ResNet-101（残差网络，101层深度）
- **预训练模型**：使用 ImageNet 预训练的 ResNet-101 权重（`pretrained=True`）
- **迁移学习策略**：**全部微调（Fine-tuning）**
  - 将预训练模型的最后一层全连接层（原 1000 类）替换为 2 类分类层（猫/狗）
  - 所有网络层参数均参与训练，未冻结任何层
  - 优化器更新整个模型的所有参数，包括预训练的卷积层和新的分类层
  - 这种方式能够充分利用预训练特征，同时针对猫狗分类任务进行端到端优化

### 训练命令

示例命令（在项目根目录下执行）：

```bash
cd code
python train.py --num_workers 0 --nepoch 10 --batchSize 64 --log_dir ../results/logs/tensorboard/train
```

- 图像预处理与数据增强：
  - 训练集：`Resize(256,256)` → `RandomCrop(224,224)` → `RandomHorizontalFlip()` → `ToTensor()` → `Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])`
  - 验证/测试：`Resize(224,224)` → `ToTensor()` → 同样的 `Normalize`
  - 可视化：`Resize(224,224)` → `ToTensor()`（不做归一化，便于展示原图）
  - 如需更强增强，可考虑在训练变换中添加 `ColorJitter`、`RandomRotation` 或 `AutoAugment`。

- 训练超参数（默认）：
  - 批大小 batchSize=64
  - 训练轮数 nepoch=10（早停开启，可能提前结束）
  - 优化器：SGD（momentum=0.9，weight_decay=5e-4）
  - 学习率 lr=0.001，调度：StepLR(step_size=3)
  - 早停：patience=2，min_delta=0.001，监控验证损失
  - Windows 建议 `--num_workers 0` 以避免多进程问题。

- 关键输出：
  - 最佳模型：`../results/best_model.pth`
  - 最后模型：`../results/model.pth`
  - TensorBoard 日志：`../results/logs/tensorboard/train/`
  - 训练/验证指标会写入 TensorBoard，可用 `tensorboard --logdir results/logs/tensorboard/train` 查看（在项目根目录运行）。
- 早停：默认启用，验证损失无改善将提前停止。
- Windows 建议 `--num_workers 0` 以避免多进程问题（示例命令已给出）。

## 5. 测试 / 推理

批量预测测试集并生成可视化：

```bash
cd code
python test.py --model_path ../results/best_model.pth --test_dir ../data/test1 --num_samples 8
```

- 输出：
  - 预测结果 CSV：`../results/logs/test_predictions.csv`（包含 id 和预测标签）
  - 预测可视化拼图：`../results/figures/2-test_predictions.png`（同时保留 `samples/test_predictions.png` 便于报告插图）
  - 终端打印整体猫/狗预测数、置信度等信息
- 若想更换模型文件，修改 `--model_path` 指向你的权重。

（如需对单张图片推理，可将图片放入单独文件夹，复用 `test.py --test_dir <folder>`。当前脚本按文件名顺序读取并输出 CSV 与拼图。）

## 6. 预期结果与常见问题

- 预期验证集表现：在默认设置下，验证准确率可达 ~99%（实际取决于硬件与随机种子）。
- 常见问题：
  1) **CUDA 不可用 / 报 “Torch not compiled with CUDA enabled”**  
     - 解决：无需改代码，脚本会自动回退到 CPU；如需 GPU，请安装匹配 CUDA 版本的 PyTorch。
  2) **Windows 多进程 DataLoader 报错**  
     - 解决：将 `--num_workers` 设为 `0`（示例命令已给出）。
  3) **路径错误/文件未找到**  
     - 确认数据放在 `data/train` 与 `data/test1`；训练命令在 `code/` 目录执行；模型路径使用 `../results/best_model.pth`。

## 7. 训练输出的指标

- 训练阶段：训练损失、训练准确率（epoch 级；batch 级损失也记录）

- 验证阶段：验证损失、验证准确率、最佳验证准确率

- 训练后评估（验证集）：Accuracy、Precision（weighted & per-class）、Recall（weighted & per-class）、F1（weighted & per-class）、混淆矩阵

- 可视化：TensorBoard 中的损失/准确率曲线、混淆矩阵、随机样本预测可视化

- 输出文件：

  `../results/best_model.pth`
  
  `../results/logs/tensorboard/train/`
  
  `../results/logs/test_predictions.csv`
  
  `../results/figures/`（训练/验证曲线、混淆矩阵、预测截图）
  
  ![1-Train](..\results\figures\1-Train.png)
  
  ![1-TensorBoard_Train_Results](..\results\figures\1-TensorBoard_Train_Results.png)
  
  ![1-Validation_Confusion Matrix](..\results\figures\1-Validation_Confusion Matrix.png)
  
  ![1-Validation_Smaples](..\results\figures\1-Validation_Smaples.png)
  
  ![2-Test](..\results\figures\2-Test.png)
  
  ![2-test_predictions](..\results\figures\2-test_predictions.png)
  
  `../results/samples/test_predictions.png`
  
  `../results/video/Cat or Dog_ Image Classification Challenge.mp4`

## 8. 简要分析与改进建议

1) 过拟合/欠拟合：默认设置下验证准确率可达 ~99%，训练与验证曲线接近，未明显欠拟合；早停已降低过拟合风险。  
2) 数据增强有效性：随机裁剪与水平翻转能提升泛化，避免模型记住固定构图；若需更强正则，可考虑加入 `ColorJitter`、`RandomRotation`、`AutoAugment`。  
3) 模型容量：ResNet-101 深度较大，特征充分；若追求速度可换 ResNet-50，若追求极致精度可尝试 ConvNeXt/ViT（需相应预训练）。  
4) 学习率与调度：当前 lr=0.001 + StepLR(step_size=3) 稳健，可尝试 Warmup+Cosine、AdamW 或更长训练轮数配合早停。  
5) 进一步提升：更强数据增强、更大 batch、混合精度训练（amp）、K 折验证以稳健评估；或在验证集上调参（如更小/更大 lr）寻找更优点。
