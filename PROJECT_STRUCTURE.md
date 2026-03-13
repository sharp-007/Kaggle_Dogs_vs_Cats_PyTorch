# 项目结构说明

## 目录结构

```text
项目根目录/
├── code/                          # 代码目录
│   ├── train.py                   # 训练脚本
│   ├── test.py                    # 测试脚本
│   ├── dog_rename.py              # 训练集重命名脚本（首次准备数据可用）
│   ├── dataset.py                 # 划分数据集
│   ├── models.py                  # 模型定义（ResNet）
│   ├── requirements.txt           # Python 依赖包
│   └── README.md                  # 代码说明文档
│
├── results/                       # 运行结果与素材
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
│   │   │   └── train/             # TensorBoard 训练过程日志
│   │   │       └── events.out.tfevents.*
│   │   └── test_predictions.csv   # 测试集预测结果
│   ├── samples/                   # 预测结果截图（报告用）
│   │   └── test_predictions.png
│   └── video/                     # 项目演示视频
│       └── Cat or Dog_ Image Classification Challenge.mp4
│
├── doc/                           # 文档目录
│   └── 操作文档.md                # 运行说明（含训练/测试命令、环境依赖）
│
└── data/                          # 数据目录（不包含在提交中）
    ├── README.md                  # 数据下载与放置说明
    ├── train/                     # 训练数据（需自行下载）
    └── test1/                     # 测试数据（需自行下载）
```

## 文件说明

### code/ 目录

- **train.py**: 模型训练脚本，包含训练、验证、评估和可视化功能
- **test.py**: 测试集预测脚本，对测试集进行预测并生成可视化结果
- **dog_rename.py**: 训练集狗类文件批量重命名工具，统一命名格式
- **dataset.py**: 自定义数据集类 `DogCat`，用于加载和处理图像数据
- **models.py**: ResNet 模型定义，包含 ResNet-18/34/50/101/152 的实现
- **requirements.txt**: Python 依赖包列表（基于当前 conda 环境）
- **README.md**: 代码使用说明

### results/ 目录

- **best_model.pth**: 最佳模型权重文件
- **figures/**: 训练/验证曲线、混淆矩阵与预测可视化截图（如 `1-TensorBoard_Train_Results.png`, `1-Validation_Confusion Matrix.png`, `2-test_predictions.png` 等）
- **logs/**:
  - **tensorboard/train/**: TensorBoard 训练日志（包含损失曲线、准确率曲线等）
  - **test_predictions.csv**: 测试集预测结果 CSV 文件
- **samples/**: 预测结果截图（用于报告展示），含 `test_predictions.png`
- **video/**: 项目演示视频，`Cat or Dog_ Image Classification Challenge.mp4`

### doc/ 目录

- 包含操作文档

## 使用说明

### 1. 训练模型

```bash
cd code
python train.py --num_workers 0 --nepoch 10
```

### 2. 测试集预测

```bash
cd code
python test.py --num_workers 0 --num_samples 8
```

### 3. 查看训练过程

```bash
tensorboard --logdir results/logs/tensorboard/train
```

## 注意事项

1. 所有代码文件使用相对路径 `../` 访问项目根目录文件
2. 模型权重保存在 `results/best_model.pth`（最终模型可参考 `results/model.pth` 如存在）
3. TensorBoard 日志保存在 `results/logs/tensorboard/train/`
4. 测试集预测结果保存在 `results/logs/test_predictions.csv`
5. 可视化图片保存在 `results/figures/`（训练/验证与预测截图）与 `results/samples/`
6. 项目演示视频位于 `results/video/`
