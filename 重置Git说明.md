# Git 重置说明

由于 PowerShell 在处理中文路径时存在问题，请按照以下步骤在 **Git Bash** 中执行：

## 步骤 1：打开 Git Bash
在项目目录 `E:\AI\AI课程-光环\作业\2 图像分类作业\1 猫狗分类\Kaggle_Dogs_vs_Cats_PyTorch` 中右键，选择 "Git Bash Here"

## 步骤 2：删除现有的 Git 仓库（如果存在）
```bash
# 删除项目目录中的 .git 文件夹
rm -rf .git

# 删除用户主目录中错误创建的 .git 文件夹（如果存在）
rm -rf ~/.git
```

## 步骤 3：重新初始化 Git 仓库
```bash
# 确保在项目目录中
cd "E:/AI/AI课程-光环/作业/2 图像分类作业/1 猫狗分类/Kaggle_Dogs_vs_Cats_PyTorch"

# 初始化 Git 仓库
git init

# 检查状态（应该只显示项目文件，不包含用户主目录的文件）
git status
```

## 步骤 4：验证 .gitignore 是否生效
```bash
# 检查 .gitignore 文件是否存在
ls -la .gitignore

# 添加文件（.gitignore 应该自动忽略大文件）
git add .

# 查看将要提交的文件（应该不包含 .pth、.mp4、data/train/ 等大文件）
git status
```

## 步骤 5：提交更改
```bash
git commit -m "初始提交：项目代码和文档"
```

## 注意事项
- 如果 `git status` 仍然显示用户主目录的文件，说明 Git 仓库仍在错误的位置
- 确保执行 `git init` 时，当前目录是项目根目录
- 可以使用 `pwd` 命令确认当前目录

