# 高空摄像头多路图像拼接系统

中科院城市环境研究所委托开发项目：基于深度学习的多路高空摄像头视频流图像拼接系统，解决传统图像拼接方法在复杂场景下精度不足的问题。

## 功能特点

- 基于预训练 ResNet50 特征提取 + 双分支回归网络，分别预测单应性变换参数和 TPS 网格变形参数
- 支持直接线性变换（DLT）、薄板样条变换（TPS）和单应性变换
- 基于 mask 的加权融合，实现多路图像无缝拼接
- 使用 PyTorch 实现端到端训练与推理，支持 CUDA 加速
- 附带多组旋转角度的样例图像与拼接结果

## 目录结构

| 路径 | 说明 |
|------|------|
| `main.py` | 训练入口：加载预训练模型，迭代优化拼接损失并保存最优权重与结果图 |
| `aaa.py` | 批量推理脚本：遍历 `images/` 下的样例目录，输出拼接结果 `1234.jpg` |
| `network.py` | ResNet50 特征提取与双分支回归网络、网格变换与图像拼接实现 |
| `loss.py` | 颜色均衡与 TPS 网格的 L1 拼接损失 |
| `functions.py` | 图像转张量、读取 `config.toml` 等工具函数 |
| `utils/` | DLT、单应性变换、TPS 变换的 PyTorch 实现 |
| `config.toml` | 训练与推理参数配置 |
| `images/0/` | 样例输入图像与拼接结果（其余旋转角度的重复数据集体积较大，未入库） |
| `install_dependencies.py` | 依赖安装脚本 |

## 快速开始

1. 安装依赖：

   ```bash
   python install_dependencies.py
   ```

   或手动安装：

   ```bash
   pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
   pip install opencv-python==4.11.0.86 toml==0.10.2
   ```

2. 准备模型权重：将预训练权重放到 `model/model.pth`（仓库因体积原因未上传 `.pth` 文件）。

3. 训练 / 微调：

   ```bash
   python main.py
   ```

4. 批量推理样例：

   ```bash
   python aaa.py
   ```

## 配置说明

`config.toml` 参数说明：

| 参数名称 | 类型 | 默认值 | 说明 |
|---------|------|--------|------|
| `early_stop_epochs` | 整数 | 8 | 验证损失连续不下降的最大 epoch 数 |
| `pretrained_model_path` | 字符串 | `model/model.pth` | 预训练模型加载路径 |
| `output_image_save_path` | 字符串 | `images/0/` | 拼接结果保存目录 |
| `main_image_path` | 字符串 | `images/0/4.jpg` | 主输入图像路径 |
| `secondary_image_path` | 字符串 | `images/0/123.jpg` | 辅输入图像路径 |
| `image_target_size` | 整数 | 512 | 图像预处理尺寸（正方形边长） |
| `device` | 字符串 | `cuda` | 计算设备：`cpu` / `cuda` |
| `lr` | 浮点数 | 1e-4 | 初始学习率 |
| `scheduler_T_max` | 整数 | 4 | 学习率调度器周期 |
| `new_model_weight_save_path` | 字符串 | `model/new_model.pth` | 微调后权重保存路径 |

## 说明

- `.pth` / `.pt` 模型权重文件体积较大，已通过 `.gitignore` 排除，请自行准备或训练生成。
- 样例图像 `images/0/4.jpg` 为输入原图，`images/0/1234.jpg` 为拼接结果。
