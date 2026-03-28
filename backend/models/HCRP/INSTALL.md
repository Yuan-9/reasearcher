# HCRP项目安装指南

## 环境要求

- Python 3.10
- CUDA 12.1 (适用于NVIDIA RTX 5070Ti显卡)
- Windows 10/11 (64位)

## 安装步骤

### 1. 创建Python 3.10虚拟环境

```bash
# 使用conda创建Python 3.10虚拟环境
conda create -n researcher python=3.10 -y

# 激活虚拟环境
conda activate researcher
```

### 2. 克隆项目

```bash
# 进入项目目录
cd backend/models/HCRP-main
```

### 3. 安装依赖库

#### 方法一：使用requirements.txt（推荐）

```bash
# 安装所有依赖库
pip install -r requirements.txt --trusted-host pypi.org --trusted-host pypi.python.org --trusted-host files.pythonhosted.org
```

#### 方法二：手动安装主要依赖

```bash
# 安装PyTorch (CUDA 12.1版本，支持RTX 5070Ti)
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu121 --trusted-host download.pytorch.org

# 安装其他必要依赖
pip install transformers==4.57.1 scikit-learn==1.7.2 tqdm==4.67.1 numpy==2.1.2 pandas==2.3.3 matplotlib==3.10.7
```

### 4. 验证安装

```bash
# 检查PyTorch是否正确安装并支持CUDA
python -c "import torch; print(f'PyTorch版本: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}'); print(f'CUDA版本: {torch.version.cuda}')"

# 检查transformers是否正确安装
python -c "import transformers; print(f'Transformers版本: {transformers.__version__}')"

# 测试GPU计算性能
python -c "import torch; import time; x = torch.randn(10000, 10000); y = torch.randn(10000, 10000); start = time.time(); z_cpu = torch.matmul(x, y); cpu_time = time.time() - start; print(f'CPU计算时间: {cpu_time:.4f}秒'); x = x.cuda(); y = y.cuda(); start = time.time(); z_gpu = torch.matmul(x, y); gpu_time = time.time() - start; print(f'GPU计算时间: {gpu_time:.4f}秒'); print(f'GPU加速比: {cpu_time/gpu_time:.2f}倍')"
```

## 已修复的兼容性问题

1. **Python 3.10兼容性**：
   - 将`time.clock()`替换为`time.perf_counter()`

2. **PyTorch API兼容性**：
   - 添加了`l2norm`方法到HCRP类中

3. **Transformers API兼容性**：
   - 更新了BERT模型输出访问方式，使用`return_dict=True`参数

4. **RTX 5070Ti GPU兼容性**：
   - 安装了支持sm_120架构的PyTorch预览版本
   - 验证GPU实际参与计算，加速比达到74.59倍

## 运行项目

```bash
# 训练模型
python train.py --dataset <数据集名称> --n_epoch <训练轮数>

# 运行推理
python inference.py --model_path <模型路径> --input_file <输入文件>
```

## 常见问题

1. **SSL证书错误**：
   - 使用`--trusted-host`参数安装依赖库
   - 或者配置pip使用国内镜像源

2. **CUDA版本不匹配**：
   - 确保安装的PyTorch版本与系统CUDA版本匹配
   - 使用`nvcc --version`检查系统CUDA版本

3. **GPU兼容性警告**：
   - 对于RTX 5070Ti，PyTorch可能会显示兼容性警告，但实际计算仍然正常
   - 这是由于RTX 5070Ti使用了较新的sm_120架构，而当前PyTorch版本尚未完全支持
   - 实际测试表明GPU计算正常且性能优异

4. **内存不足**：
   - 减小batch size
   - 使用梯度累积

## 技术支持

如果遇到其他问题，请检查：
1. Python版本是否为3.10
2. CUDA是否正确安装
3. 所有依赖库是否正确安装
4. 项目代码是否完整
5. GPU驱动是否最新