# 🏥 医疗咨询对话系统

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0-orange.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-4.40.1-green.svg)](https://huggingface.co/docs/transformers)
[![Gradio](https://img.shields.io/badge/Gradio-6.9.0-red.svg)](https://gradio.app/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**基于Qwen2.5-1.5B的智能医疗咨询对话系统**

[功能特性](#-功能特性) • [快速开始](#-快速开始) • [使用指南](#-使用指南) • [常见问题](#-常见问题) • [贡献指南](#-贡献指南)

</div>

---

## 📋 目录

- [项目简介](#-项目简介)
- [功能特性](#-功能特性)
- [系统架构](#-系统架构)
- [系统要求](#-系统要求)
- [安装步骤](#-安装步骤)
- [快速开始](#-快速开始)
- [使用指南](#-使用指南)
- [配置说明](#-配置说明)
- [API文档](#api文档)
- [常见问题](#-常见问题)
- [性能优化](#-性能优化)
- [故障排除](#-故障排除)
- [贡献指南](#-贡献指南)
- [许可证](#-许可证)
- [联系方式](#-联系方式)

---

## 🎯 项目简介

医疗咨询对话系统是一个基于大语言模型的智能医疗咨询平台，通过监督微调（SFT）技术训练Qwen2.5-1.5B模型，提供专业的医疗建议和咨询服务。

### 核心特性

- 🤖 **智能对话**：基于1.5B参数的大语言模型，提供流畅的对话体验
- 🏥 **专业医疗**：经过医疗对话数据微调，提供专业的医疗建议
- 🖥️ **Web界面**：现代化的Gradio界面，支持实时交互
- 📱 **多端支持**：支持桌面端、移动端访问
- 🌐 **远程访问**：支持局域网和互联网访问
- ⚙️ **参数可调**：支持温度、采样范围、长度等参数调整
- 💾 **对话保存**：支持对话历史保存和加载
- 🔄 **模型切换**：支持多个模型检查点切换

### 技术栈

- **基础模型**：Qwen2.5-1.5B
- **训练方法**：SFT + LoRA
- **训练框架**：Transformers + PEFT
- **推理框架**：PyTorch
- **Web框架**：Gradio 6.9.0
- **开发语言**：Python 3.10+

---

## ✨ 功能特性

### 1. 智能对话系统 💬

- **多轮对话**：支持连续对话，记住上下文
- **智能回复**：基于大语言模型的自然语言生成
- **上下文管理**：智能管理对话历史，避免上下文丢失
- **回答优化**：自动去重、格式优化

### 2. 专业医疗咨询 🏥

- **全科医生**：定位为全科医生，覆盖常见疾病
- **专业建议**：提供专业的医疗建议和指导
- **症状分析**：基于症状提供初步诊断建议
- **用药指导**：提供用药建议和注意事项

### 3. Web界面 🖥️

- **现代化设计**：简洁美观的用户界面
- **实时交互**：无需刷新，实时显示对话
- **响应式布局**：适配各种屏幕尺寸
- **多标签页**：对话、说明、免责声明分离

### 4. 参数控制 ⚙️

- **温度控制**：调整回答的创造性和多样性
- **采样范围**：控制生成文本的多样性
- **最大长度**：设置生成回答的最大长度
- **实时调整**：无需重启，实时生效

### 5. 对话管理 📚

- **历史保存**：保存对话历史为JSON格式
- **历史加载**：从JSON文件加载对话历史
- **一键清空**：快速清空对话历史
- **对话导出**：支持导出对话记录

### 6. 模型信息 📊

- **模型详情**：显示模型参数量、训练进度
- **设备信息**：显示当前使用的设备（CPU/GPU）
- **检查点信息**：显示当前使用的检查点
- **性能监控**：实时显示推理状态

### 7. 快速提问 💡

- **预设问题**：提供8个常见医疗问题
- **一键提问**：点击即可快速提问
- **问题分类**：覆盖头痛、感冒、高血压等常见问题

### 8. 分享功能 🌐

- **局域网分享**：支持同一WiFi下的设备访问
- **公共链接**：生成临时公共分享链接
- **跨平台访问**：支持电脑、手机、平板等设备

---

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                      用户界面层                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │  对话界面    │  │  参数设置    │  │  模型信息    │      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                      应用逻辑层                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │  对话管理    │  │  参数控制    │  │  模型加载    │      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                      模型推理层                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │  Qwen2.5-1.5B│  │  LoRA适配器  │  │  Tokenizer   │      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                      基础设施层                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │  PyTorch     │  │  Transformers│  │  Gradio      │      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
└─────────────────────────────────────────────────────────────┘
```

---

## 💻 系统要求

### 最低配置

| 组件 | 要求 |
|------|------|
| **操作系统** | Windows 10+, macOS 10.15+, Linux (Ubuntu 18.04+) |
| **Python** | 3.10+ |
| **内存** | 8GB RAM |
| **存储** | 10GB 可用空间 |
| **网络** | 稳定的互联网连接 |

### 推荐配置

| 组件 | 要求 |
|------|------|
| **操作系统** | Windows 11, macOS 12+, Linux (Ubuntu 20.04+) |
| **Python** | 3.11 |
| **内存** | 16GB RAM |
| **存储** | 20GB 可用空间 |
| **GPU** | NVIDIA GPU (CUDA 11.8+) |
| **显存** | 8GB+ VRAM |

### GPU兼容性

| GPU型号 | CUDA支持 | 推荐度 |
|---------|----------|--------|
| NVIDIA RTX 5080 | 待支持 | ⚠️ |
| NVIDIA RTX 4090 | ✅ | ⭐⭐⭐⭐⭐ |
| NVIDIA RTX 3090 | ✅ | ⭐⭐⭐⭐⭐ |
| NVIDIA RTX 3080 | ✅ | ⭐⭐⭐⭐ |
| NVIDIA RTX 3070 | ✅ | ⭐⭐⭐⭐ |
| NVIDIA RTX 3060 | ✅ | ⭐⭐⭐ |
| NVIDIA GTX 1660 | ✅ | ⭐⭐ |
| 无GPU | CPU模式 | ⭐ |

---

## 📦 安装步骤

### 方法1：使用pip安装（推荐）

#### 1. 克隆仓库

```bash
git clone https://github.com/lin20250122/medical-chatbot.git
cd medical-chatbot
```

#### 2. 创建虚拟环境

```bash
# 使用venv
python -m venv venv

# Windows激活
venv\Scripts\activate

# Linux/macOS激活
source venv/bin/activate
```

#### 3. 安装依赖

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

#### 4. 下载模型

```bash
# 下载基础模型
python download_model.py

# 或手动下载
# 访问：https://huggingface.co/Qwen/Qwen2.5-1.5B
# 下载到：./Qwen2.5-1.5B/
```

### 方法2：使用conda安装

```bash
# 创建conda环境
conda create -n medical-chatbot python=3.11
conda activate medical-chatbot

# 安装依赖
pip install -r requirements.txt
```

### 方法3：使用Docker（推荐用于部署）

```bash
# 构建镜像
docker build -t medical-chatbot .

# 运行容器
docker run -p 7860:7860 medical-chatbot
```

---

## 🚀 快速开始

### 1. 启动系统

```bash
# CPU模式
python medical_chatbot_gui_v2.py

# GPU模式（如果可用）
python medical_chatbot_gui_v2.py --device cuda
```

### 2. 访问界面

打开浏览器访问：
- **本地访问**：http://127.0.0.1:7860
- **局域网访问**：http://YOUR_IP:7860
- **公共链接**：启动后会生成临时链接

### 3. 开始对话

1. 在输入框中输入你的医疗问题
2. 点击"发送"或按Enter键
3. 等待模型生成回答
4. 查看回答并继续对话

### 4. 调整参数

根据需要调整以下参数：
- **创造性**：0.1-1.0（默认0.7）
- **采样范围**：0.1-1.0（默认0.9）
- **最大长度**：128-2048（默认512）

---

## 📖 使用指南

### 基本使用

#### 发送问题

1. 在输入框中输入问题
2. 点击"发送"按钮或按Enter键
3. 等待模型生成回答（CPU模式约30-60秒）

#### 清空对话

点击"清空对话"按钮，清除所有对话历史。

#### 保存对话

点击"保存对话"按钮，将对话历史保存为JSON文件。

#### 加载对话

点击"加载对话"按钮，从JSON文件加载对话历史。

### 参数调整

#### 创造性（Temperature）

控制回答的创造性和多样性：

| 值 | 效果 | 适用场景 |
|----|------|----------|
| 0.1-0.3 | 非常保守，回答稳定 | 需要准确、专业的回答 |
| 0.4-0.6 | 适中，平衡准确性和多样性 | 日常医疗咨询 |
| 0.7-0.9 | 有创意，回答多样 | 需要多种建议的场景 |
| 1.0 | 非常创意，可能不稳定 | 创意生成、头脑风暴 |

#### 采样范围（Top P）

控制生成文本的多样性：

| 值 | 效果 | 适用场景 |
|----|------|----------|
| 0.1-0.5 | 保守，只选择最可能的词 | 需要准确、稳定的回答 |
| 0.6-0.8 | 适中 | 日常使用 |
| 0.9-1.0 | 开放，选择更多样的词 | 需要多样性的场景 |

#### 最大长度（Max Length）

设置生成回答的最大长度：

| 值 | 效果 | 适用场景 |
|----|------|----------|
| 128-256 | 简短回答 | 简单问题、快速咨询 |
| 512 | 中等长度（推荐） | 大多数医疗咨询 |
| 768-1024 | 详细回答 | 复杂问题、需要详细解释 |
| 2048 | 超长回答 | 需要详细指导的场景 |

### 快速提问

点击预设问题快速提问：

1. **头痛怎么办？**
2. **感冒了应该吃什么药？**
3. **高血压患者日常注意事项**
4. **失眠如何改善？**
5. **胃痛可能是什么原因？**
6. **发烧多少度需要就医？**
7. **过敏了怎么办？**
8. **如何预防感冒？**

### 对话管理

#### 上下文管理

系统会自动管理对话历史，避免上下文丢失：

- 最多保留最近5轮对话
- 使用滑动窗口机制
- 自动清空过长的历史

#### 对话保存

保存对话为JSON格式：

```json
{
  "timestamp": "2026-03-13 10:30:00",
  "history": [
    {"role": "user", "content": "头痛怎么办？"},
    {"role": "assistant", "content": "建议先测量血压..."}
  ]
}
```

#### 对话加载

从JSON文件加载对话历史，继续之前的对话。

---

## ⚙️ 配置说明

### 环境变量

创建`.env`文件：

```bash
# 模型配置
MODEL_PATH=./Qwen2.5-1.5B
CHECKPOINT_PATH=./sft_gpu_output_fast/checkpoint-2500

# 设备配置
DEVICE=cpu

# 推理配置
MAX_NEW_TOKENS=256
TEMPERATURE=0.7
TOP_P=0.9
REPETITION_PENALTY=1.5

# Web配置
SERVER_NAME=0.0.0.0
SERVER_PORT=7860
SHARE=true
```

### 命令行参数

```bash
python medical_chatbot_gui_v2.py [OPTIONS]

选项:
  --model-path PATH          模型路径 [default: ./Qwen2.5-1.5B]
  --checkpoint-path PATH     检查点路径 [default: ./sft_gpu_output_fast/checkpoint-2500]
  --device TEXT              设备 (cpu/cuda) [default: cpu]
  --max-new-tokens INTEGER   最大生成token数 [default: 256]
  --temperature FLOAT        温度参数 [default: 0.7]
  --top-p FLOAT              Top-P采样 [default: 0.9]
  --repetition-penalty FLOAT 重复惩罚 [default: 1.5]
  --server-name TEXT         服务器地址 [default: 0.0.0.0]
  --server-port INTEGER      服务器端口 [default: 7860]
  --share BOOLEAN            是否生成分享链接 [default: true]
  --help                     显示帮助信息
```

### 配置文件

创建`config.yaml`：

```yaml
model:
  base_path: "./Qwen2.5-1.5B"
  checkpoint_path: "./sft_gpu_output_fast/checkpoint-2500"
  device: "cpu"

inference:
  max_new_tokens: 256
  temperature: 0.7
  top_p: 0.9
  repetition_penalty: 1.5
  do_sample: true

web:
  server_name: "0.0.0.0"
  server_port: 7860
  share: true
  show_error: true

dialog:
  max_history_length: 5
  max_context_length: 512
```

---

## 📚 API文档

### Python API

```python
from medical_chatbot import MedicalChatbot

# 初始化
chatbot = MedicalChatbot(
    model_path="./Qwen2.5-1.5B",
    checkpoint_path="./sft_gpu_output_fast/checkpoint-2500",
    device="cpu"
)

# 生成回答
response = chatbot.generate_response(
    user_input="头痛怎么办？",
    max_length=256,
    temperature=0.7,
    top_p=0.9
)

print(response)
```

### REST API（可选）

启动REST API服务器：

```bash
python api_server.py
```

API端点：

```bash
# 生成回答
POST /api/chat
Content-Type: application/json

{
  "message": "头痛怎么办？",
  "temperature": 0.7,
  "top_p": 0.9,
  "max_length": 256
}

# 响应
{
  "response": "建议先测量血压...",
  "timestamp": "2026-03-13T10:30:00Z"
}
```

---

## ❓ 常见问题

### 1. 安装问题

**Q: 安装失败怎么办？**

A: 请确保：
- Python版本为3.10+
- pip已更新到最新版本
- 网络连接正常
- 尝试使用国内镜像源

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 2. 模型加载问题

**Q: 模型加载失败怎么办？**

A: 请检查：
- 模型文件是否完整
- 模型路径是否正确
- 内存是否充足
- 设备是否支持

### 3. 推理速度问题

**Q: 推理速度很慢怎么办？**

A: 可以尝试：
- 使用GPU推理
- 减小max_length
- 使用量化模型
- 清空对话历史

### 4. 回答质量问题

**Q: 回答不准确怎么办？**

A: 可以尝试：
- 调整temperature参数
- 调整top_p参数
- 使用更大的模型
- 继续训练模型

### 5. 上下文丢失问题

**Q: 模型记不住之前的对话怎么办？**

A: 可以尝试：
- 增加上下文长度
- 清空对话历史
- 使用滑动窗口
- 保存重要对话

### 6. GPU兼容性问题

**Q: RTX 5080无法使用GPU怎么办？**

A: 当前PyTorch不支持RTX 5080，可以：
- 使用CPU模式
- 使用云平台GPU
- 等待PyTorch更新

### 7. 分享链接问题

**Q: 分享链接无法访问怎么办？**

A: 请检查：
- 网络连接是否正常
- 防火墙是否阻止
- 链接是否过期
- 端口是否开放

---

## ⚡ 性能优化

### 推理优化

#### 1. 使用GPU

```python
chatbot = MedicalChatbot(
    model_path="./Qwen2.5-1.5B",
    checkpoint_path="./sft_gpu_output_fast/checkpoint-2500",
    device="cuda"  # 使用GPU
)
```

#### 2. 模型量化

```python
from transformers import BitsAndBytesConfig

quantization_config = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_threshold=6.0
)

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    quantization_config=quantization_config
)
```

#### 3. 批量推理

```python
# 批量生成回答
responses = chatbot.batch_generate(
    questions=["头痛怎么办？", "感冒了吃什么？"],
    max_length=256
)
```

#### 4. 缓存机制

```python
from functools import lru_cache

@lru_cache(maxsize=100)
def generate_response_cached(user_input, max_length, temperature, top_p):
    return chatbot.generate_response(user_input, max_length, temperature, top_p)
```

### 内存优化

#### 1. 梯度检查点

```python
model.gradient_checkpointing_enable()
```

#### 2. 减小batch size

```python
per_device_train_batch_size=1
gradient_accumulation_steps=16
```

#### 3. 清理缓存

```python
import torch
torch.cuda.empty_cache()
```

### 网络优化

#### 1. 使用CDN

```python
demo.launch(
    server_name="0.0.0.0",
    server_port=7860,
    share=True,
    show_error=True
)
```

#### 2. 压缩传输

```python
demo.launch(
    compress=True,
    enable_queue=True
)
```

---

## 🔧 故障排除

### 问题1：ModuleNotFoundError

**错误信息**：
```
ModuleNotFoundError: No module named 'gradio'
```

**解决方法**：
```bash
pip install gradio
```

### 问题2：CUDA Out of Memory

**错误信息**：
```
RuntimeError: CUDA out of memory. Tried to allocate 2.34 GiB
```

**解决方法**：
1. 减小batch size
2. 增加gradient accumulation
3. 使用gradient checkpointing
4. 使用CPU模式

### 问题3：模型加载失败

**错误信息**：
```
FileNotFoundError: [Errno 2] No such file or directory: './Qwen2.5-1.5B'
```

**解决方法**：
1. 检查模型路径
2. 下载模型文件
3. 确保文件完整

### 问题4：端口被占用

**错误信息**：
```
OSError: [Errno 48] Address already in use
```

**解决方法**：
```bash
# Windows
netstat -ano | findstr :7860
taskkill /PID <PID> /F

# Linux/macOS
lsof -ti:7860 | xargs kill -9
```

### 问题5：网络连接问题

**错误信息**：
```
ConnectionError: Failed to establish a new connection
```

**解决方法**：
1. 检查网络连接
2. 使用代理
3. 使用国内镜像

---

## 🤝 贡献指南

我们欢迎任何形式的贡献！

### 如何贡献

1. Fork本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启Pull Request

### 贡献类型

- 🐛 修复bug
- ✨ 添加新功能
- 📝 改进文档
- 🎨 优化UI/UX
- ⚡ 性能优化
- ✅ 添加测试
- 🌐 国际化

### 代码规范

- 遵循PEP 8代码风格
- 添加适当的注释
- 编写单元测试
- 更新相关文档

### 报告问题

如果发现问题，请：
1. 搜索现有issue
2. 创建新issue
3. 提供详细信息
4. 添加复现步骤

---

## 📄 许可证

本项目采用MIT许可证 - 详见 [LICENSE](LICENSE) 文件

```
MIT License

Copyright (c) 2026 Medical Chatbot

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 📞 联系方式

### 项目维护者

- **姓名**：林秉堃
- **邮箱**：1769540873@qq.com
- **GitHub**：[https://github.com/lin20250122]

### 社区支持

- **GitHub Issues**：[https://github.com/lin20250122/medical-chatbot/issues]
- **GitHub Discussions**：[https://github.com/lin20250122/medical-chatbot/discussions]
- **文档**：[https://github.com/lin20250122/medical-chatbot/wiki]

### 免责声明

⚠️ **重要提示**：

本系统提供的医疗建议仅供参考，不能替代专业医生的诊断和治疗。如有严重症状，请及时就医。

- 本系统不提供诊断服务
- 本系统不提供处方服务
- 本系统不替代专业医疗建议
- 使用本系统产生的任何后果由用户自行承担

---

## 🙏 致谢

感谢以下开源项目和社区的支持：

- [Qwen](https://huggingface.co/Qwen) - 基础模型
- [Transformers](https://github.com/huggingface/transformers) - 训练框架
- [PEFT](https://github.com/huggingface/peft) - 参数高效微调
- [Gradio](https://gradio.app/) - Web界面框架
- [PyTorch](https://pytorch.org/) - 深度学习框架

---

## 📊 项目统计

<div align="center">

![GitHub Stars](https://img.shields.io/github/stars/lin20250122/medical-chatbot?style=social)
![GitHub Forks](https://img.shields.io/github/forks/lin20250122/medical-chatbot?style=social)
![GitHub Issues](https://img.shields.io/github/issues/lin20250122/medical-chatbot)
![GitHub License](https://img.shields.io/github/license/lin20250122/medical-chatbot)

</div>

---

## 🎉 开始使用

现在你已经了解了医疗咨询对话系统的所有功能，快去试试吧！

```bash
# 克隆仓库
git clone https://github.com/yourusername/medical-chatbot.git
cd medical-chatbot

# 安装依赖
pip install -r requirements.txt

# 启动系统
python medical_chatbot_gui_v2.py

# 访问界面
# 打开浏览器访问：http://127.0.0.1:7860
```

**祝您使用愉快！** 🚀

---

<div align="center">

**如果觉得这个项目有帮助，请给个⭐️Star支持一下！**

Made with ❤️ by 林秉堃

</div>
