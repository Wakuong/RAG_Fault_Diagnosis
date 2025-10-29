# 🤖🏭 Intelligent-Fault-Diagnosis  
**RAG 与 2D-CNN+Transformer 双引擎**机械故障诊断 Web 系统  
| 提问即答 | 上传即诊 | 离线可用 |

---

## 🚀 一键体验
| 步骤    | 命令                                                         |
| ------- | ------------------------------------------------------------ |
| 1. 克隆 | `git clone https://github.com/YOUR_NAME/Intelligent-Fault-Diagnosis.git` |
| 2. 进入 | `cd Intelligent-Fault-Diagnosis`                             |
| 3. 装包 | `pip install -r requirements.txt`                            |
| 4. 运行 | `python app_optimized.py`                                    |
| 5. 打开 | 浏览器自动弹出 http://localhost:7860                         |

&gt; 第一次会下载embedding模型（~50 MB）与CNN权重（见下），耐心等待即可。

---

## 📦 依赖明细
* Python ≥ 3.8（64 位）
* 操作系统：Windows / macOS / Linux 均可

---

## 🔑 可选环境变量
若需用自己的数据库或 OpenAI：
```bash
# Linux / macOS
export DB_PASSWORD="your_mysql_pwd"
export OPENAI_API_KEY="sk-xxx"

# Windows PowerShell
setx DB_PASSWORD "your_mysql_pwd"
setx OPENAI_API_KEY "sk-xxx"
```

## 📁 项目目录速览

Intelligent-Fault-Dagnosis/  
├── 📂 three_day/               # 核心模块（第3天）
│   ├── check_database.py       # 数据库状态检查
│   ├── database_fixed.py       # MySQL连接封装
│   ├── knowledge_retriever_fixed.py  # 知识检索器
│   ├── rag_engine_fixed.py     # RAG问答引擎
│   └── test_rag_fixed.py       # 快速测试脚本
│
├── 📂 seven_sixth_day/               # 整合：CNN信号诊断
│   ├── test_files/             # 标准测试振动信号（.mat）

│   ├── sixth_day/             # 核心模块（第六天）
│   └── inference_engine.py     # 2D-CNN+Transformer推理核心（权重外置）

│   └── balanced_cnn_transformer_final.pth     # 2D-CNN+Transformer模型权重

│   ├── test_cnn_model.py       # CNN单元测试入口
│   ├── app_optimized.py        # Web主程序（RAG+CNN双引擎）
│   ├── optimized_model_loader.py     # 模型单例+缓存
│   ├── optimized_rag_engine.py       # 带缓存的RAG引擎
│   └── optimized_retriever.py        # 预计算向量检索
│
├── requirements.txt            # 最小依赖列表
├── README.md                   # 使用说明
└── .gitignore                  # 大文件/密钥忽略规则

## | 功能       | 描述                                |
| -------- | --------------------------------- |
| 💬 智能问答  | 基于 RAG 的故障知识问答，0.1 ~ 0.5 s        |
| 🔍 信号诊断  | 上传 `.mat` 振动信号 → CNN 预测故障类型 + 置信度 |
| 📊 知识库浏览 | 可查看/刷新故障知识表                       |
| 📈 性能监控  | 实时显示查询次数、平均响应时间                   |