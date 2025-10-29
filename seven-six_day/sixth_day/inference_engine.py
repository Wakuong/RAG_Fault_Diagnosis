# sixth_day/inference_engine.py
import torch
import numpy as np
import os
import sys
sys.path.append(os.path.dirname(__file__))

from scipy.io import loadmat
import h5py
from preprocess import SignalDataset

# 1. 同时导入两种架构
from cnn_model import CNN1D
from cnn_transformer_model import CNNTransformerSignalModel   # <- 新增

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class CNNInferenceEngine:
    def __init__(self, model_path="sixth_day/balanced_cnn_transformer_final.pth", input_length=2048):
        self.input_length = input_length
        self.model = self._load_model(model_path)
        self.model.eval()

    def _load_model(self, model_path):
        checkpoint = torch.load(model_path, map_location=device)

        # 🔍 打印实际包含的 key 列表（前 3 个即可）
        print("🔍 权重文件顶层 key 列表：", list(checkpoint.keys())[:3])

        # 1. 先取出真正的模型权重
        if "model_state_dict" in checkpoint:
            state = checkpoint["model_state_dict"]
        else:
            state = checkpoint

        # 2. 再判断架构
        if "cnn1.weight" in state:
            print("✅ 检测到 CNN-Transformer 架构")
            model = CNNTransformerSignalModel(
                input_channels=1,
                num_classes=4,
                cnn_filters=32,
                transformer_dim=128,
                num_heads=4,
                num_transformer_layers=2
            ).to(device)
            model.load_state_dict(state)
            print("✅ CNN-Transformer 混合模型加载成功")
        else:
            print("⚠️ 走旧 CNN1D 分支")
            model = CNN1D(num_classes=4).to(device)
            model.load_state_dict(state)
            print("✅ 旧 CNN1D 模型加载成功")
        return model

    # 3. 其余代码不变，直接复用
    def _load_mat_signal(self, file_path):
        try:
            mat = loadmat(file_path)
            for key in mat:
                if "DE" in key:
                    return mat[key].ravel()
        except ValueError:
            with h5py.File(file_path, 'r') as f:
                for key in f.keys():
                    if "DE" in key:
                        return f[key][()].ravel()
        raise ValueError("未找到DE通道数据")

    def _preprocess_signal(self, signal):
        if len(signal) < self.input_length:
            raise ValueError("信号长度不足")
        signal = signal[:self.input_length]
        signal = (signal - np.mean(signal)) / np.std(signal)
        return signal

    def predict(self, file_path):
        signal = self._load_mat_signal(file_path)
        signal = self._preprocess_signal(signal)
        input_tensor = torch.tensor(signal, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            output = self.model(input_tensor)
            prob = torch.softmax(output, dim=1)
            pred = torch.argmax(prob, dim=1).item()
            confidence = prob[0][pred].item()

        label_map = {0: "正常", 1: "内圈故障", 2: "外圈故障", 3: "滚动体故障"}
        return {
            "预测故障类型": label_map[pred],
            "置信度": round(confidence, 4),
            "原始输出": output.cpu().numpy().tolist()
        }