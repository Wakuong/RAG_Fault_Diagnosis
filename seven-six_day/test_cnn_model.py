# sixth_day/test_cnn_model.py

import os
from sixth_day.inference_engine import CNNInferenceEngine

# 标准测试文件（必须放在 sixth_day/test_files/ 目录下）
test_files = {
    "正常": "test_files/normal_0_97.mat",
    "内圈故障": "test_files/12k_Drive_End_IR007_0_105.mat",
    "外圈故障": "test_files/12k_Drive_End_OR021@6_0_234.mat",
    "滚动体故障": "test_files/12k_Drive_End_B007_0_118.mat"
}

def run_test():
    engine = CNNInferenceEngine()
    print("🔍 CNN 模型标准测试结果\n" + "="*50)
    for true_label, file_path in test_files.items():
        if not os.path.exists(file_path):
            print(f"⚠️ 文件缺失: {file_path}")
            continue
        try:
            result = engine.predict(file_path)
            pred_label = result["预测故障类型"]
            confidence = result["置信度"]
            status = "✅ 正确" if pred_label == true_label else "❌ 错误"
            print(f"{status} | 真实: {true_label} | 预测: {pred_label} | 置信度: {confidence:.4f}")
        except Exception as e:
            print(f"❌ 报错: {true_label} -> {e}")
    print("="*50)

if __name__ == "__main__":
    run_test()