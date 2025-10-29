import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
from scipy.io import loadmat
from sklearn import preprocessing
from sklearn.model_selection import StratifiedShuffleSplit
import h5py
from collections import Counter

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SignalDataset(Dataset):
    def __init__(self, data, labels, transform=None):
        """
        自定义数据集类（修改后）
        """
        # ✅ 关键修改：为数据添加通道维度（从 [N, L] → [N, 1, L]）
        self.data = torch.tensor(data, dtype=torch.float32).unsqueeze(1)  # 新增 .unsqueeze(1)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.transform = transform

    def __len__(self):
        """返回数据集的大小"""
        return len(self.data)

    def __getitem__(self, idx):
        """获取索引对应的样本和标签"""
        sample = self.data[idx]
        label = self.labels[idx]
        if self.transform:
            sample = self.transform(sample)
        return sample, label


def load_signal_data(d_path, length=2048, number=1000, normal=True, rate=[0.7, 0.2, 0.1], enc=True, enc_step=28):
    """
    加载并处理信号数据，返回训练集、验证集和测试集.
    :param d_path: 源数据路径
    :param length: 每个样本长度
    :param number: 每类训练样本数
    :param normal: 是否标准化
    :param rate: 训练/验证/测试比例（用于后期划分）
    :param enc: 是否进行数据增强
    :param enc_step: 增强步长
    """

    # 类别映射
    class_mapping = {
        "normal_0_97.mat": 0,
        "12k_Drive_End_IR007_0_105.mat": 1,
        "12k_Drive_End_OR007@6_0_130.mat": 2,
        "12k_Drive_End_B007_0_118.mat": 3
    }

    def load_mat_data(path):
        """加载所有 .mat 文件（兼容 v7.3 格式）"""
        data = {}
        filenames = [f for f in os.listdir(path) if f.endswith('.mat')]
        for file in filenames:
            file_path = os.path.join(path, file)
            try:
                mat_data = loadmat(file_path)
                for key in mat_data:
                    if "DE" in key:
                        data[file] = mat_data[key].ravel()
            except ValueError:
                with h5py.File(file_path, 'r') as f:
                    for key in f.keys():
                        if "DE" in key:
                            data[file] = f[key][()].ravel()
        return data

    # ✅ 修改点 1：将 number 传入采样函数
    def slice_and_label(data_dict, length=length, rate=(0.7, 0.2, 0.1), enc=enc, enc_step=28, samp_train=number):
        """将原始信号切片为样本"""
        train_data, test_data = {}, {}
        for file, signal in data_dict.items():
            total_length = len(signal)
            train_len = int(total_length * rate[0])
            val_len = int(total_length * rate[1])

            train_samples, test_samples = [], []
            slice_data_train = signal[:train_len]

            # ✅ 使用 number 控制采样数量
            if enc:  # 数据增强
                enc_time = length // enc_step
                samp_step = 0
                while samp_step < samp_train:
                    random_start = np.random.randint(0, train_len - 2 * length)
                    for _ in range(enc_time):
                        sample = slice_data_train[random_start:random_start + length]
                        train_samples.append(sample)
                        samp_step += 1
                        random_start += enc_step
                        if samp_step >= samp_train:
                            break
            else:  # 不增强
                for _ in range(samp_train):
                    random_start = np.random.randint(0, train_len - length)
                    sample = slice_data_train[random_start:random_start + length]
                    train_samples.append(sample)

            # ✅ 测试集数量与训练集一半挂钩
            slice_data_test = signal[train_len + val_len:]
            for _ in range(samp_train // 2):
                random_start = np.random.randint(0, len(slice_data_test) - length)
                sample = slice_data_test[random_start:random_start + length]
                test_samples.append(sample)

            train_data[file] = train_samples
            test_data[file] = test_samples

        return train_data, test_data

    def prepare_data(data_dict, class_mapping):
        X, Y = [], []
        for file, samples in data_dict.items():
            if file in class_mapping:
                label = class_mapping[file]
                X.extend(samples)
                Y.extend([label] * len(samples))
        return np.array(X), np.array(Y)

    def standardize_data(X_train, X_test):
        scaler = preprocessing.StandardScaler().fit(X_train)
        X_train = scaler.transform(X_train)
        X_test = scaler.transform(X_test)
        return X_train, X_test

    # 加载数据
    raw_data = load_mat_data(d_path)
    train_data, test_data = slice_and_label(raw_data)  # ✅ 已使用 number

    X_train, y_train = prepare_data(train_data, class_mapping)
    X_test, y_test = prepare_data(test_data, class_mapping)

    # 标准化
    if normal:
        X_train, X_test = standardize_data(X_train, X_test)

    # 验证集划分
    sss = StratifiedShuffleSplit(n_splits=1, test_size=rate[2] / (rate[1] + rate[2]))
    for train_idx, test_idx in sss.split(X_test, y_test):
        X_valid, X_test = X_test[train_idx], X_test[test_idx]
        y_valid, y_test = y_test[train_idx], y_test[test_idx]

    return X_train, y_train, X_valid, y_valid, X_test, y_test


def create_dataloaders(X_train, y_train, X_valid, y_valid, X_test, y_test, batch_size=16):
    """创建 DataLoader 对象."""
    train_dataset = SignalDataset(X_train, y_train)
    valid_dataset = SignalDataset(X_valid, y_valid)
    test_dataset = SignalDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, valid_loader, test_loader


if __name__ == "__main__":
    data_path = r'data\0HP'
    X_train, y_train, X_valid, y_valid, X_test, y_test = load_signal_data(
        d_path=data_path, length=2048, number=1000, normal=True, rate=[0.7, 0.2, 0.1]
    )

    train_loader, valid_loader, test_loader = create_dataloaders(X_train, y_train, X_valid, y_valid, X_test, y_test)
    # 测试 DataLoader

    for batch_data, batch_labels in train_loader:
        print(f"Batch data shape: {batch_data.shape}")
        print(f"Batch labels shape: {batch_labels.shape}")
        print(f"Batch labels: {batch_labels}")
        break

    # ------------------ 简单测试 2：样本总数 & 类别分布 ------------------
    print("\n✅ Dataset summary:")
    print(f"Train set size : {len(y_train)}")
    print(f"Valid set size : {len(y_valid)}")
    print(f"Test set size  : {len(y_test)}")

    print("\nClass distribution (train):", Counter(y_train.items()))
    print("Class distribution (valid):", Counter(y_valid.items()))
    print("Class distribution (test) :", Counter(y_test.items()))