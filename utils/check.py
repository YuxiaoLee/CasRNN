import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
from torch.utils.data import DataLoader
from dataset_process.dataset_full_test_1 import EMDataset
import os
import matplotlib.pyplot as plt

# 载入数据
cwd = os.getcwd()
filename = './dataset/Ex_data_average_final_set.mat'
HV_input1 = 'Ex_train_a'
dir = os.path.join(cwd, filename)
train = EMDataset(dir, HV_input1, 'train', transform=None)
dataloader = DataLoader(train, batch_size=5000, shuffle=True)

# 取一个 batch
batch = next(iter(dataloader))  # batch: [128, 1, T]
signals = batch.squeeze(1).numpy()  # shape: [128, T]

# 将信号分成输入和输出
T = signals.shape[1]
x = signals[:, :T//2]  # 前一半当作输入
y = signals[:, T//2:]  # 后一半当作输出

# 找出相似输入但输出差异大的样本对
threshold_input_sim = 0.01   # 输入相似阈值（越小越相似）
threshold_output_diff = 0.3  # 输出差异阈值（越大差异越大）

found = False
for i in range(len(x)):
    for j in range(i + 1, len(x)):
        input_diff = np.linalg.norm(x[i] - x[j])
        output_diff = np.linalg.norm(y[i] - y[j])
        if input_diff < threshold_input_sim and output_diff > threshold_output_diff:
            print(f"找到一对样本: 输入差距={input_diff:.4f}, 输出差距={output_diff:.4f}")
            plt.figure(figsize=(10, 4))
            plt.subplot(2, 2, 1)
            plt.plot(x[i]); plt.title("Input A")
            plt.subplot(2, 2, 2)
            plt.plot(x[j]); plt.title("Input B")
            plt.subplot(2, 2, 3)
            plt.plot(y[i]); plt.title("Output A")
            plt.subplot(2, 2, 4)
            plt.plot(y[j]); plt.title("Output B")
            plt.tight_layout()
            plt.show()
            found = True
            break
    if found:
        break

if not found:
    print("没有发现明显的一对多例子，请调高输入相似度阈值或调低输出差异阈值再试。")
