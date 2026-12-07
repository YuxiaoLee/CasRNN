import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
from torch.utils.data import DataLoader
from dataset_process.dataset_full_test_1 import EMDataset
import matplotlib.pyplot as plt
from scipy.signal import hilbert

# 载入数据
cwd = os.getcwd()
filename = '../dataset/freeform_data.mat'  ##load the .mat file to the current directory and change the name here
HV_input1 = 'train'  # 新数据的变量名
dir = os.path.join(cwd, filename)
train = EMDataset(dir, HV_input1, 'train', transform=None, dataset='Freeform')
dataloader = DataLoader(train, batch_size=1000, shuffle=True)

# 取一个 batch
batch = next(iter(dataloader))  # shape: [B, 1, T]
signals = batch.squeeze(1).numpy()  # shape: [B, T]
print(signals.shape)

# Hilbert 变换，提取 envelope
analytic_signals = hilbert(signals, axis=1)         # shape: [B, T], complex-valued
envelopes = np.abs(analytic_signals)                # shape: [B, T], real-valued

print(envelopes.shape)

print(envelopes[0,0,:])
output_csv = os.path.join(cwd, 'envelope_extracted.csv')
np.savetxt(output_csv, envelopes[0,0,:], delimiter=',')
# 可视化第一个样本
plt.figure(figsize=(10, 4))
plt.plot(signals[0,0,:], label='Original Signal')
plt.plot(envelopes[0,0,:], label='Envelope (Hilbert)', linestyle='--')
plt.title("Signal and Envelope at Fixed Plane")
plt.xlabel("Time Step")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
plt.savefig(os.path.join('./results/freeform', 'envelope_extracted.png'))
