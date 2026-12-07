import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import transforms
from dataset_process.dataset_full_test_1 import EMDataset
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# ========== 加载数据 ==========
cwd = os.getcwd()
filename = './dataset/dataset.mat'
HV_input1 = 'train_data'
file_path = os.path.join(cwd, filename)

dataset = EMDataset(file_path, HV_input1, 'train', transform=transforms.ToTensor(), new_data=True)
dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

# ========== 提取一个样本 ==========
output_signal = next(iter(dataloader))[0].squeeze().numpy() /1000
N = len(output_signal)
t_total = 60e-12               # 100 ps
dt = t_total / N
fs = 1 / dt
t = np.arange(N) * dt

# ========== FFT ==========
freq = np.fft.fftfreq(N, d=dt)
mask = freq >= 0
freq_pos = freq[mask]

Y = np.fft.fft(output_signal)
Y_mag = np.abs(Y[mask])
Y_phase = np.angle(Y[mask])

# ========== 绘图 ==========
plt.figure(figsize=(12, 6))

plt.subplot(2, 2, 1)
plt.plot(t * 1e12, output_signal)
plt.xlabel("Time [ps]")
plt.ylabel("Amplitude")
plt.title("Output Signal (CST)")

plt.subplot(2, 2, 2)
plt.plot(freq_pos * 1e-12, Y_mag)
plt.xlabel("Frequency [THz]")
plt.ylabel("Magnitude")
plt.title("FFT Magnitude of Output Signal")

plt.subplot(2, 2, 3)
plt.plot(freq_pos * 1e-12, Y_phase)
plt.xlabel("Frequency [THz]")
plt.ylabel("Phase [rad]")
plt.title("FFT Phase of Output Signal")

plt.tight_layout()
plt.show()
