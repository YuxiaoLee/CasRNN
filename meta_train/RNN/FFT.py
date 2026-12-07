import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torchvision import transforms
from torch import nn
from dataset_process.dataset_full_test_1 import EMDataset
import torch

cwd = os.getcwd()
filename = './dataset/dataset.mat'  ##load the .mat file to the current directory and change the name here
HV_input1 = 'test_data'  ##variable name for the HV in the .mat.file
dir = os.path.join(cwd, filename)
new_data = True  ##if the data is new, set it to True, otherwise set it to False
test = EMDataset(dir, HV_input1, 'test', transform=transforms.ToTensor(),new_data=new_data)
dataloader = torch.utils.data.DataLoader(test, batch_size=64, shuffle=None)
first_batch = next(iter(dataloader))

total_data = first_batch[0,0,100:]  # 获取第一个批次的数据
data = total_data[100:500].cpu().numpy()  # 截取数据的100到500点
pad_len = total_data.shape[0] - data.shape[0]  # 1000 - 400 = 600

# === 一维情况（向后补零）===
if data.ndim == 1:
    data_padded = np.pad(data, (0, pad_len), mode='constant')
# === 多维情况（如 shape=[400, 1]）===
elif data.ndim == 2:
    data_padded = np.pad(data, ((0, pad_len), (0, 0)), mode='constant')
else:
    raise ValueError("数据维度超出支持范围")

print("Padded shape:", data_padded.shape)


# === 设置路径（如有需要）===
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

# === 1. 读取入射数据 ===
time_in, amp_in = np.loadtxt('./dataset/14749.c', skiprows=2, unpack=True)
time_in *= 1e-12  # ps → s
dt = time_in[1] - time_in[0]

amp_in = amp_in[100:]  # 丢弃前100点
N = len(amp_in)

# === 2. 读取出射数据（Excel 格式）===
df_out = pd.read_excel('./meta_train/RNN/predict.xlsx', header=None)
amp_out = df_out.iloc[:, 0].values
amp_out = amp_out[1:]  # 对齐丢弃 100 点



if len(amp_out) != N:
    raise ValueError(f"出射点数 {len(amp_out)} 与入射点数 {N} 不一致！")

# === 3. FFT ===
freq = np.fft.fftfreq(N, dt)
E_in_freq = np.fft.fft(amp_in)
E_out_freq = np.fft.fft(amp_out / 1000)  # 归一化（如有需要）
E_out_freq_padded = np.fft.fft(data_padded / 1000)  # 对齐补零后的数据

# === 4. 仅保留正频率部分 ===
mask = freq > 0
freq_pos = freq[mask]
E_in_pos = E_in_freq[mask]
E_out_pos = E_out_freq[mask]
E_out_pos_padded = E_out_freq_padded[mask]
T_freq = E_out_pos / (E_in_pos + 1e-12)
T_freq_padded = E_out_pos_padded / (E_in_pos + 1e-12)

# === 5. 限制频率范围：0.8–1.5 THz ===
f_low, f_high = 0.8e12, 1.5e12
band_mask = (freq_pos >= f_low) & (freq_pos <= f_high)

# === 6. 排除能量太低的频点 ===
threshold = 0.01 * np.max(np.abs(E_in_pos))
valid_mask = np.abs(E_in_pos) > threshold

# === 7. 最终掩码 ===
final_mask = band_mask & valid_mask

# === 8. 可视化 ===
plt.figure(figsize=(12, 8))

# 入射频谱
plt.subplot(3, 2, 1)
plt.plot(freq_pos * 1e-12, np.abs(E_in_pos))
plt.title("Input Spectrum |FFT(E_in)|")
plt.xlabel("Frequency (THz)")
plt.ylabel("Amplitude")
plt.grid(True)

# 出射频谱
plt.subplot(3, 2, 2)
plt.plot(freq_pos * 1e-12, np.abs(E_out_pos))
plt.title("Output Spectrum |FFT(E_out)|")
plt.xlabel("Frequency (THz)")
plt.ylabel("Amplitude")
plt.grid(True)

# 透射谱
plt.subplot(3, 2, 3)
plt.plot(freq_pos[final_mask] * 1e-12, np.abs(T_freq[final_mask]))
plt.title("Transmission Spectrum |T(f)| (0.8–1.5 THz)")
plt.xlabel("Frequency (THz)")
plt.ylabel("Transmittance")
plt.grid(True)

plt.subplot(3, 2, 4)
plt.plot(freq_pos * 1e-12, np.abs(E_out_pos_padded), label='Padded Output Spectrum')
plt.title("Padded Output Spectrum |FFT(E_out)|")
plt.xlabel("Frequency (THz)")
plt.ylabel("Amplitude")
plt.grid(True)

plt.subplot(3, 2, 5)
plt.plot(freq_pos[final_mask] * 1e-12, np.abs(T_freq_padded[final_mask]), label='Padded Transmission Spectrum')
plt.title("Padded Transmission Spectrum |T(f)|")
plt.xlabel("Frequency (THz)")
plt.ylabel("Transmittance")
plt.grid(True)

plt.tight_layout()
plt.savefig("./meta_train/RNN/transmission_spectrum.png", dpi=300)  # 保存图像
plt.show()

# === 9. 保存透射谱为 Excel ===
df_save = pd.DataFrame({
    'Frequency (THz)': freq_pos[final_mask] * 1e-12,
    'Transmittance': np.abs(T_freq[final_mask])
})
df_save.to_excel("./meta_train/RNN/transmission_spectrum.xlsx", index=False)
