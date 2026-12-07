import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt
from dataset_process.dataset_full_test_1 import EMDataset
from model import transformer


input_dim = 1
output_dim = 1
embed_dim = 64
hidden_dim = 200
n_heads = 8
ff_dim = 512
n_layers = 4
dropout = 0.5 if n_layers > 1 else 0
eval_batch_size = 128
truncation_size = 50  # 设置截断的自注意力窗口大小

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 实例化编码器、解码器和 seq2seq 模型
encoder = transformer.TransformerEncoder(input_dim, embed_dim, n_heads, ff_dim, n_layers, dropout).to(device)
decoder = transformer.GRUDecoder(output_dim, embed_dim, hidden_dim, n_layers, dropout).to(device)
model1 = transformer.Seq2Seq(encoder, decoder, device).to(device)
model2 = transformer.Seq2Seq(encoder, decoder, device).to(device)
model3 = transformer.Seq2Seq(encoder, decoder, device).to(device)

criterion = nn.MSELoss()
optimizer1 = optim.Adam(model1.parameters(), lr=0.001)
optimizer2 = optim.Adam(model2.parameters(), lr=0.001)
optimizer3 = optim.Adam(model3.parameters(), lr=0.001)

cwd = os.getcwd()
# filename = '../../dataset/Ex_data_average_final_set.mat'
# HV_input1 = 'Ex_train_a'
filename = '../../dataset/dataset.mat'
HV_input1 = 'train_data'
dir = os.path.join(cwd, filename)


train = EMDataset(dir, HV_input1, 'train', transform=transforms.ToTensor())
dataloader = DataLoader(train, batch_size=eval_batch_size, shuffle=True)

total_loss = []
for epoch in range(50):
    loss_sum = 0
    for batch_idx, ori_data in enumerate(dataloader):
        data = ori_data[:, :, 100:300]  # 输入 200 个时间点
        targets = ori_data[:, :, 300:1700]  # 目标 1400 个时间点
        data = data.permute(0, 2, 1).to(device)  # (batch_size, seq, input_dim)
        targets = targets.permute(0, 2, 1).to(device)  # (batch_size, seq, output_dim)
        outputs1 = model1(data,targets)
        #print(outputs1.shape)
        data1 = torch.cat((data,outputs1),dim=1)
        outputs2 = model2(data1,targets)
        data2 = torch.cat((data1,outputs2),dim=1)
        outputs3 = model3(data2,targets)
        output = torch.cat((outputs1, outputs2, outputs3), dim=1)

        # # Initialize decoder input
        # tgt_input = torch.zeros((data.size(0), targets.size(1), targets.size(2)), device=device)
        #
        # # Autoregressive generation
        # outputs = []
        # for t in range(targets.size(1)):
        #     output = model1(data, tgt_input)  # 输出整个序列
        #     outputs.append(output[:, -1:, :])  # 只取当前时间步的最后一个输出，形状为 (batch_size, 1, output_dim)
        #     tgt_input = torch.cat((tgt_input, output[:, -1:, :]), dim=1)  # 将生成的输出加入到下一个时间步的输入中
        #
        # outputs = torch.cat(outputs, dim=1)  # 将所有时间步的输出拼接起来，形成完整的序列
        # Calculate loss
        loss = criterion(output, targets)

        # Zero gradients
        optimizer1.zero_grad()
        optimizer2.zero_grad()
        optimizer3.zero_grad()

        # Backward pass
        loss.backward()
        optimizer1.step()
        optimizer2.step()
        optimizer3.step()

        loss_sum += loss.item()

    print(f"Epoch [{epoch + 1}/50], Loss: {loss_sum / (batch_idx + 1):.4f}")
    total_loss.append(loss_sum / (batch_idx + 1))

# Plotting the loss curve
plt.figure()
plt.plot(total_loss, label='Training Loss')
plt.legend()
plt.show()

# test = EMDataset(dir, 'Ex_test_a', 'test', transform=transforms.ToTensor())
test = EMDataset(dir, 'test_data', 'test', transform=transforms.ToTensor())
test_loader = DataLoader(test, batch_size=128)

model1.eval()
model2.eval()
model3.eval()

total_loss = 0.
with torch.no_grad():
    for batch_idx, ori_data in enumerate(test_loader):
        data = ori_data[:, :, 100:300]
        targets = ori_data[:, :, 300:1700]
        data = data.permute(0, 2, 1).to(device)
        targets = targets.permute(0, 2, 1).to(device)
        output1 = model1(data, targets) #0:125 -> 125:250
        data1 = torch.cat((data,output1),dim=1)
        output2 = model2(data1, targets) #0:250 -> 250:500
        data2 = torch.cat((data1,output2),dim=1)
        output3 = model3(data2,targets) #0:500 -> 500:1000
        output = torch.cat((output1, output2, output3), dim=1)
        total_loss += criterion(output, targets)

        # # Initialize decoder input
        # tgt_input = torch.zeros((data.size(0), 1, output_dim), device=device)
        #
        # outputs = []
        # # 自回归生成
        # for t in range(targets.size(1)):
        #     output = model1(data, tgt_input)  # 输出整个序列
        #
        #     outputs.append(output[:, -1:, :])  # 只取当前时间步的最后一个输出，形状为 (batch_size, 1, output_dim)
        #     tgt_input = torch.cat((tgt_input, output[:, -1:, :]), dim=1)  # 将生成的输出加入到下一个时间步的输入中
        #
        # outputs = torch.cat(outputs, dim=1)

        total_loss += loss.item()

    print(f"Test Loss: {total_loss / (batch_idx + 1):.4f}")

folder_name = './models'
if not os.path.exists(folder_name):
    os.makedirs(folder_name)

torch.save(model1.state_dict(), './models/transformer_model1.ckpt')
torch.save(model2.state_dict(), './models/transformer_model2.ckpt')
torch.save(model3.state_dict(), './models/transformer_model3.ckpt')
