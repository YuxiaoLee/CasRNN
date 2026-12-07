import os
import torch.onnx
from torchvision import transforms
from torch import nn
import torch.nn.init as init
from dataset_process.dataset_full_test_1 import EMDataset
import matplotlib.pyplot as plt
from model import self_at

device = 'cuda' if torch.cuda.is_available() else 'cpu'

cwd = os.getcwd()
# filename = '../../dataset/Ex_data_average_final_set.mat'  ##load the .mat file to the current directory and change the name here
# #HV_input1 = 'Ex_test_a'                         ##variable name for the HV in the .mat.file
# HV_input1 = 'Ex_train_a'
filename = '../../dataset/dataset.mat'
HV_input1 = 'train_data'
dir = os.path.join(cwd,filename)

def init_weights(m):
    if isinstance(m, nn.Linear):
        init.xavier_uniform_(m.weight)
        if m.bias is not None:
            init.zeros_(m.bias)
    elif isinstance(m, nn.LSTM) or isinstance(m, nn.GRU):
        for name, param in m.named_parameters():
            if 'weight' in name:
                init.orthogonal_(param)
            elif 'bias' in name:
                init.zeros_(param)

#change embed method
eval_batch_size = 64
embed_dim = 256
input_size = 1
hidden_size = 256
lr = 0.0005
num_layers = 4
epochs = 50

train = EMDataset(dir, HV_input1, 'train', transform=transforms.ToTensor())
dataloader = torch.utils.data.DataLoader(train,batch_size=eval_batch_size, shuffle=True)
# encoder = self_at.Encoder_RNN(embed_dim, hidden_size, num_layers)
encoder = self_at.Encoder_RNN(1, hidden_size, num_layers)
decoder = self_at.Decoder_RNN(embed_dim,hidden_size, 1,num_layers)

model1 = self_at.Seq2seq(encoder, decoder,embed_dim).to(device)
model2 = self_at.Seq2seq(encoder, decoder,embed_dim).to(device)
model3 = self_at.Seq2seq(encoder, decoder,embed_dim).to(device)
model4 = self_at.Seq2seq(encoder, decoder,embed_dim).to(device)

# model1.apply(init_weights)
# model2.apply(init_weights)
# model3.apply(init_weights)

criterion = nn.MSELoss()
optimizer1 = torch.optim.Adam(model1.parameters(), lr=lr)
optimizer2 = torch.optim.Adam(model2.parameters(), lr=lr)
optimizer3 = torch.optim.Adam(model3.parameters(), lr=lr)
optimizer4 = torch.optim.Adam(model4.parameters(), lr=lr)
scheduler1 = torch.optim.lr_scheduler.OneCycleLR(optimizer1, max_lr=lr, steps_per_epoch=len(dataloader), epochs=epochs)
scheduler2 = torch.optim.lr_scheduler.OneCycleLR(optimizer2, max_lr=lr, steps_per_epoch=len(dataloader), epochs=epochs)
scheduler3 = torch.optim.lr_scheduler.OneCycleLR(optimizer3, max_lr=lr, steps_per_epoch=len(dataloader), epochs=epochs)
scheduler4 = torch.optim.lr_scheduler.OneCycleLR(optimizer4, max_lr=lr, steps_per_epoch=len(dataloader), epochs=epochs)
# scheduler1 = torch.optim.lr_scheduler.ExponentialLR(optimizer1, gamma=0.95)
# scheduler2 = torch.optim.lr_scheduler.ExponentialLR(optimizer2, gamma=0.95)
# scheduler3 = torch.optim.lr_scheduler.ExponentialLR(optimizer3, gamma=0.95)
# scheduler4 = torch.optim.lr_scheduler.ExponentialLR(optimizer4, gamma=0.95)

# 早停参数
patience = 15  # 当损失在指定轮数内没有改善时停止训练
best_loss = float('inf')
patience_counter = 0

total_train_loss = []
total_test_loss_list = []
for epoch in range(epochs):
    model1.train()
    model2.train()
    model3.train()
    model4.train()

    loss_sum = 0
    for batch_idx, (ori_data) in enumerate(dataloader):
        # data = ori_data[:, :, 100:300]
        # targets = ori_data[:, :, 300:1700]
        data = ori_data[:, :, 100:500]
        targets = ori_data[:, :, 500:2500]
        data = data.permute(2, 0, 1)
        targets = targets.permute(2, 0, 1)
        #print(data.shape) [200, 128 ,1] [seq, batch_size, value]
        data = data.to(device)
        targets = targets.to(device)
        batch_size = targets.shape[1]
        outputs1,_ = model1(data,targets,batch_size)
        # #100 - 1700
        # data1 = torch.cat((data,outputs1),dim=0)
        # outputs2,_ = model2(data1,targets,batch_size)
        # data2 = torch.cat((data1,outputs2),dim=0)
        # outputs3,_ = model3(data2,targets,batch_size)
        # output = torch.cat((outputs1, outputs2, outputs3), dim=0)
        #100 - 2500
        outputs2,_ = model2(outputs1,targets,batch_size)
        outputs3,_ = model3(outputs2,targets,batch_size)
        data1 = torch.cat((outputs2,outputs3),dim=0)
        outputs4,_ = model4(data1,targets,batch_size)
        output = torch.cat((outputs1,outputs2,outputs3,outputs4),dim=0)
        loss = criterion(output, targets)
        #print(device)
        #print(f'epoch{epoch}, loss:{loss}')

        optimizer1.zero_grad()
        optimizer2.zero_grad()
        optimizer3.zero_grad()
        optimizer4.zero_grad()
        loss.backward()
        optimizer1.step()
        optimizer2.step()
        optimizer3.step()
        optimizer4.step()
        loss_sum += loss
        scheduler1.step()
        scheduler2.step()
        scheduler3.step()
        scheduler4.step()

    lr1 = optimizer1.param_groups[0]['lr']
    lr2 = optimizer2.param_groups[0]['lr']
    lr3 = optimizer3.param_groups[0]['lr']
    lr4 = optimizer4.param_groups[0]['lr']
    print(
        f"Epoch [{epoch + 1}/{epochs}], Learning Rates - model1: {lr1:.6f}, model2: {lr2:.6f}, model3: {lr3:.6f}, model4: {lr4:.6f}")
    epoch_loss = loss_sum.item()/(batch_idx+1)
    print(f"Epoch [{epoch + 1}/{epochs}], Loss: {loss_sum.item()/(batch_idx+1):.4f}")
    total_train_loss.append(loss_sum/(batch_idx+1))

    if epoch_loss < best_loss:
        best_loss = epoch_loss
        patience_counter = 0  # 重置计数器
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print("早停触发")
            break

    # Test after each epoch
    # HV_input1 = 'Ex_test_a'  ##variable name for the HV in the .mat.file
    HV_input1 = 'test_data'
    test = EMDataset(dir, HV_input1, 'test', transform=transforms.ToTensor())
    test_dataloader = torch.utils.data.DataLoader(test, batch_size=eval_batch_size)
    model1.eval()
    model2.eval()
    model3.eval()
    model4.eval()
    total_test_loss = 0.
    with torch.no_grad():
        for batch_idx, (ori_data) in enumerate(test_dataloader):
            # data = ori_data[:, :,100:300]
            # targets = ori_data[:, :, 300:1700]
            data = ori_data[:, :, 100:500]
            targets = ori_data[:, :, 500:2500]
            data = data.permute(2, 0, 1)
            targets = targets.permute(2, 0, 1)
            data = data.to(device)
            targets = targets.to(device)
            batch_size = targets.shape[1]
            # 100 - 1700
            # output1,_ = model1(data, targets, batch_size) #0:125 -> 125:250
            # data1 = torch.cat((data,output1),dim=0)
            # output2,_ = model2(data1, targets, batch_size) #0:250 -> 250:500
            # data2 = torch.cat((data1,output2),dim=0)
            # output3,_ = model3(data2,targets,batch_size) #0:500 -> 500:1000
            # output = torch.cat((output1, output2, output3), dim=0)
            # 100 - 2500
            output1, _ = model1(data, targets, batch_size)
            output2, _ = model2(output1, targets, batch_size)
            output3, _ = model3(output2, targets, batch_size)
            data1 = torch.cat((output2, output3), dim=0)
            output4, _ = model4(data1, targets, batch_size)
            output = torch.cat((output1, output2, output3, output4), dim=0)
            total_test_loss += criterion(output, targets)
        epoch_test_loss = total_test_loss.item()/(batch_idx+1)
        print(f"Epoch [{epoch + 1}/{epochs}], Test Loss: {epoch_test_loss:.4f}")
        total_test_loss_list.append(epoch_test_loss)

base_dir = os.path.dirname(os.path.abspath(__file__))
logs_dir = os.path.join(base_dir, "logs")

# 创建日志目录
os.makedirs(logs_dir, exist_ok=True)

# 生成保存文件的路径
file_path = os.path.join(logs_dir, "loss_log.txt")

# 保存文件
with open(file_path, "w") as file:
    for epoch, loss in enumerate(total_train_loss, 1):
        file.write(f"Epoch {epoch}, Train Loss: {loss:.4f}, Test Loss: {total_test_loss_list[epoch-1]:.4f}\n")

plt.figure()
total_train_loss_cpu = [tensor.detach().cpu().numpy() for tensor in total_train_loss]  # Process each tensor
total_test_loss_cpu = [loss for loss in total_test_loss_list]  # Test loss is already a scalar
plt.plot(total_train_loss_cpu, label='Training Loss')
plt.plot(total_test_loss_cpu, label='Test Loss')
plt.legend()
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training and Test Loss Curves')
plt.show()

folder_name = './models'
if not os.path.exists(folder_name):
    os.makedirs(folder_name)

torch.save(model1.state_dict(), './models/model1.ckpt')
torch.save(model2.state_dict(), './models/model2.ckpt')
torch.save(model3.state_dict(), './models/model3.ckpt')
torch.save(model4.state_dict(), './models/model4.ckpt')
