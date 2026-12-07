import os
import torch.onnx
from torchvision import transforms
from torch import nn, optim
import torch.nn.init as init
from dataset_process.dataset_full_test_1 import EMDataset
import matplotlib.pyplot as plt
from model import attention

device = 'cuda' if torch.cuda.is_available() else 'cpu'

cwd = os.getcwd()
filename = '../../dataset/Ex_data_average_final_set.mat'  ##load the .mat file to the current directory and change the name here
#HV_input1 = 'Ex_test_a'                         ##variable name for the HV in the .mat.file
HV_input1 = 'Ex_train_a'
dir = os.path.join(cwd,filename)


eval_batch_size = 128
train = EMDataset(dir, HV_input1, 'train', transform=transforms.ToTensor())
dataloader = torch.utils.data.DataLoader(train,batch_size=eval_batch_size, shuffle=True)

def init_weights(m):
    if isinstance(m, nn.Linear):
        # 对全连接层使用 He 均匀初始化 (kaiming_uniform_)
        init.kaiming_uniform_(m.weight, nonlinearity='relu')
        if m.bias is not None:
            init.zeros_(m.bias)
    elif isinstance(m, nn.LSTM) or isinstance(m, nn.GRU):
        # 对 RNN 层使用正交初始化
        for name, param in m.named_parameters():
            if 'weight' in name:
                init.orthogonal_(param)
            elif 'bias' in name:
                init.zeros_(param)
    elif isinstance(m, attention.MultiplicativeAttention):
        # 假设 MultiplicativeAttention 中的参数是通过 nn.Linear 实现的
        for name, param in m.named_parameters():
            if 'weight' in name:
                init.kaiming_uniform_(param, nonlinearity='relu')  # He 初始化
            elif 'bias' in name:
                init.zeros_(param)

#at = attention.Attention(60,60).to(device)
at = attention.MultiplicativeAttention(100, 100).to(device)
encoder = attention.Encoder_RNN(1, 200, 4).to(device)
decoder = attention.Decoder_RNN(200, 1, 4, at).to(device)
model1 = attention.Seq2seq(encoder, decoder).to(device)
model2 = attention.Seq2seq(encoder, decoder).to(device)
model3 = attention.Seq2seq(encoder, decoder).to(device)

# Initialize weights
# model1.apply(init_weights)
# model2.apply(init_weights)
# model3.apply(init_weights)




criterion = nn.MSELoss()
optimizer1 = torch.optim.Adam(model1.parameters(), lr=0.0008)
optimizer2 = torch.optim.Adam(model2.parameters(), lr=0.0008)
optimizer3 = torch.optim.Adam(model3.parameters(), lr=0.0008)
scheduler1 = optim.lr_scheduler.ExponentialLR(optimizer1, gamma=0.97)
scheduler2 = optim.lr_scheduler.ExponentialLR(optimizer2, gamma=0.97)
scheduler3 = optim.lr_scheduler.ExponentialLR(optimizer3, gamma=0.97)

total_loss = []
for epoch in range(50):
    loss_sum = 0
    for batch_idx, (ori_data) in enumerate(dataloader):
        data = ori_data[:, :, 100:300]
        targets = ori_data[:, :, 300:1700]
        data = data.permute(2, 0, 1)
        targets = targets.permute(2, 0, 1)

        data = data.to(device)
        targets = targets.to(device)
        batch_size = targets.shape[1]
        outputs1,attention1 = model1(data,targets,batch_size)
        data1 = torch.cat((data,outputs1),dim=0)
        outputs2,attention = model2(data1,targets,batch_size)
        data2 = torch.cat((data1,outputs2),dim=0)

        outputs3,attention = model3(data2,targets,batch_size)

        output = torch.cat((outputs1, outputs2, outputs3), dim=0)
        loss = criterion(output, targets)
        #print(f'epoch{epoch}, loss:{loss}')

        optimizer1.zero_grad()
        optimizer2.zero_grad()
        optimizer3.zero_grad()

        loss.backward()
        optimizer1.step()
        optimizer2.step()
        optimizer3.step()

        loss_sum += loss

    # lr = scheduler1.get_last_lr()[0]
    #print(attention1)
    print(f"Epoch [{epoch + 1}/100], Loss: {loss_sum.item()/(batch_idx+1):.4f}")
    total_loss.append(loss_sum/(batch_idx+1))

plt.figure()
# Assuming `total_loss` is a list of PyTorch tensors on the GPU
total_loss_cpu = [tensor.detach().cpu().numpy() for tensor in total_loss]  # Process each tensor
plt.plot(total_loss_cpu, label='training loss')  # Now you can plot

plt.legend()
plt.show()

folder_name = './models'
if not os.path.exists(folder_name):
    os.makedirs(folder_name)

torch.save(model1.state_dict(), './models/model1_ma.ckpt')
torch.save(model2.state_dict(), './models/model2_ma.ckpt')
torch.save(model3.state_dict(), './models/model3_ma.ckpt')


# test
cwd = os.getcwd()
filename = '../../dataset/Ex_data_average_final_set.mat'  ##load the .mat file to the current directory and change the name here
HV_input1 = 'Ex_test_a'  ##variable name for the HV in the .mat.file
dir = os.path.join(cwd, filename)

test = EMDataset(dir, HV_input1, 'test', transform=transforms.ToTensor())
dataloader = torch.utils.data.DataLoader(test, batch_size=128)
model1.eval()
model2.eval()
model3.eval()

test_loss_total = 0
with torch.no_grad():
    for batch_idx, (test) in enumerate(dataloader):
        test_data = test[:, :, 100:300]
        test_targets = test[:, :, 300:1700]
        test_data = test_data.permute(2, 0, 1)
        test_targets = test_targets.permute(2 , 0, 1)
        test_data = test_data.to(device)
        test_targets = test_targets.to(device)
        test_outputs1,_ = model1(test_data, test_targets, batch_size=test_targets.shape[1])
        test_data1 = torch.cat((test_data, test_outputs1),dim=0)
        test_outputs2,_ = model2(test_data1, test_targets, batch_size=test_targets.shape[1])
        test_data2 = torch.cat((test_data1,test_outputs2),dim=0)
        test_outputs3,_ = model3(test_data2, test_targets, batch_size=test_targets.shape[1])

        test_output = torch.cat((test_outputs1, test_outputs2, test_outputs3), dim=0)
        test_loss = criterion(test_output, test_targets)
        test_loss_total += test_loss
        print(test_loss_total, batch_idx)
    print(f"Test Loss: {test_loss_total.item()/(batch_idx+1):.4f}")





