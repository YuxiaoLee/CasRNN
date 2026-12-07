import os
import torch.onnx
from torchvision import transforms
from torch import nn
from dataset_process.dataset_full_test_1 import EMDataset
import matplotlib.pyplot as plt
from model import seq2seq

device = 'cuda' if torch.cuda.is_available() else 'cpu'

cwd = os.getcwd()
# filename = '../../dataset/Ex_data_average_final_set.mat'  ##load the .mat file to the current directory and change the name here
filename = '../../dataset/dataset.mat'
#HV_input1 = 'Ex_test_a'                         ##variable name for the HV in the .mat.file
# HV_input1 = 'Ex_train_a'
HV_input1 = 'train_data'
dir = os.path.join(cwd,filename)


eval_batch_size = 32
train = EMDataset(dir, HV_input1, 'train', transform=transforms.ToTensor())
dataloader = torch.utils.data.DataLoader(train,batch_size=eval_batch_size, shuffle=True)

encoder = seq2seq.Encoder_RNN(1, 200, 4)
decoder = seq2seq.Decoder_RNN(200, 1, 4)
model = seq2seq.Seq2seq(encoder, decoder).to(device)


criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


total_loss = []
for epoch in range(50):
    loss_sum = 0
    for batch_idx, (ori_data) in enumerate(dataloader):
        data = ori_data[:, :, 100:300] # [batch_size, value, seq]
        targets = ori_data[:, :, 300:1700]
        data = data.permute(2, 0, 1)
        targets = targets.permute(2, 0, 1)
        #print(data.shape) [200, 128 ,1] [seq, batch_size, value]
        data = data.to(device)
        targets = targets.to(device)
        batch_size = targets.shape[1]
        output = model(data,targets,batch_size)
        loss = criterion(output, targets)
        #print(device)
        #print(f'epoch{epoch}, loss:{loss}')

        optimizer.zero_grad()

        loss.backward()
        optimizer.step()

        loss_sum += loss


    print(f"Epoch [{epoch + 1}/100], Loss: {loss_sum.item()/(batch_idx+1):.4f}")
    total_loss.append(loss_sum/(batch_idx+1))

plt.figure()
total_loss_cpu = [tensor.detach().cpu().numpy() for tensor in total_loss]  # Process each tensor
plt.plot(total_loss_cpu, label='training loss')  # Now you can plot
plt.legend()
plt.show()

folder_name = './models'
if not os.path.exists(folder_name):
    os.makedirs(folder_name)

torch.save(model.state_dict(), './models/model1.ckpt')

# test
cwd = os.getcwd()
# filename = '../../dataset/Ex_data_average_final_set.mat'  ##load the .mat file to the current directory and change the name here
# HV_input1 = 'Ex_test_a'  ##variable name for the HV in the .mat.file
filename = '../../dataset/dataset.mat'
HV_input1 = 'test_data'
dir = os.path.join(cwd, filename)

test = EMDataset(dir, HV_input1, 'test', transform=transforms.ToTensor())
dataloader = torch.utils.data.DataLoader(test, batch_size=128)
model.eval()

total_loss = 0.
with torch.no_grad():
    for batch_idx, (ori_data) in enumerate(dataloader):
        data = ori_data[:, :, 100:300]
        targets = ori_data[:, :, 300:1700]
        data = data.permute(2, 0, 1)
        targets = targets.permute(2, 0, 1)
        data = data.to(device)
        targets = targets.to(device)
        batch_size = targets.shape[1]
        output = model(data, targets, batch_size) #100:300 -> 300:500
        total_loss += criterion(output, targets)
    #print(total_loss, batch_idx)
    print(f"Test Loss: {total_loss.item()/(batch_idx+1):.4f}")




