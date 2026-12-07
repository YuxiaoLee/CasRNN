import os
import torch.onnx
from torchvision import transforms
from torch import nn
import torch.nn.init as init
from dataset_process.dataset_full_test_1 import EMDataset
import matplotlib.pyplot as plt
from model import RNN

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
        init.xavier_uniform_(m.weight)
        if m.bias is not None:
            init.zeros_(m.bias)
    elif isinstance(m, nn.LSTM) or isinstance(m, nn.GRU):
        for name, param in m.named_parameters():
            if 'weight' in name:
                init.orthogonal_(param)
            elif 'bias' in name:
                init.zeros_(param)

encoder = RNN.Encoder_RNN(1, 200, 4)
decoder = RNN.Decoder_RNN(200, 1, 4)


model1 = RNN.Seq2seq(encoder, decoder).to(device)
model2 = RNN.Seq2seq(encoder, decoder).to(device)
model3 = RNN.Seq2seq(encoder, decoder).to(device)

# model1.apply(init_weights)
# model2.apply(init_weights)
# model3.apply(init_weights)

criterion = nn.MSELoss()
optimizer1 = torch.optim.Adam(model1.parameters(), lr=0.001)
optimizer2 = torch.optim.Adam(model2.parameters(), lr=0.001)
optimizer3 = torch.optim.Adam(model3.parameters(), lr=0.001)


total_loss = []
for epoch in range(100):
    loss_sum = 0
    for batch_idx, (ori_data) in enumerate(dataloader):
        data = ori_data[:, :, 100:300]
        targets = ori_data[:, :, 300:1700]
        data = data.permute(2, 0, 1)
        targets = targets.permute(2, 0, 1)
        #print(data.shape) [200, 128 ,1] [seq, batch_size, value]
        data = data.to(device)
        targets = targets.to(device)
        batch_size = targets.shape[1]
        outputs1 = model1(data,targets,batch_size)
        data1 = torch.cat((data,outputs1),dim=0)
        outputs2 = model2(data1,targets,batch_size)
        data2 = torch.cat((data1,outputs2),dim=0)
        outputs3 = model3(data2,targets,batch_size)
        output = torch.cat((outputs1, outputs2, outputs3), dim=0)
        loss = criterion(output, targets)
        #print(device)
        #print(f'epoch{epoch}, loss:{loss}')

        optimizer1.zero_grad()
        optimizer2.zero_grad()
        optimizer3.zero_grad()
        loss.backward()
        optimizer1.step()
        optimizer2.step()
        optimizer3.step()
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

torch.save(model1.state_dict(), './models/model1.ckpt')
torch.save(model2.state_dict(), './models/model2.ckpt')
torch.save(model3.state_dict(), './models/model3.ckpt')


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
total_loss = 0.
with torch.no_grad():
    for batch_idx, (ori_data) in enumerate(dataloader):
        data = ori_data[:, :,100:300]
        targets = ori_data[:, :, 300:1700]
        data = data.permute(2, 0, 1)
        targets = targets.permute(2, 0, 1)
        data = data.to(device)
        targets = targets.to(device)
        batch_size = targets.shape[1]
        output1 = model1(data, targets, batch_size) #0:125 -> 125:250
        data1 = torch.cat((data,output1),dim=0)
        output2 = model2(data1, targets, batch_size) #0:250 -> 250:500
        data2 = torch.cat((data1,output2),dim=0)
        output3 = model3(data2,targets,batch_size) #0:500 -> 500:1000
        output = torch.cat((output1, output2, output3), dim=0)
        total_loss += criterion(output, targets)
    #print(total_loss, batch_idx)
    print(f"Test Loss: {total_loss.item()/(batch_idx+1):.4f}")




