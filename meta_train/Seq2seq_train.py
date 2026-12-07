import os
import torch.onnx
from torchvision import transforms
from torch import nn
from dataset_full_test_1.dataset_full_test_1 import EMDataset
import matplotlib.pyplot as plt
import Seq2seq

device = 'cuda' if torch.cuda.is_available() else 'cpu'

cwd = os.getcwd()
filename = '../dataset/Ex_data_average_final_set.mat'  ##load the .mat file to the current directory and change the name here
#HV_input1 = 'Ex_test_a'                         ##variable name for the HV in the .mat.file
HV_input1 = 'Ex_train_a'
dir = os.path.join(cwd,filename)


eval_batch_size = 128
train = EMDataset(dir, HV_input1, 'train', transform=transforms.ToTensor())
dataloader = torch.utils.data.DataLoader(train,batch_size=eval_batch_size, shuffle=True)

encoder = Seq2seq.Encoder_RNN(1,200,4)
decoder = Seq2seq.Decoder_RNN(200,1,4)
model1 = Seq2seq.Seq2seq(encoder,decoder).to(device)
model2 = Seq2seq.Seq2seq(encoder,decoder).to(device)
model3 = Seq2seq.Seq2seq(encoder,decoder).to(device)
model4 = Seq2seq.Seq2seq(encoder,decoder).to(device)
model5 = Seq2seq.Seq2seq(encoder,decoder).to(device)

criterion = nn.MSELoss()
optimizer1 = torch.optim.Adam(model1.parameters(), lr=0.001)
optimizer2 = torch.optim.Adam(model2.parameters(), lr=0.001)
optimizer3 = torch.optim.Adam(model3.parameters(), lr=0.001)
optimizer4 = torch.optim.Adam(model4.parameters(), lr=0.001)
optimizer5 = torch.optim.Adam(model5.parameters(), lr=0.001)

total_loss = []
for epoch in range(50):
    loss_sum = 0
    for batch_idx, (ori_data) in enumerate(dataloader):
        data = ori_data[:, :, 100:300]
        targets1 = ori_data[:, :, 300:500]
        targets2 = ori_data[:, :,500:700]
        targets3 = ori_data[:, :,700:900]
        targets4 = ori_data[:, :,900:1300]
        targets5 = ori_data[:, :,1300:1700]
        targets = ori_data[:, :, 300:1700]
        data = data.permute(2, 0, 1)
        targets = targets.permute(2, 0, 1)
        targets1 = targets1.permute(2, 0, 1).to(device)
        targets2 = targets2.permute(2, 0, 1).to(device)
        targets3 = targets3.permute(2, 0, 1).to(device)
        targets4 = targets4.permute(2, 0, 1).to(device)
        targets5 = targets5.permute(2, 0, 1).to(device)
        #print(data.shape) [200, 128 ,1] [seq, batch_size, value]
        data = data.to(device)
        targets = targets.to(device)
        batch_size = targets.shape[1]
        outputs1 = model1(data,targets1,batch_size)
        outputs2 = model2(outputs1,targets2,batch_size)
        outputs3 = model3(outputs2,targets3,batch_size)
        data2 = torch.cat((outputs2, outputs3), dim=0) #500:900
        outputs4 = model4(data2, targets4, batch_size)  # 500:900 -> 900:1300
        outputs5 = model5(outputs4, targets5, batch_size)  # 900:1300 -> 1300:1700
        output = torch.cat((outputs1, outputs2, outputs3, outputs4, outputs5), dim=0)
        loss = criterion(output, targets)
        #print(device)
        #print(f'epoch{epoch}, loss:{loss}')

        optimizer1.zero_grad()
        optimizer2.zero_grad()
        optimizer3.zero_grad()
        optimizer4.zero_grad()
        optimizer5.zero_grad()
        loss.backward()
        optimizer1.step()
        optimizer2.step()
        optimizer3.step()
        optimizer4.step()
        optimizer5.step()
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
torch.save(model4.state_dict(), './models/model4.ckpt')
torch.save(model5.state_dict(), './models/model5.ckpt')

# test
cwd = os.getcwd()
filename = '../dataset/Ex_data_average_final_set.mat'  ##load the .mat file to the current directory and change the name here
HV_input1 = 'Ex_test_a'  ##variable name for the HV in the .mat.file
dir = os.path.join(cwd, filename)

test = EMDataset(dir, HV_input1, 'test', transform=transforms.ToTensor())
dataloader = torch.utils.data.DataLoader(test, batch_size=128)
model1.eval()
model2.eval()
model3.eval()
model4.eval()
model5.eval()
total_loss = 0.
with torch.no_grad():
    for batch_idx, (ori_data) in enumerate(dataloader):
        data = ori_data[:, :, 100:300]
        targets1 = ori_data[:, :, 300:500]
        targets2 = ori_data[:, :,500:700]
        targets3 = ori_data[:, :,700:900]
        targets4 = ori_data[:, :,900:1300]
        targets5 = ori_data[:, :,1300:1700]
        targets = ori_data[:, :, 300:1700]
        data = data.permute(2, 0, 1).to(device)
        targets = targets.permute(2, 0, 1).to(device)
        targets1 = targets1.permute(2, 0, 1).to(device)
        targets2 = targets2.permute(2, 0, 1).to(device)
        targets3 = targets3.permute(2, 0, 1).to(device)
        targets4 = targets4.permute(2, 0, 1).to(device)
        targets5 = targets5.permute(2, 0, 1).to(device)
        batch_size = targets.shape[1]
        output1 = model1(data, targets1, batch_size) #100:300 -> 300:500
        output2 = model2(output1, targets2, batch_size) #300:500 -> 500:700
        output3 = model3(output2,targets3,batch_size) #500:700 -> 700:900
        data2 = torch.cat((output2, output3), dim=0) #500:900
        output4 = model4(data2,targets4,batch_size) #500:900 -> 900:1300
        output5 = model5(output4,targets5,batch_size) #900:1300 -> 1300:1700
        output = torch.cat((output1, output2, output3, output4, output5), dim=0)
        total_loss += criterion(output, targets)
    #print(total_loss, batch_idx)
    print(f"Test Loss: {total_loss.item()/(batch_idx+1):.4f}")




