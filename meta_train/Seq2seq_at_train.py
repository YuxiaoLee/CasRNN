import os
import torch.onnx
from torchvision import transforms
from torch import nn, optim
from dataset_full_test_1.dataset_full_test_1 import EMDataset
import matplotlib.pyplot as plt
import Seq2seq_attention

device = 'cuda' if torch.cuda.is_available() else 'cpu'

cwd = os.getcwd()
filename = '../dataset/Ex_data_average_final_set.mat'  ##load the .mat file to the current directory and change the name here
#HV_input1 = 'Ex_test_a'                         ##variable name for the HV in the .mat.file
HV_input1 = 'Ex_train_a'
dir = os.path.join(cwd,filename)


eval_batch_size = 128
train = EMDataset(dir, HV_input1, 'train', transform=transforms.ToTensor())
dataloader = torch.utils.data.DataLoader(train,batch_size=eval_batch_size, shuffle=True)

#at = attention.Attention(60,60).to(device)
at = Seq2seq_attention.MultiplicativeAttention(200,200).to(device)
encoder = Seq2seq_attention.Encoder_RNN(1,200,4).to(device)
decoder = Seq2seq_attention.Decoder_RNN(200,1,4,at).to(device)
model1 = Seq2seq_attention.Seq2seq(encoder,decoder).to(device)
model2 = Seq2seq_attention.Seq2seq(encoder,decoder).to(device)
model3 = Seq2seq_attention.Seq2seq(encoder,decoder).to(device)
model4 = Seq2seq_attention.Seq2seq(encoder,decoder).to(device)
model5 = Seq2seq_attention.Seq2seq(encoder,decoder).to(device)

# at = Sparseattention.SparseMultiplicativeAttention(200,200,50).to(device)
# encoder = Sparseattention.Encoder_RNN(1,200,4).to(device)
# decoder = Sparseattention.Decoder_RNN(200,1,4,at).to(device)
# model1 = Sparseattention.Seq2seq(encoder,decoder).to(device)
# model2 = Sparseattention.Seq2seq(encoder,decoder).to(device)
# model3 = Sparseattention.Seq2seq(encoder,decoder).to(device)
# model4 = Sparseattention.Seq2seq(encoder,decoder).to(device)
# model5 = Sparseattention.Seq2seq(encoder,decoder).to(device)

criterion = nn.MSELoss()
optimizer1 = torch.optim.Adam(model1.parameters(), lr=0.0001)
optimizer2 = torch.optim.Adam(model2.parameters(), lr=0.0001)
optimizer3 = torch.optim.Adam(model3.parameters(), lr=0.0001)
optimizer4 = torch.optim.Adam(model4.parameters(), lr=0.0001)
optimizer5 = torch.optim.Adam(model5.parameters(), lr=0.0001)
scheduler1 = optim.lr_scheduler.ExponentialLR(optimizer1, gamma=0.97)
scheduler2 = optim.lr_scheduler.ExponentialLR(optimizer2, gamma=0.97)
scheduler3 = optim.lr_scheduler.ExponentialLR(optimizer3, gamma=0.97)
scheduler4 = optim.lr_scheduler.ExponentialLR(optimizer4, gamma=0.97)
scheduler5 = optim.lr_scheduler.ExponentialLR(optimizer5, gamma=0.97)

total_loss = []
for epoch in range(50):
    loss_sum = 0
    for batch_idx, (ori_data) in enumerate(dataloader):
        data = ori_data[:, :, 100:300]
        targets1 = ori_data[:, :, 300:500]
        targets2 = ori_data[:, :, 500:700]
        targets3 = ori_data[:, :, 700:900]
        targets4 = ori_data[:, :, 900:1300]
        targets5 = ori_data[:, :, 1300:1700]
        targets = ori_data[:, :, 300:1700]
        data = data.permute(2, 0, 1)
        targets = targets.permute(2, 0, 1)
        targets1 = targets1.permute(2, 0, 1).to(device)
        targets2 = targets2.permute(2, 0, 1).to(device)
        targets3 = targets3.permute(2, 0, 1).to(device)
        targets4 = targets4.permute(2, 0, 1).to(device)
        targets5 = targets5.permute(2, 0, 1).to(device)
        # print(data.shape) [200, 128 ,1] [seq, batch_size, value]
        data = data.to(device)
        targets = targets.to(device)
        batch_size = targets.shape[1]
        outputs1 = model1(data,targets1,batch_size)


        outputs2 = model2(outputs1,targets2,batch_size)


        outputs3= model3(outputs2,targets3,batch_size)
        data2 = torch.cat((outputs2, outputs3), dim=0) #500:900
        outputs4 = model4(data2, targets4, batch_size)  # 500:900 -> 900:1300
        outputs5 = model5(outputs4, targets5, batch_size)  # 900:1300 -> 1300:1700
        output = torch.cat((outputs1, outputs2, outputs3, outputs4, outputs5), dim=0)
        loss = criterion(output, targets)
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

    # scheduler1.step()
    # scheduler2.step()
    # scheduler3.step()
    # scheduler4.step()
    # scheduler5.step()

    # lr = scheduler1.get_last_lr()[0]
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
torch.save(model4.state_dict(), './models/model4_ma.ckpt')
torch.save(model5.state_dict(), './models/model5_ma.ckpt')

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
test_loss_total = 0
with torch.no_grad():
    for batch_idx, (test) in enumerate(dataloader):
        test_data = test[:, :, 100:300]
        test_targets = test[:, :, 300:1700]
        test_targets1 = test[:, :, 300:500]
        test_targets2 = test[:, :, 500:700]
        test_targets3 = test[:, :, 700:900]
        test_targets4 = test[:, :, 900:1300]
        test_targets5 = test[:, :, 1300:1700]
        test_data = test_data.permute(2, 0, 1)
        test_targets = test_targets.permute(2 , 0, 1)
        test_data = test_data.to(device)
        test_targets = test_targets.to(device)
        test_targets1 = test_targets1.permute(2, 0, 1).to(device)
        test_targets2 = test_targets2.permute(2, 0, 1).to(device)
        test_targets3 = test_targets3.permute(2, 0, 1).to(device)
        test_targets4 = test_targets4.permute(2, 0, 1).to(device)
        test_targets5 = test_targets5.permute(2, 0, 1).to(device)
        test_outputs1 = model1(test_data, test_targets1, batch_size=test_targets.shape[1])
        test_outputs2 = model2(test_outputs1, test_targets2, batch_size=test_targets.shape[1])
        test_outputs3 = model3(test_outputs2, test_targets3, batch_size=test_targets.shape[1])
        test_data2 = torch.cat((test_outputs2, test_outputs3), dim=0)  # 500:900
        test_outputs4 = model4(test_data2, test_targets4, batch_size=test_targets.shape[1])
        test_outputs5 = model5(test_outputs4, test_targets5, batch_size=test_targets.shape[1])
        test_output = torch.cat((test_outputs1, test_outputs2, test_outputs3, test_outputs4, test_outputs5), dim=0)
        test_loss = criterion(test_output, test_targets)
        test_loss_total += test_loss
        print(test_loss_total, batch_idx)
    print(f"Test Loss: {test_loss_total.item()/(batch_idx+1):.4f}")





