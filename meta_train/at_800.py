import os
import torch.onnx
from torchvision import transforms
from torch import nn
from dataset_process.dataset_full_test_1 import EMDataset
import matplotlib.pyplot as plt
from model import attention

device = 'cuda' if torch.cuda.is_available() else 'cpu'

cwd = os.getcwd()
filename = '../dataset/Ex_data_average_final_set.mat'  ##load the .mat file to the current directory and change the name here
#HV_input1 = 'Ex_test_a'                         ##variable name for the HV in the .mat.file
HV_input1 = 'Ex_train_a'
dir = os.path.join(cwd,filename)


eval_batch_size = 128
train = EMDataset(dir, HV_input1, 'train', transform=transforms.ToTensor())
dataloader = torch.utils.data.DataLoader(train,batch_size=eval_batch_size, shuffle=True)

at = attention.Attention(200, 200).to(device)
encoder = attention.Encoder_RNN(1, 200, 4).to(device)
decoder = attention.Decoder_RNN(200, 1, 4, at).to(device)
model1 = attention.Seq2seq(encoder, decoder).to(device)


criterion = nn.MSELoss()
optimizer1 = torch.optim.Adam(model1.parameters(), lr=0.01)


total_loss = []
for epoch in range(50):
    loss_sum = 0
    for batch_idx, (ori_data) in enumerate(dataloader):
        data = ori_data[:, :, 100:900]
        targets = ori_data[:, :, 900:1700]
        data = data.permute(2, 0, 1)
        targets = targets.permute(2, 0, 1)
        #print(data.shape) [200, 128 ,1] [seq, batch_size, value]
        # total_memory = torch.cuda.get_device_properties(device).total_memory
        # allocated_memory = torch.cuda.memory_allocated(device)
        # cached_memory = torch.cuda.memory_reserved(device)
        #
        # print(f"Total GPU Memory: {total_memory / 1e9} GB")
        # print(f"Allocated Memory: {allocated_memory / 1e9} GB")
        # print(f"Cached Memory: {cached_memory / 1e9} GB")

        data = data.to(device)
        targets = targets.to(device)
        batch_size = targets.shape[1]
        outputs1 = model1(data,targets,batch_size)

        # allocated_memory = torch.cuda.memory_allocated(device)
        # cached_memory = torch.cuda.memory_reserved(device)
        # print(f"Allocated Memory: {allocated_memory / 1e9} GB")
        # print(f"Cached Memory: {cached_memory / 1e9} GB")



        loss = criterion(outputs1, targets)
        print(f'epoch{epoch}, loss:{loss}')

        optimizer1.zero_grad()

        loss.backward()
        optimizer1.step()
        loss_sum += loss


    print(f"Epoch [{epoch + 1}/100], Loss: {loss_sum.item()/(batch_idx+1):.4f}")
    total_loss.append(loss_sum/(batch_idx+1))

plt.figure()
plt.plot(total_loss,label='training loss')
plt.legend()
plt.show()

torch.save(model1.state_dict(), './model1_at.ckpt')


# test
cwd = os.getcwd()
filename = '../dataset/Ex_data_average_final_set.mat'  ##load the .mat file to the current directory and change the name here
HV_input1 = 'Ex_test_a'  ##variable name for the HV in the .mat.file
dir = os.path.join(cwd, filename)

test = EMDataset(dir, HV_input1, 'test', transform=transforms.ToTensor())
dataloader = torch.utils.data.DataLoader(test, batch_size=1000)
model1.eval()
with torch.no_grad():
    for batch_idx, (test) in enumerate(dataloader):
        test_data = test[:, :, 100:300]
        test_targets = test[:, :, 300:1700]
        test_data = test_data.permute(2, 0, 1)
        test_targets = test_targets.permute(2 , 0, 1)
        test_data = test_data.to(device)
        test_targets = test_targets.to(device)
        test_outputs1 = model1(test_data, test_targets, batch_size=test_targets.shape[1])
        test_loss = criterion(test_outputs1, test_targets)
        print(f"Epoch [{epoch + 1}], Test Loss: {test_loss.item():.4f}")





