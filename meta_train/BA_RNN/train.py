import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import torch.onnx
from torchvision import transforms
from torch import nn
import torch.nn.init as init
from dataset_process.dataset_full_test_1 import EMDataset
import matplotlib.pyplot as plt
from model import BA_RNN
import random
import numpy as np

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def set_seed(seed=42):
    random.seed(seed)         # Python 内置 random 生成器
    np.random.seed(seed)      # Numpy 随机数生成器
    torch.manual_seed(seed)   # PyTorch CPU 随机种子
    torch.cuda.manual_seed(seed)  # PyTorch GPU 随机种子（单个 GPU）
    torch.cuda.manual_seed_all(seed)  # PyTorch 多 GPU（如果有的话）

    # 保证 cudNN 计算确定性
    torch.backends.cudnn.deterministic = True  
    torch.backends.cudnn.benchmark = False  

set_seed(42)  # 固定随机种子

cwd = os.getcwd()
new_data = True  # 是否使用新的数据(True) or 旧数据(False)
# filename = './dataset/Ex_data_average_final_set.mat'  ##load the .mat file to the current directory and change the name here
# #HV_input1 = 'Ex_test_a'                         ##variable name for the HV in the .mat.file
# HV_input1 = 'Ex_train_a'
# new_data = False  # 是否使用新的数据

if new_data:
    filename = './dataset/dataset.mat'  ##load the .mat file to the current directory and change the name here
    #HV_input1 = 'Ex_test_a'                         ##variable name for the HV in the .mat.file
    HV_input1 = 'train_data'

else:
    filename = './dataset/Ex_data_average_final_set.mat'  ##load the .mat file to the current directory and change the name here
    #HV_input1 = 'Ex_test_a'                         ##variable name for the HV in the .mat.file
    HV_input1 = 'Ex_train_a'



dir = os.path.join(cwd,filename)

def split_params(module, attn_keywords=("inter_batch_attn",'projection','de_projection')):
    attn_params, rnn_params = [], []
    for n, p in module.named_parameters():
        if any(k in n for k in attn_keywords):
            attn_params.append(p)
        else:
            rnn_params.append(p)
    return attn_params, rnn_params

eval_batch_size = 64
lr_rnn = 0.001
lr_attn = 0.001
epochs = 50
full_dataset= EMDataset(dir, HV_input1, 'train', transform=transforms.ToTensor(), new_data=new_data)
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=eval_batch_size, shuffle=True)
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=eval_batch_size, shuffle=False)


encoder = BA_RNN.Encoder_RNN(1, 256, 4)
decoder = BA_RNN.Decoder_RNN(256, 1, 4)

if new_data:
    model1 = BA_RNN.Seq2seq(encoder, decoder).to(device)
    model2 = BA_RNN.Seq2seq(encoder, decoder).to(device)
    model3 = BA_RNN.Seq2seq(encoder, decoder).to(device)
    model4 = BA_RNN.Seq2seq(encoder, decoder).to(device)
    attn1, rnn1 = split_params(model1)
    attn2, rnn2 = split_params(model2)
    attn3, rnn3 = split_params(model3)
    attn4, rnn4 = split_params(model4)
    optimizer1 = torch.optim.Adam([{"params": attn1, "lr": lr_attn },{"params": rnn1,  "lr": lr_rnn}])
    optimizer2 = torch.optim.Adam([{"params": attn2, "lr": lr_attn },{"params": rnn2,  "lr": lr_rnn}])
    optimizer3 = torch.optim.Adam([{"params": attn3, "lr": lr_attn },{"params": rnn3,  "lr": lr_rnn}])
    optimizer4 = torch.optim.Adam([{"params": attn4, "lr": lr_attn },{"params": rnn4,  "lr": lr_rnn}])
    # scheduler1 = torch.optim.lr_scheduler.ExponentialLR(optimizer1, gamma=0.95)
    # scheduler2 = torch.optim.lr_scheduler.ExponentialLR(optimizer2, gamma=0.95)
    # scheduler3 = torch.optim.lr_scheduler.ExponentialLR(optimizer3, gamma=0.95)
    # scheduler4 = torch.optim.lr_scheduler.ExponentialLR(optimizer4, gamma=0.95)
    scheduler1 = torch.optim.lr_scheduler.OneCycleLR(optimizer1, max_lr=[lr_attn, lr_rnn], steps_per_epoch=len(train_loader), epochs=epochs)
    scheduler2 = torch.optim.lr_scheduler.OneCycleLR(optimizer2, max_lr=[lr_attn, lr_rnn], steps_per_epoch=len(train_loader), epochs=epochs)
    scheduler3 = torch.optim.lr_scheduler.OneCycleLR(optimizer3, max_lr=[lr_attn, lr_rnn], steps_per_epoch=len(train_loader), epochs=epochs)
    scheduler4 = torch.optim.lr_scheduler.OneCycleLR(optimizer4, max_lr=[lr_attn, lr_rnn], steps_per_epoch=len(train_loader), epochs=epochs)
else:
    model1 = BA_RNN.Seq2seq(encoder, decoder).to(device)
    model2 = BA_RNN.Seq2seq(encoder, decoder).to(device)
    model3 = BA_RNN.Seq2seq(encoder, decoder).to(device)
    attn1, rnn1 = split_params(model1)
    attn2, rnn2 = split_params(model2)  
    attn3, rnn3 = split_params(model3)
    optimizer1 = torch.optim.Adam([{"params": attn1, "lr": lr_attn },{"params": rnn1,  "lr": lr_rnn}])
    optimizer2 = torch.optim.Adam([{"params": attn2, "lr": lr_attn},{"params": rnn2,  "lr": lr_rnn}])
    optimizer3 = torch.optim.Adam([{"params": attn3, "lr": lr_attn},{"params": rnn3,  "lr": lr_rnn}])
    # scheduler1 = torch.optim.lr_scheduler.ExponentialLR(optimizer1, gamma=0.95)
    # scheduler2 = torch.optim.lr_scheduler.ExponentialLR(optimizer2, gamma=0.95)
    # scheduler3 = torch.optim.lr_scheduler.ExponentialLR(optimizer3, gamma=0.95)
    scheduler1 = torch.optim.lr_scheduler.OneCycleLR(optimizer1, max_lr=[lr_attn, lr_rnn], steps_per_epoch=len(train_loader), epochs=epochs)
    scheduler2 = torch.optim.lr_scheduler.OneCycleLR(optimizer2, max_lr=[lr_attn, lr_rnn], steps_per_epoch=len(train_loader), epochs=epochs)
    scheduler3 = torch.optim.lr_scheduler.OneCycleLR(optimizer3, max_lr=[lr_attn, lr_rnn], steps_per_epoch=len(train_loader), epochs=epochs)
criterion = nn.MSELoss()

# scheduler1 = torch.optim.lr_scheduler.OneCycleLR(optimizer1, max_lr=lr, steps_per_epoch=len(dataloader), epochs=epochs)
# scheduler2 = torch.optim.lr_scheduler.OneCycleLR(optimizer2, max_lr=lr, steps_per_epoch=len(dataloader), epochs=epochs)
# scheduler3 = torch.optim.lr_scheduler.OneCycleLR(optimizer3, max_lr=lr, steps_per_epoch=len(dataloader), epochs=epochs)
# scheduler4 = torch.optim.lr_scheduler.OneCycleLR(optimizer4, max_lr=lr, steps_per_epoch=len(dataloader), epochs=epochs)

total_loss = []
val_total_loss = []
for epoch in range(epochs):
    if new_data:
        model1.train()
        model2.train()
        model3.train()
        model4.train()
        loss_sum = 0
        lr1 = scheduler1.get_last_lr()
        for batch_idx, (ori_data) in enumerate(train_loader):
            # data = ori_data[:, :, 100:300]
            # targets = ori_data[:, :, 300:1700]
            data = ori_data[:, :, 100:500]
            targets = ori_data[:, :, 500:2500]
            data = data.permute(2,0,1)
            targets = targets.permute(2,0,1)
            #print(data.shape) [200, 128 ,1] [seq, batch_size, value]
            data = data.to(device)
            targets = targets.to(device)
            batch_size = targets.shape[1]
            outputs1 = model1(data,targets,batch_size)
            # outputs2 = model2(data1)
            # data2 = torch.cat((data1,outputs2),dim=1)
            # outputs3 = model3(data2)
            # output = torch.cat((outputs1, outputs2, outputs3), dim=1)
            outputs2 = model2(outputs1,targets,batch_size)
            outputs3 = model3(outputs2,targets,batch_size)
            data1 = torch.cat((outputs2,outputs3),dim=0)
            outputs4 = model4(data1,targets,batch_size)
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


        train_loss = loss_sum.item() / (batch_idx + 1)
        total_loss.append(train_loss)
        # 验证
        model1.eval()
        model2.eval()
        model3.eval()
        model4.eval()
        val_loss_sum = 0.
        with torch.no_grad():
            for val_batch_idx, (ori_data) in enumerate(val_loader):
                data = ori_data[:, :, 100:500]
                targets = ori_data[:, :, 500:2500]
                data = data.permute(2, 0, 1).to(device)
                targets = targets.permute(2, 0, 1).to(device)

                output1 = model1(data,targets,batch_size)
                output2 = model2(output1,targets,batch_size)
                output3 = model3(output2,targets,batch_size)
                data1 = torch.cat((output2, output3), dim=0)
                output4 = model4(data1,targets,batch_size)
                output = torch.cat((output1, output2, output3, output4), dim=0)
                val_loss_sum += criterion(output, targets).item()

        val_loss = val_loss_sum / (val_batch_idx + 1)
        val_total_loss.append(val_loss)
        print(f"Epoch [{epoch + 1}/50], lr:{lr1[0],lr1[1]}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        folder_name = './meta_train/BA_RNN/models'
        if not os.path.exists(folder_name):
            os.makedirs(folder_name)

        torch.save(model1.state_dict(), './meta_train/BA_RNN/models/ND_model1.ckpt')
        torch.save(model2.state_dict(), './meta_train/BA_RNN/models/ND_model2.ckpt')
        torch.save(model3.state_dict(), './meta_train/BA_RNN/models/ND_model3.ckpt')
        torch.save(model4.state_dict(), './meta_train/BA_RNN/models/ND_model4.ckpt')

    else:
        model1.train()
        model2.train()
        model3.train()
        loss_sum = 0
        lr1 = scheduler1.get_last_lr()[0]
        for batch_idx, (ori_data) in enumerate(train_loader):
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
        # outputs2 = model2(outputs1,targets,batch_size)
        # outputs3 = model3(outputs2,targets,batch_size)
        # data1 = torch.cat((outputs2,outputs3),dim=0)
        # outputs4 = model4(data1,targets,batch_size)
        # output = torch.cat((outputs1,outputs2,outputs3,outputs4),dim=0)
            loss = criterion(output, targets)
        #print(device)
        #print(f'epoch{epoch}, loss:{loss}')

            optimizer1.zero_grad()
            optimizer2.zero_grad()
            optimizer3.zero_grad()
        #optimizer4.zero_grad()
            loss.backward()
            optimizer1.step()
            optimizer2.step()
            optimizer3.step()
        #optimizer4.step()
            loss_sum += loss
            scheduler1.step()
            scheduler2.step()
            scheduler3.step()
        train_loss = loss_sum.item() / (batch_idx + 1)
        total_loss.append(train_loss)

        # 验证
        model1.eval()
        model2.eval()
        model3.eval()

        val_loss_sum = 0.
        with torch.no_grad():
            for val_batch_idx, (ori_data) in enumerate(val_loader):
                data = ori_data[:, :, 100:300]
                targets = ori_data[:, :, 300:1700]
                data = data.permute(2, 0, 1).to(device)
                targets = targets.permute(2, 0, 1).to(device)

                outputs1 = model1(data,targets,batch_size)
                data1 = torch.cat((data,outputs1),dim=0)
                outputs2 = model2(data1,targets,batch_size)
                data2 = torch.cat((data1,outputs2),dim=0)
                outputs3 = model3(data2,targets,batch_size)
                output = torch.cat((outputs1, outputs2, outputs3), dim=0)

                val_loss_sum += criterion(output, targets).item()

        val_loss = val_loss_sum / (val_batch_idx + 1)
        val_total_loss.append(val_loss)
        print(f"Epoch [{epoch + 1}/50], lr:{lr1}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        folder_name = './meta_train/BA_RNN/models'
        if not os.path.exists(folder_name):
            os.makedirs(folder_name)

        torch.save(model1.state_dict(), './meta_train/BA_RNN/models/model1.ckpt')
        torch.save(model2.state_dict(), './meta_train/BA_RNN/models/model2.ckpt')
        torch.save(model3.state_dict(), './meta_train/BA_RNN/models/model3.ckpt')


base_dir = os.path.dirname(os.path.abspath(__file__))
logs_dir = os.path.join(base_dir, "logs")

# 创建日志目录
os.makedirs(logs_dir, exist_ok=True)

# 生成保存文件的路径
file_path = os.path.join(logs_dir, "loss_log.txt")

# 保存文件
with open(file_path, "w") as file:
    for epoch, (train_l, val_l) in enumerate(zip(total_loss, val_total_loss), 1):
        file.write(f"Epoch {epoch}, Train Loss: {train_l:.4f}, Val Loss: {val_l:.4f}")
        file.write("\n")

plt.figure()
plt.plot(total_loss, label='Training Loss')
plt.plot(val_total_loss, label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training and Validation Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()





# test
cwd = os.getcwd()



if new_data:
    filename = './dataset/dataset.mat'  ##load the .mat file to the current directory and change the name here
    HV_input1 = 'test_data'  ##variable name for the HV in the .mat.file

else:
    filename = './dataset/Ex_data_average_final_set.mat'  ##load the .mat file to the current directory and change the name here
    HV_input1 = 'Ex_test_a'  ##variable name for the HV in the .mat.file

dir = os.path.join(cwd, filename)

test = EMDataset(dir, HV_input1, 'test', transform=transforms.ToTensor(), new_data= new_data)
dataloader = torch.utils.data.DataLoader(test, batch_size=128)
if new_data:
    model1.load_state_dict(torch.load('./meta_train/BA_RNN/models/ND_model1.ckpt', weights_only=True))
    model2.load_state_dict(torch.load('./meta_train/BA_RNN/models/ND_model2.ckpt', weights_only=True))
    model3.load_state_dict(torch.load('./meta_train/BA_RNN/models/ND_model3.ckpt', weights_only=True))
    model4.load_state_dict(torch.load('./meta_train/BA_RNN/models/ND_model4.ckpt', weights_only=True))
    model1.eval()
    model2.eval()
    model3.eval()
    model4.eval()
    total_loss = 0.
    with torch.no_grad():
        for batch_idx, (ori_data) in enumerate(dataloader):
            # data = ori_data[:, :,100:300]
            # targets = ori_data[:, :, 300:1700]
            data = ori_data[:, :,100:500]
            targets = ori_data[:, :, 500:2500]
            data = data.permute(2, 0, 1)
            targets = targets.permute(2, 0,1)
            data = data.to(device)
            targets = targets.to(device)
            batch_size = targets.shape[1]
            output1 = model1(data,targets,batch_size) #0:125 -> 125:250
            # output2 = model2(data1) #0:250 -> 250:500
            # data2 = torch.cat((data1,output2),dim=1)
            # output3 = model3(data2) #0:500 -> 500:1000
            # output = torch.cat((output1, output2, output3), dim=1)
            # total_loss += criterion(output, targets)
            output2 = model2(output1,targets,batch_size)
            output3 = model3(output2,targets,batch_size)
            data1 = torch.cat((output2,output3),dim=0)
            output4 = model4(data1,targets,batch_size)
            output = torch.cat((output1,output2,output3,output4),dim=0)
            total_loss += criterion(output, targets)
        #print(total_loss, batch_idx)
        print(f"Test Loss: {total_loss.item()/(batch_idx+1):.4f}")
else:
    model1.load_state_dict(torch.load('./meta_train/BA_RNN/models/model1.ckpt', weights_only=True))
    model2.load_state_dict(torch.load('./meta_train/BA_RNN/models/model2.ckpt', weights_only=True))
    model3.load_state_dict(torch.load('./meta_train/BA_RNN/models/model3.ckpt', weights_only=True))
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
            # total_loss += criterion(output, targets)
            # output2 = model2(output1,targets,batch_size)
            # output3 = model3(output2,targets,batch_size)
            # data1 = torch.cat((output2,output3),dim=0)
            # output4 = model4(data1,targets,batch_size)
            # output = torch.cat((output1,output2,output3,output4),dim=0)
            total_loss += criterion(output, targets)
        #print(total_loss, batch_idx)
        print(f"Test Loss: {total_loss.item()/(batch_idx+1):.4f}")

with open(file_path, "a") as file:
    file.write(f"Test Loss: {total_loss.item()/(batch_idx+1):.4f}\n")




