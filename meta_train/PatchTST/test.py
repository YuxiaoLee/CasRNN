import os
import torch
import torch.onnx
from torchvision import transforms
from torch import nn
from dataset_process.dataset_full_test_1 import EMDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import PatchTST
import pandas as pd

device = 'cuda' if torch.cuda.is_available() else 'cpu'
cwd = os.getcwd()
filename = '../../dataset/Ex_data_average_final_set.mat'  ##load the .mat file to the current directory and change the name here
HV_input1 = 'Ex_test_a'  ##variable name for the HV in the .mat.file
# filename = '../../dataset/dataset.mat'  ##load the .mat file to the current directory and change the name here
# HV_input1 = 'test_data'  ##variable name for the HV in the .mat.file
dir = os.path.join(cwd, filename)

test = EMDataset(dir, HV_input1, 'test', transform=transforms.ToTensor())
dataloader = torch.utils.data.DataLoader(test, batch_size=64, shuffle=None)
criterion = nn.MSELoss()

input_dim = 1  # Multivariate time series
patch_len = 16
d_model = 256
num_heads = 16
ff_dim = 512
num_layers = 4

model1 = PatchTST.Patchtst(input_dim, patch_len, d_model, num_heads, ff_dim, num_layers, 200, 200).to(device)
model2 = PatchTST.Patchtst(input_dim, patch_len, d_model, num_heads, ff_dim, num_layers, 400, 400).to(device)
model3 = PatchTST.Patchtst(input_dim, patch_len, d_model, num_heads, ff_dim, num_layers, 800, 800).to(device)
model1.eval()
model2.eval()
model3.eval()


def evaluate():
    # Turn on evaluation mode which disables dropout.
    total_loss = 0.
    with torch.no_grad():
        for batch_idx, (ori_data) in enumerate(dataloader):
            data = ori_data[:, :, 100:300]
            targets = ori_data[:, :, 300:1700]
            data = data.permute(0, 2, 1)
            targets = targets.permute(0, 2 ,1)
            data = data.to(device)
            targets = targets.to(device)
            batch_size = targets.shape[1]
            output1 = model1(data)  # 0:125 -> 125:250
            data1 = torch.cat((data, output1), dim=1)
            output2 = model2(data1)  # 0:250 -> 250:500
            data2 = torch.cat((data1, output2), dim=1)
            output3 = model3(data2)  # 0:500 -> 500:1000
            output = torch.cat((output1, output2, output3), dim=1)
            # output2 = model2(output1, targets, batch_size)
            # output3 = model3(output2, targets, batch_size)
            # data1 = torch.cat((output2, output3), dim=0)
            # output4 = model4(data1, targets, batch_size)
            # output = torch.cat((output1, output2, output3, output4), dim=0)
            total_loss += criterion(output, targets)
        print(total_loss, batch_idx)
    return data, output, targets, ori_data, total_loss / (batch_idx + 1)



if __name__ == "__main__":
    model1.load_state_dict(torch.load('./models/model1.ckpt'))
    model2.load_state_dict(torch.load('./models/model2.ckpt'))
    model3.load_state_dict(torch.load('./models/model3.ckpt'))
    # model4.load_state_dict(torch.load('./models/model4.ckpt'))



    ##evaluate the model
    criterion = nn.MSELoss()


    data, predict, target, total_data, loss = evaluate()
    print(loss)


    predict = predict.cpu().detach().numpy()
    target = target.cpu().detach().numpy()
    data = data.cpu().detach().numpy()
    # # 将 numpy 数组转换为 DataFrame
    # df = pd.DataFrame(predict[0,0,:])
    #
    # # 保存为 Excel 文件
    # df.to_excel("predict.xlsx", index=False)

    #one sample result plot
    plt.plot(predict[0,:,0], marker='o', markerfacecolor='red', markersize=2, color='blue', linewidth=1,
                 label="predicted")
    plt.plot(target[0,:,0], marker='*', markerfacecolor='yellow', markersize=2, color='purple', linewidth=1,
                 label="actual")
    # plt.plot(predict[0,0,200:], marker='o', markerfacecolor='red', markersize=2, color='blue', linewidth=1,
    #              label="predicted")
    # plt.plot(target[0,0,200:], marker='*', markerfacecolor='yellow', markersize=2, color='purple', linewidth=1,
    #              label="actual")
    plt.legend()
    plt.show()
    plt.savefig('sample_raw_prediction_waveform.pdf')
    plt.close()


    #save predicted result and target result to .mat file
    my_dictonary = {}
    newkey = 'predict'
    my_dictonary[newkey] = predict
    newkey = 'target'
    my_dictonary[newkey] = target
    #sio.savemat('test_output_metamaterial.mat', my_dictonary)
    print('metamaterial demo finished')
