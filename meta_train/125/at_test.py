import os
import torch
import torch.onnx
from torchvision import transforms
from torch import nn
from dataset_process.dataset_full_test_1 import EMDataset
import matplotlib
import numpy as np
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import attention
import pandas as pd

device = 'cuda' if torch.cuda.is_available() else 'cpu'
cwd = os.getcwd()
filename = '../../dataset/Ex_data_average_final_set.mat'  ##load the .mat file to the current directory and change the name here
HV_input1 = 'Ex_test_a'  ##variable name for the HV in the .mat.file
dir = os.path.join(cwd, filename)

test = EMDataset(dir, HV_input1, 'test', transform=transforms.ToTensor())
dataloader = torch.utils.data.DataLoader(test, batch_size=128, shuffle=True)
criterion = nn.MSELoss()

#at = attention.Attention(30,30).to(device)
at = attention.MultiplicativeAttention(200, 200)
encoder = attention.Encoder_RNN(1, 200, 4).to(device)
decoder = attention.Decoder_RNN(200, 1, 4, at).to(device)
model1 = attention.Seq2seq(encoder, decoder).to(device)
model2 = attention.Seq2seq(encoder, decoder).to(device)
model3 = attention.Seq2seq(encoder, decoder).to(device)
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
            data = data.permute(2, 0, 1)
            targets = targets.permute(2, 0, 1)
            data = data.to(device)
            targets = targets.to(device)
            batch_size = targets.shape[1]
            output1,_ = model1(data, targets, batch_size) #100:300 -> 300:500
            data1 = torch.cat((data, output1),dim=0)
            output2,_ = model2(data1, targets, batch_size) #300:500 -> 500:700
            data2 = torch.cat((data1,output2),dim=0)
            output3,_ = model3(data2, targets,batch_size) #500:700 -> 700:900
            output = torch.cat((output1, output2, output3), dim=0)
            total_loss += criterion(output, targets)

    return data, output, targets, ori_data, total_loss / (batch_idx + 1)



if __name__ == "__main__":
    model1.load_state_dict(torch.load('./models/model1_ma.ckpt'))
    model2.load_state_dict(torch.load('./models/model2_ma.ckpt'))
    model3.load_state_dict(torch.load('./models/model3_ma.ckpt'))



    ##evaluate the model
    criterion = nn.MSELoss()


    data, predict, target, total_data, loss = evaluate()
    print(loss)

    data = data.permute(1,2,0)
    predict = predict.permute(1,2,0)
    target = target.permute(1,2,0)
    predict = predict.cpu().detach().numpy()
    target = target.cpu().detach().numpy()
    data = data.cpu().detach().numpy()


    #one sample result plot
    plt.plot(predict[0,0,:], marker='o', markerfacecolor='red', markersize=2, color='blue', linewidth=1,
                 label="predicted")
    plt.plot(target[0,0,:], marker='*', markerfacecolor='yellow', markersize=2, color='purple', linewidth=1,
                 label="actual")
    #plt.xlim(8,64)
    plt.legend()
    plt.show()
    plt.savefig('sample_raw_prediction_waveform_at.pdf')
    plt.close()

    df = pd.DataFrame({
        "Predicted": predict[0, 0, :],
        "Actual": target[0, 0, :]
    })

    # 保存 DataFrame 为 CSV 文件
    df.to_csv("predicted_vs_actual_at.csv", index=False)

    #save predicted result and target result to .mat file
    import scipy.io as sio
    my_dictonary = {}
    newkey = 'predict'
    my_dictonary[newkey] = predict
    newkey = 'target'
    my_dictonary[newkey] = target
    sio.savemat('test_output_metamaterial.mat', my_dictonary)
    print('metamaterial demo finished')
