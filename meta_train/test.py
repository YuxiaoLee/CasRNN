import os
import torch
import torch.onnx
from torchvision import transforms
from torch import nn
from dataset_full_test_1.dataset_full_test_1 import EMDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import RNN

device = 'cuda' if torch.cuda.is_available() else 'cpu'
cwd = os.getcwd()
filename = '../dataset/Ex_data_average_final_set.mat'  ##load the .mat file to the current directory and change the name here
HV_input1 = 'Ex_test_a'  ##variable name for the HV in the .mat.file
dir = os.path.join(cwd, filename)

test = EMDataset(dir, HV_input1, 'test', transform=transforms.ToTensor())
dataloader = torch.utils.data.DataLoader(test, batch_size=128, shuffle=True)
criterion = nn.MSELoss()


encoder = RNN.Encoder_RNN(1, 200, 4).to(device)
decoder = RNN.Decoder_RNN(200, 1, 4).to(device)
model1 = RNN.Seq2seq(encoder, decoder).to(device)
model2 = RNN.Seq2seq(encoder, decoder).to(device)
model3 = RNN.Seq2seq(encoder, decoder).to(device)
model4 = RNN.Seq2seq(encoder, decoder).to(device)
model5 = RNN.Seq2seq(encoder, decoder).to(device)
model1.eval()
model2.eval()
model3.eval()
model4.eval()
model5.eval()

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
            output1 = model1(data, targets, batch_size) #100:300 -> 300:500
            output2 = model2(output1, targets, batch_size) #300:500 -> 500:700
            output3 = model3(output2,targets,batch_size) #500:700 -> 700:900
            data2 = torch.cat((output2, output3), dim=0) #500:900
            output4 = model4(data2,targets,batch_size) #500:900 -> 900:1300
            output5 = model5(output4,targets,batch_size) #900:1300 -> 1300:1700
            output = torch.cat((output1, output2, output3, output4, output5), dim=0)
            total_loss += criterion(output, targets)
        print(total_loss, batch_idx)
    return data, output, targets, ori_data, total_loss / (batch_idx + 1)



if __name__ == "__main__":
    model1.load_state_dict(torch.load('./models/model1.ckpt'))
    model2.load_state_dict(torch.load('./models/model2.ckpt'))
    model3.load_state_dict(torch.load('./models/model3.ckpt'))
    model4.load_state_dict(torch.load('./models/model4.ckpt'))
    model5.load_state_dict(torch.load('./models/model5.ckpt'))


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
    plt.legend()
    plt.show()
    plt.savefig('sample_raw_prediction_waveform(wo_at).pdf')
    plt.close()


    #save predicted result and target result to .mat file
    my_dictonary = {}
    newkey = 'predict'
    my_dictonary[newkey] = predict
    newkey = 'target'
    my_dictonary[newkey] = target
    #sio.savemat('test_output_metamaterial.mat', my_dictonary)
    print('metamaterial demo finished')
