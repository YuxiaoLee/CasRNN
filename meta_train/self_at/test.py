import os
import torch
import torch.onnx
from torchvision import transforms
from torch import nn
from dataset_process.dataset_full_test_1 import EMDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import self_at
import seaborn as sns
import pandas as pd

device = 'cuda' if torch.cuda.is_available() else 'cpu'
cwd = os.getcwd()
filename = '../../dataset/Ex_data_average_final_set.mat'  ##load the .mat file to the current directory and change the name here
HV_input1 = 'Ex_test_a'  ##variable name for the HV in the .mat.file
# filename = '../../dataset/dataset.mat'  ##load the .mat file to the current directory and change the name here
# HV_input1 = 'test_data'  ##variable name for the HV in the .mat.file
dir = os.path.join(cwd, filename)

test = EMDataset(dir, HV_input1, 'test', transform=transforms.ToTensor())
dataloader = torch.utils.data.DataLoader(test, batch_size=1, shuffle=None)
criterion = nn.MSELoss()

eval_batch_size = 256
embed_dim = 256
input_size = 1
hidden_size = 256
lr = 0.001
num_layers = 4
epochs = 100

encoder = self_at.Encoder_RNN(1, hidden_size, num_layers)
decoder = self_at.Decoder_RNN(embed_dim, hidden_size, 1, num_layers)

model1 = self_at.Seq2seq(encoder, decoder, embed_dim).to(device)
model2 = self_at.Seq2seq(encoder, decoder, embed_dim).to(device)
model3 = self_at.Seq2seq(encoder, decoder, embed_dim).to(device)
model4 = self_at.Seq2seq(encoder, decoder, embed_dim).to(device)

model1.eval()
model2.eval()
model3.eval()
model4.eval()

def evaluate(data_to_evaluate):
    # Turn on evaluation mode which disables dropout.
    total_loss = 0.
    with torch.no_grad():
        for ori_data in [data_to_evaluate]:
            data = ori_data[:,100:300].unsqueeze(0)
            targets = ori_data[:,300:1700].unsqueeze(0)
            data = data.permute(2, 0, 1)
            targets = targets.permute(2, 0, 1)
            data = data.to(device)
            targets = targets.to(device)
            print(data.size(), targets.size())
            output1, attn_weight1 = model1(data, targets, 1)  # 0:125 -> 125:250
            data1 = torch.cat((data, output1), dim=0)
            output2, attn_weight2 = model2(data1, targets, 1)  # 0:250 -> 250:500
            data2 = torch.cat((data1, output2), dim=0)
            output3, attn_weight3 = model3(data2, targets, 1)  # 0:500 -> 500:1000
            output = torch.cat((output1, output2, output3), dim=0)
            total_loss += criterion(output, targets)
    return data, output, targets, ori_data, total_loss, attn_weight1, attn_weight2, attn_weight3


if __name__ == "__main__":
    model1.load_state_dict(torch.load('./models/model1.ckpt'))
    model2.load_state_dict(torch.load('./models/model2.ckpt'))
    model3.load_state_dict(torch.load('./models/model3.ckpt'))
    model4.load_state_dict(torch.load('./models/model4.ckpt'))

    # Evaluate the model
    criterion = nn.MSELoss()

    # Select specific data from the dataset
    t = 50
    selected_data = torch.tensor(test[t])

    # Evaluate the model using the selected data
    data, predict, target, total_data, loss, attn_weight1, attn_weight2, attn_weight3 = evaluate(selected_data)

    data = data.permute(1,2,0)
    predict = predict.permute(1,2,0)
    target = target.permute(1,2,0)
    print(loss)

    predict = predict.cpu().detach().numpy()
    target = target.cpu().detach().numpy()
    data = data.cpu().detach().numpy()

    # One sample result plot
    plt.plot(predict[0,0,:], marker='o', markerfacecolor='red', markersize=2, color='blue', linewidth=1, label="predicted")
    plt.plot(target[0,0,:], marker='*', markerfacecolor='yellow', markersize=2, color='purple', linewidth=1, label="actual")
    plt.legend()
    plt.show()
    plt.savefig('sample_raw_prediction_waveform_500.pdf')
    plt.close()

    output_dir = "attention_plots"
    os.makedirs(output_dir, exist_ok=True)

    # Save predicted result and target result to .mat file
    my_dictionary = {}
    my_dictionary['predict'] = predict
    my_dictionary['target'] = target
    # sio.savemat('test_output_metamaterial.mat', my_dictionary)
    print('Metamaterial demo finished')

    # Save attention weight plots for each layer
    for i, tensor1 in enumerate(attn_weight1):
        plt.figure(figsize=(10, 8))
        weight1 = tensor1[0,:,:].detach().cpu().numpy()
        sns.heatmap(weight1, cmap="viridis")
        plt.title("Attention Weights - Model 1 Layer {}".format(i + 1))
        plt.xlabel("Key Sequence Position")
        plt.ylabel("Query Sequence Position")
        filename = os.path.join(output_dir, f"model1_layer_{i + 1}.png")
        plt.savefig(filename)
        plt.close()
        print(f"Image saved as {filename}")

    for i, tensor2 in enumerate(attn_weight2):
        plt.figure(figsize=(10, 8))
        weight2 = tensor2[0,:,:].detach().cpu().numpy()
        sns.heatmap(weight2, cmap="viridis")
        plt.title("Attention Weights - Model 2 Layer {}".format(i + 1))
        plt.xlabel("Key Sequence Position")
        plt.ylabel("Query Sequence Position")
        filename = os.path.join(output_dir, f"model2_layer_{i + 1}.png")
        plt.savefig(filename)
        plt.close()
        print(f"Image saved as {filename}")

    for i, tensor3 in enumerate(attn_weight3):
        plt.figure(figsize=(10, 8))
        weight3 = tensor3[0,:,:].detach().cpu().numpy()
        sns.heatmap(weight3, cmap="viridis")
        plt.title("Attention Weights - Model 3 Layer {}".format(i + 1))
        plt.xlabel("Key Sequence Position")
        plt.ylabel("Query Sequence Position")
        filename = os.path.join(output_dir, f"model3_layer_{i + 1}.png")
        plt.savefig(filename)
        plt.close()
        print(f"Image saved as {filename}")

    # for i, tensor4 in enumerate(attn_weight4):
    #     plt.figure(figsize=(10, 8))
    #     weight4 = tensor4[0,:,:].detach().cpu().numpy()
    #     sns.heatmap(weight4, cmap="viridis")
    #     plt.title("Attention Weights - Model 3 Layer {}".format(i + 1))
    #     plt.xlabel("Key Sequence Position")
    #     plt.ylabel("Query Sequence Position")
    #     filename = os.path.join(output_dir, f"model3_layer_{i + 1}.png")
    #     plt.savefig(filename)
    #     plt.close()
    #     print(f"Image saved as {filename}")
