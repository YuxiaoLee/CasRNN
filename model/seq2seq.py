import torch
import torch.onnx
from torch import nn

device = 'cuda' if torch.cuda.is_available() else 'cpu'


class Encoder_RNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layer):
        super(Encoder_RNN, self).__init__()
        self.rnn = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layer,
        )

    def forward(self, x):
        r_out, h_n = self.rnn(x)
        return r_out, h_n


class Decoder_RNN(nn.Module):
    def __init__(self, hidden_size, output_size, num_layer):
        super(Decoder_RNN, self).__init__()
        self.rnn_de = nn.GRU(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layer,
        )
        self.out = nn.Linear(hidden_size, output_size)

    def forward(self, x, hidden):
        # x: [seq_len, batch_size, input_size]
        r_out, hidden = self.rnn_de(x, hidden)
        output = self.out(r_out)
        return output, hidden


class Seq2seq(nn.Module):
    def __init__(self, encoder, decoder):
        super(Seq2seq, self).__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, x, target, batch_size, teacher_forcing_ratio=0.5):
        # x: [seq_len, batch_size, input_size]
        # target: [target_seq_len, batch_size, output_size]
        encoder_output, hidden = self.encoder(x)

        # 准备好解码器输入的初始值
        decoder_input = target[0, :, :].unsqueeze(0)  # 使用target的第一个时间步作为初始输入
        outputs = []

        for t in range(0, target.size(0)):  # 从1开始，因为第0步是初始输入
            output, hidden = self.decoder(decoder_input, hidden)
            outputs.append(output)

            # 是否使用教师强制
            use_teacher_forcing = True if torch.rand(1).item() < teacher_forcing_ratio else False
            if use_teacher_forcing:
                decoder_input = target[t].unsqueeze(0)  # 使用真实的目标值作为下一个输入
            else:
                decoder_input = output  # 使用模型预测的值作为下一个输入

        outputs = torch.cat(outputs, dim=0)
        return outputs
