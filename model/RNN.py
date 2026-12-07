import torch
import torch.onnx
from torch import nn

device = 'cuda' if torch.cuda.is_available() else 'cpu'

class Encoder_RNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layer):
        super(Encoder_RNN, self).__init__()
        self.batchnorm = nn.BatchNorm1d(1,500)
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
            # bidirectional=True,
        )
        self.out = nn.Sequential(
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, x, hn):
        r_out, h_n = self.rnn_de(x,hn)
        out = self.out(r_out)
        return out
    # def forward(self, x):
    #     r_out, h_n = self.rnn_de(x)
    #     out = self.out(r_out)
    #     return out


class Seq2seq(nn.Module):
    def __init__(self, encoder, decoder):
        super(Seq2seq, self).__init__()
        self.encoder = encoder
        self.decoder = decoder



    def forward(self, x, target, batch_size):
        #  x : [seq, batch_size, value]
        total_seq = target.shape[0]
        out = torch.zeros(batch_size, total_seq, 1).to(device)
        r_out, h_n = self.encoder(x)
        out = self.decoder(x, h_n) # [seq_len,batch_size, hidden_size] -> [seq_len, batch, output_size]
        # out = self.decoder(x)
        return out



