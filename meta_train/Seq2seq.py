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
        return out, h_n

class Seq2seq(nn.Module):
    def __init__(self, encoder, decoder):
        super(Seq2seq, self).__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, x, target, batch_size, teacher_forcing_ratio=0.5):
        # Start decoding with the initial input being the first element of the target
        total_seq = target.shape[0]
        outputs = torch.zeros(total_seq, batch_size, 1).to(device)

        # Encoder output
        r_out, h_n = self.encoder(x)

        # Initial input to the decoder is typically the start token,
        # but here we start with the first target sequence input
        decoder_input = target[0].unsqueeze(0)  # Assuming target is of shape [seq_len, batch_size, 1]

        for t in range(0, total_seq):
            decoder_output, h_n = self.decoder(decoder_input, h_n)
            #print(decoder_output.shape)
            outputs[t,:, :] = decoder_output.squeeze(0)

            # Determine whether to use teacher forcing
            use_teacher_forcing = True if torch.rand(1).item() < teacher_forcing_ratio else False
            decoder_input = (target[t].unsqueeze(0) if use_teacher_forcing else decoder_output)

        return outputs
