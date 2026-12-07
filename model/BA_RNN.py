import torch
import torch.onnx
from torch import nn

device = 'cuda' if torch.cuda.is_available() else 'cpu'

class RevIN(nn.Module):
    def __init__(self,eps=1e-5):
        """
        RevIN 
        """
        super(RevIN, self).__init__()
        self.eps = eps

    def forward(self, x, mode='norm'):
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        else:
            raise NotImplementedError("Mode must be 'norm' or 'denorm'")


        return x

    def _get_statistics(self, x):
        self.mean = torch.mean(x, dim=1, keepdim=True).detach()
        self.stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True,unbiased=False) + self.eps).detach()

    def _normalize(self, x):
        return (x - self.mean) / self.stdev

    def _denormalize(self, x):
        return x * self.stdev + self.mean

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

class InterBatchAttention(nn.Module):
    def __init__(self, d_model, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, num_heads=num_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):  # x: [B, T, D]
        x = x.transpose(0, 1)  # [T, B, D]
        attn_out, _ = self.attn(x, x, x)  # 跨样本 attention
        x = self.norm1(x + attn_out)
        ff_output = self.ff(x)
        x = self.norm2(x + ff_output)
        x = x.transpose(0, 1)  # [B, T, D]
        return x
    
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
        self.inter_batch_attn = InterBatchAttention(256, 8, 512, dropout=0.1)
        self.projection = nn.Linear(1,256)
        self.de_projection = nn.Linear(256, 1)
        self.RevIN = RevIN()
        self.elu = nn.ELU()


    def forward(self, x, target, batch_size):
        #  x : [seq, batch_size, value]
        total_seq = target.shape[0]
        out = torch.zeros(batch_size, total_seq, 1).to(device)
        x_ori = x.clone()
        x = x.permute(1, 0, 2)
        x = self.RevIN(x, mode='norm')
        x = self.projection(x)
        x = self.elu(x)
        x = self.inter_batch_attn(x)  # Apply inter-batch attention
        x = self.de_projection(x)
        x = self.elu(x)
        # x = self.RevIN(x, mode='denorm')
        x = x.permute(1, 0, 2)
        x = x + x_ori
  
        r_out, h_n = self.encoder(x)
        out = self.decoder(x, h_n) # [seq_len,batch_size, hidden_size] -> [seq_len, batch, output_size]
        # out = self.decoder(x)
        return out



