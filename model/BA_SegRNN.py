import torch
import torch.onnx
from torch import nn

device = 'cuda' if torch.cuda.is_available() else 'cpu'

class RevIN_PatchEmbedding(nn.Module):
    def __init__(self, patch_size, stride, eps=1e-5):
        """
        RevIN + PatchEmbedding
        """
        super(RevIN_PatchEmbedding, self).__init__()
        self.patch_size = patch_size
        self.stride = stride
        self.eps = eps

    def forward(self, x, mode='norm'):
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        else:
            raise NotImplementedError("Mode must be 'norm' or 'denorm'")

        # 切分成补丁
        # print(x.shape)
        x = torch.cat([x, x[:,-1:].repeat(1, self.stride)], dim=-1)
        x = x.unfold(dimension=-1, size=self.patch_size, step=self.stride)  # [batch_size, num_patches, patch_size]
        return x

    def _get_statistics(self, x):
        self.mean = torch.mean(x, dim=-1, keepdim=True).detach()
        self.stdev = torch.sqrt(torch.var(x, dim=-1, keepdim=True,unbiased=False) + self.eps).detach()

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
            batch_first=True  # 设置为 True 以便输入形状为 [batch_size, seq_len, input_size]
        )

    def forward(self, x):
        r_out, h_n = self.rnn(x)
        return r_out, h_n


class Decoder_RNN(nn.Module):
    def __init__(self, input_dim, hidden_size, d_model, num_layer):
        super(Decoder_RNN, self).__init__()
        self.rnn_de = nn.GRU(
            input_size= input_dim,
            hidden_size=hidden_size,
            num_layers=num_layer,
            batch_first=True  # 设置为 True 以便输入形状为 [batch_size, seq_len, input_size]
            # bidirectional=True,
        )
        self.out = nn.Sequential(
            nn.Linear(hidden_size, d_model)
        )


    def forward(self, x, hn):
        r_out, h_n = self.rnn_de(x,hn)
        out = self.out(r_out)
        return out
    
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


class Seq2seq(nn.Module):
    def __init__(self, input_dim, patch_size, hidden_size, num_layer, d_model):
        super(Seq2seq, self).__init__()
        self.encoder = Encoder_RNN(d_model, hidden_size, num_layer)
        self.decoder = Decoder_RNN(d_model, hidden_size, d_model, num_layer)
        self.patch_embedding = nn.ModuleList([
            RevIN_PatchEmbedding(patch_size, stride=patch_size // 2) for _ in range(input_dim)
        ])
        self.projection_encoder = nn.Linear(patch_size, d_model) # 线性投影到 d_model
        self.projection_decoder = nn.Linear(d_model, patch_size)
        self.elu = nn.ELU()
        self.patch_size = patch_size
        self.d_model = d_model
        self.inter_batch_attention = nn.ModuleList([InterBatchAttention(d_model, 8, 512, dropout=0.1)for _ in range(1)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        #  x : [batch, seq, value]
        batch_size, seq_len, input_dim = x.shape
        out = torch.zeros(batch_size, seq_len, 1).to(device)
        z_out = []
        for i in range(input_dim):
            xi = x[:, :, i]  # [batch_size, seq_len]
            xi = self.patch_embedding[i](xi, mode='norm')  # [batch_size, num_patches, patch_size]
            xi = self.projection_encoder(xi)  # [batch_size, num_patches, d_model]
            xi = self.elu(xi)
            for layer in self.inter_batch_attention:
                xi = layer(xi)
            # xi = self.inter_batch_attention(xi)

            r_out, h_n= self.encoder(xi)
            out = self.decoder(xi, h_n)  # [batch_size, num_patches, d_model]
            # out = self.decoder(xi, h_n.repeat(1,1,seq_len//self.patch_size).view(h_n.size(0),-1,self.d_model)) #[batch_size, num_patches, d_model]
            out = self.projection_decoder(out) # [batch_size, num_patches, patch_size]
            seq_len_de = out.size(1)*out.size(2)
            out = out.view(batch_size, seq_len_de , -1)
            if seq_len_de > seq_len:
                out = out[:,:seq_len, :]
            z_out.append(out)
        z = torch.cat(z_out, dim=2)
        return z




