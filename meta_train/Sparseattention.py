import torch
import torch.onnx
from torch import nn
import torch.nn.functional as F

device = 'cuda' if torch.cuda.is_available() else 'cpu'


class SparseAttention(nn.Module):
    def __init__(self, enc_hid_dim, dec_hid_dim, window_size=20):
        super().__init__()
        self.window_size = window_size
        self.attn = nn.Linear(enc_hid_dim + dec_hid_dim, dec_hid_dim)
        self.v = nn.Linear(dec_hid_dim, 1, bias=False)

    def forward(self, hidden, encoder_outputs):
        src_len, batch_size, _ = encoder_outputs.shape

        # 扩展hidden以匹配时间维度
        hidden_expanded = hidden.unsqueeze(0).expand(src_len, -1, -1)

        # 创建一个全0的attention矩阵
        full_attention = torch.zeros(batch_size, src_len, device=encoder_outputs.device)

        # 计算整体的能量值
        energy = torch.tanh(self.attn(torch.cat([hidden_expanded, encoder_outputs], dim=2)))
        energy = self.v(energy).squeeze(2)  # 形状为 [src_len, batch_size]

        # 使用窗口遮罩对能量值进行局部化处理
        for i in range(src_len):
            start = max(0, i - self.window_size)
            end = min(src_len, i + self.window_size + 1)
            print(start,end)
            # 应用窗口
            full_attention[:, start:end] += energy[start:end].t()

        # softmax 归一化
        attention = F.softmax(full_attention, dim=1)
        return attention

class SparseMultiplicativeAttention(nn.Module):
    def __init__(self, enc_hid_dim, dec_hid_dim, window_size):
        super().__init__()
        self.scale = torch.sqrt(torch.FloatTensor([dec_hid_dim]))
        self.window_size = window_size

    def forward(self, hidden, encoder_outputs):
        batch_size = encoder_outputs.shape[1]
        src_len = encoder_outputs.shape[0]

        # Adjust dimensions for dot product
        hidden = hidden.unsqueeze(1)  # [batch_size, 1, dec_hid_dim]
        encoder_outputs = encoder_outputs.permute(1, 2, 0)  # [batch_size, enc_hid_dim, src_len]

        # Compute the energy scores
        energy = torch.bmm(hidden, encoder_outputs)  # [batch_size, 1, src_len]

        # Apply scaling factor
        self.scale = self.scale.to(hidden.device)
        energy = energy / self.scale

        # Create a mask to enforce sparsity
        # We dynamically select a window around the current decoding step or query index
        mask = torch.zeros_like(energy)
        for i in range(batch_size):
            # Example: Assume current decoding step index or query index is stored in a variable `current_index`
            current_index = i % src_len  # For demonstration, this is a placeholder
            start = max(0, current_index - self.window_size)
            end = min(src_len, current_index + self.window_size + 1)
            mask[i, :, start:end] = 1

        # Apply mask and softmax
        masked_energy = energy * mask
        attention = F.softmax(masked_energy.squeeze(1), dim=1)  # [batch_size, src_len]

        return attention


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
    def __init__(self, hidden_size, output_size, num_layer, attention):
        super(Decoder_RNN, self).__init__()
        self.attention = attention
        self.rnn_de = nn.GRU(
            input_size=1 + hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layer,
            # bidirectional=True,
        )
        self.out = nn.Sequential(
            nn.Linear(hidden_size * 2, output_size)
        )

    def forward(self, x, hn, encoder_outputs):
        # x : [1, batch_size, 1]
        #hn : [num_layers * num_directions, batch_size, hidden_size]
        attention_weights = self.attention(hn[-1], encoder_outputs)
        attention_weights = attention_weights.unsqueeze(1)
        encoder_outputs = encoder_outputs.permute(1,0,2) ## [seq_len,batch_size, hidden_size] > # [batch_size, seq_len, hidden_size]
        weighted = torch.bmm(attention_weights, encoder_outputs)
        #print(x.shape,weighted.shape)
        weighted = weighted.permute(1, 0, 2)
        rnn_input = torch.cat((x,weighted), dim=2) # ? x add weighted
        #print(rnn_input.shape,hn.shape)
        r_out, h_n = self.rnn_de(rnn_input ,hn)
        out = self.out(torch.cat((r_out,weighted), dim=2)) # ?
        return out,h_n


class Seq2seq(nn.Module):
    def __init__(self, encoder, decoder):
        super(Seq2seq, self).__init__()
        self.encoder = encoder
        self.decoder = decoder



    def forward(self, x, target, batch_size):
        total_seq = target.shape[0]
        x_len = x.shape[0]
        outputs = torch.zeros(x_len, batch_size, 1).to(device)
        r_out, h_n = self.encoder(x)
        input = x[0].unsqueeze(0) # [seq_len, batch_size, value] # input 第一个时间步的数据 [batch_size, value]

        for t in range(1, x_len):
            output, h_n = self.decoder(input, h_n, r_out)
            outputs[t] = output
            input = x[t].unsqueeze(0)
        return outputs