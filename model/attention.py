import torch
import torch.onnx
from torch import nn
import torch.nn.functional as F

device = 'cuda' if torch.cuda.is_available() else 'cpu'

class Attention(nn.Module):
    def __init__(self, enc_hid_dim, dec_hid_dim):
        super().__init__()
        self.attn = nn.Linear((enc_hid_dim ) + dec_hid_dim, dec_hid_dim)
        self.v = nn.Linear(dec_hid_dim, 1, bias=False)

    def forward(self, hidden, encoder_outputs):
        batch_size = encoder_outputs.shape[1]
        src_len = encoder_outputs.shape[0]

        # 重复当前解码器隐藏状态 src_len 次

        hidden = hidden.unsqueeze(1).repeat(1, src_len, 1)
        encoder_outputs = encoder_outputs.permute(1, 0, 2) # [batch_size, seq_len, value]


        energy = torch.tanh(self.attn(torch.cat((hidden, encoder_outputs), dim=2)))
        attention = self.v(energy).squeeze(2)
        return F.softmax(attention, dim=1)

class MultiplicativeAttention(nn.Module):
    def __init__(self, enc_hid_dim, dec_hid_dim):
        super().__init__()
        # 使用解码器维度的平方根作为缩放因子
        self.scale = torch.sqrt(torch.FloatTensor([dec_hid_dim]))

    def forward(self, hidden, encoder_outputs):
        #print(encoder_outputs.shape)
        batch_size = encoder_outputs.shape[1]
        src_len = encoder_outputs.shape[0]

        # 调整hidden的维度以进行点积
        #print(hidden.shape)
        hidden = hidden.unsqueeze(1)  # [batch_size, 1, dec_hid_dim]

        # 调整encoder_outputs的维度以进行点积
        encoder_outputs = encoder_outputs.permute(1, 2, 0)  # [batch_size, enc_hid_dim, src_len]

        # 计算点积
        energy = torch.bmm(hidden, encoder_outputs)  # [batch_size, 1, src_len]

        # 将scale转移到hidden所在设备
        self.scale = self.scale.to(hidden.device)

        # 应用缩放因子
        energy = energy / self.scale

        # 使用softmax归一化注意力权重
        #print(energy)
        attention = F.softmax(energy.squeeze(1), dim=1)  # [batch_size, src_len]
        #print(attention)
        return attention

class Encoder_RNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layer):
        super(Encoder_RNN, self).__init__()
        #self.batchnorm = nn.BatchNorm1d(1,500)
        self.rnn = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layer,
        )
        self.layer_norm = nn.LayerNorm(hidden_size)  # 添加层归一化

    def forward(self, x):
        r_out, h_n = self.rnn(x)
        #print(r_out.shape)#[src_len,batch_size,hidden_size]
        r_out = self.layer_norm(r_out)  # 对每个时间步输出应用层归一化
        return r_out, h_n


class Decoder_RNN(nn.Module):
    def __init__(self, hidden_size, output_size, num_layer, attention):
        super(Decoder_RNN, self).__init__()
        self.attention = attention
        self.rnn_de = nn.GRU(
            #input_size=1 + hidden_size,
            input_size = 2,
            hidden_size=hidden_size,
            num_layers=num_layer,
            # bidirectional=True,
        )
        self.layer_norm_rnn = nn.LayerNorm(hidden_size)  # GRU输出的层归一化
        self.input_linear = nn.Sequential(
            nn.Linear(1+hidden_size, 50),
            nn.Linear(50,2)
        )
        self.out = nn.Sequential(
            nn.Linear(hidden_size , output_size)
        )


    def forward(self, x, hn, encoder_outputs):
        # x : [seq_len, batch_size, 1]
        #hn : [num_layers * num_directions, batch_size, hidden_size]
        attention_weights = self.attention(hn[-1], encoder_outputs)
        #print(encoder_outputs.shape)
        attention_weights = attention_weights.unsqueeze(1)#attention_weights [batch_size, 1,seq_len]
        encoder_outputs = encoder_outputs.permute(1,0,2) ## [seq_len,batch_size, hidden_size] > # [batch_size, seq_len, hidden_size]
        weighted = torch.bmm(attention_weights, encoder_outputs)#weighted.shape-[batch_size, 1, hidden_size]
        #print(x.shape,weighted.shape)
        weighted = weighted.permute(1, 0, 2)

        #print(x.shape,weighted.shape)
        rnn_input = torch.cat((x,weighted), dim=2) # ? x add weighted
        rnn_input_linear = self.input_linear(rnn_input)
        #print(rnn_input.shape,hn.shape)

        r_out, h_n = self.rnn_de(rnn_input_linear, hn)
        r_out = self.layer_norm_rnn(r_out)  # 应用层归一化于GRU输出

        out = self.out(r_out)
        return out,h_n,attention_weights


class Seq2seq(nn.Module):
    def __init__(self, encoder, decoder):
        super(Seq2seq, self).__init__()
        self.encoder = encoder
        self.decoder = decoder



    def forward(self, x, target, batch_size):
        total_seq = target.shape[0]
        #print(type(x))
        x_len = x.shape[0]
        outputs = torch.zeros(x_len, batch_size, 1).to(device)
        r_out, h_n = self.encoder(x)
        # output, h_n, attention_weights = self.decoder(x, h_n, r_out)
        # input = x[0].unsqueeze(0) # [seq_len, batch_size, value] # input 第一个时间步的数据 [batch_size, value]

        for t in range(0, x_len):
            input = x[t].unsqueeze(0)
            output, h_n,attention_weights = self.decoder(input, h_n, r_out)
            outputs[t] = output
            #input = x[t].unsqueeze(0)
            #print(outputs[0])
        #print(outputs.shape)
        return outputs, attention_weights



