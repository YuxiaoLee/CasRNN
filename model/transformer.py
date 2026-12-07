import torch
import torch.nn as nn
import torch.nn.functional as F

class TransformerEncoder(nn.Module):
    def __init__(self, input_dim, embed_dim, n_heads, ff_dim, n_layers, dropout=0.1):
        super(TransformerEncoder, self).__init__()
        # self.embedding = nn.Embedding(input_dim, embed_dim)
        self.embedding = nn.Linear(input_dim, embed_dim)
        self.positional_encoding = nn.Parameter(torch.zeros(1, 1000, embed_dim))  # 假设最大序列长度为1000
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=n_heads, dim_feedforward=ff_dim, dropout=dropout,batch_first = True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.dropout = nn.Dropout(dropout)
        self.embed_dim = embed_dim

    def forward(self, src):
        # src: [batch_size, src_len]
        src_len = src.size(1)
        embedded = self.embedding(src) * torch.sqrt(torch.tensor(self.embed_dim, dtype=torch.float32))
        #embedded = src * torch.sqrt(torch.tensor(self.embed_dim, dtype=torch.float16))
        embedded += self.positional_encoding[:, :src_len, :].to(embedded.device)
        encoder_output = self.transformer_encoder(embedded)  # [batch_size, src_len, embed_dim]
        return encoder_output

class GRUDecoder(nn.Module):
    def __init__(self, output_dim, embed_dim, hidden_dim, n_layers, dropout=0.1):
        super(GRUDecoder, self).__init__()
        # self.embedding = nn.Embedding(output_dim, embed_dim)
        self.embedding = nn.Linear(output_dim, embed_dim)
        self.gru = nn.GRU(embed_dim, hidden_dim, n_layers, dropout=dropout, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt, hidden):
        # tgt: [batch_size, tgt_len]
        embedded = self.dropout(self.embedding(tgt))  # [batch_size, tgt_len, embed_dim]
        # output, hidden = self.gru(tgt, hidden)   # output: [batch_size, tgt_len, hidden_dim]
        #print(hidden.shape)
        output, hidden = self.gru(embedded, hidden)
        prediction = self.fc_out(output)  # [batch_size, tgt_len, output_dim]
        return prediction, hidden


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super(Seq2Seq, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
        self.fc = nn.Linear(encoder.embedding.out_features, decoder.gru.hidden_size)


    def forward(self, src, tgt=None, teacher_forcing_ratio=0.5):
        # src: [batch_size, src_len, input_dim]
        # tgt: [batch_size, tgt_len, output_dim] (for teacher forcing)

        # 编码器的前向传播
        encoder_output = self.encoder(src)  # [batch_size, src_len, embed_dim]

        # 获取批量大小和隐藏维度
        batch_size = src.size(0)
        hidden_dim = self.decoder.gru.hidden_size
        num_layers = self.decoder.gru.num_layers

        # 使用编码器的最后时间步的输出来初始化解码器的隐藏状态
        hidden = encoder_output[:, -1, :].unsqueeze(0)  # [1, batch_size, embed_dim]
        hidden = self.fc(hidden)# [1, batch_size, hidden_dim]
        #print(hidden.shape)
        hidden = hidden.repeat(num_layers, 1, 1)  # [num_layers, batch_size, hidden_dim]
        hidden = hidden.to(self.device)
        #print(hidden.shape)
        outputs,_ = self.decoder(src,hidden)

        # # 获取目标序列长度
        # tgt_len = tgt.shape[1] if tgt is not None else src.shape[1]  # 如果没有目标序列，则输出长度等于输入长度
        # output_dim = self.decoder.fc_out.out_features
        #
        # # 创建一个张量来存储解码器的输出
        # outputs = torch.zeros(batch_size, tgt_len, output_dim).to(self.device)
        #
        # # 解码器的初始输入为编码器的最后一个时间步输出
        # input = encoder_output[:, -1, :]  # 使用编码器输出的最后一个时间步作为解码器的初始输入
        #
        # for t in range(tgt_len):
        #     # 前向传播一个时间步
        #     output, hidden = self.decoder(input.unsqueeze(1), hidden)  # 解码器的输入需要有 [batch_size, 1, embed_dim] 的形状
        #     outputs[:, t] = output.squeeze(1)  # 输出需要移除不必要的维度
        #
        #     # 使用教师强制决定下一个输入
        #     if tgt is not None and torch.rand(1).item() < teacher_forcing_ratio:
        #         input = tgt[:, t, :]  # 使用目标序列的实际值作为输入
        #     else:
        #         input = output.squeeze(1)  # 使用预测的输出作为下一个时间步的输入

        return outputs



# # 定义模型参数
# input_dim = 100  # 输入词汇表大小
# output_dim = 100  # 输出词汇表大小
# embed_dim = 256
# hidden_dim = 512
# n_heads = 8
# ff_dim = 1024
# n_layers = 4
# dropout = 0.1
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#
# # 实例化编码器、解码器和 seq2seq 模型
# encoder = TransformerEncoder(input_dim, embed_dim, n_heads, ff_dim, n_layers, dropout).to(device)
# decoder = GRUDecoder(output_dim, embed_dim, hidden_dim, n_layers, dropout).to(device)
# model = Seq2Seq(encoder, decoder, device).to(device)
#
# # 示例前向传播
# src = torch.randint(0, input_dim, (32, 10)).to(device)  # 示例输入批次
# tgt = torch.randint(0, output_dim, (32, 10)).to(device)  # 示例目标批次
# output = model(src, tgt)  # 前向传播
# print(output.shape)  # 输出的形状: [batch_size, tgt_len, output_dim]
