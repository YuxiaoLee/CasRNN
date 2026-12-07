import torch
from torch import nn
import math

device = 'cuda' if torch.cuda.is_available() else 'cpu'

class SelfAttention(nn.Module):
    def __init__(self, embed_dim):
        super(SelfAttention, self).__init__()
        self.embed_dim = embed_dim
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        # x: [seq_len, batch_size, embed_dim]
        Q = self.query(x)  # [seq_len, batch_size, embed_dim]
        K = self.key(x)    # [seq_len, batch_size, embed_dim]
        V = self.value(x)  # [seq_len, batch_size, embed_dim]

        Q = Q.permute(1,0,2)
        K = K.permute(1,0,2)
        V = V.permute(1,0,2)

        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(x.size(-1))  # [seq_len, batch_size, seq_len]
        attn_weights = self.softmax(scores)  # [seq_len, batch_size, seq_len]
        attn_output = torch.matmul(attn_weights, V)  # [seq_len, batch_size, embed_dim]
        attn_output = attn_output.permute(1,0,2)
        attn_weights = attn_weights.permute(1,0,2)

        #print(attn_weights.shape,attn_output.shape)
        return attn_output, attn_weights

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads,dropout=0.1):
        super(MultiHeadSelfAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        assert embed_dim % num_heads == 0, "Embedding dimension must be divisible by number of heads"

        self.head_dim = embed_dim // num_heads

        # 线性层用于生成查询、键和值
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)

        # 输出的线性层
        self.out = nn.Linear(embed_dim, embed_dim)

        # Softmax用于计算注意力权重
        self.softmax = nn.Softmax(dim=-1)


    def forward(self, x):
        # x: [seq_len, batch_size, embed_dim]
        batch_size = x.size(1)

        # 计算 Q, K, V 并分头
        Q = self.query(x)  # [seq_len, batch_size, embed_dim]
        K = self.key(x)  # [seq_len, batch_size, embed_dim]
        V = self.value(x)  # [seq_len, batch_size, embed_dim]

        # 拆分 heads，并调整形状为 [batch_size, num_heads, seq_len, head_dim]
        Q = Q.view(-1, batch_size, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        K = K.view(-1, batch_size, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        V = V.view(-1, batch_size, self.num_heads, self.head_dim).permute(1, 2, 0, 3)

        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(
            self.head_dim)  # [batch_size, num_heads, seq_len, seq_len]
        attn_weights = self.softmax(scores)  # [batch_size, num_heads, seq_len, seq_len]
        attn_output = torch.matmul(attn_weights, V)  # [batch_size, num_heads, seq_len, head_dim]

        # 将 heads 拼接，并调整回原始形状 [seq_len, batch_size, embed_dim]
        attn_output = attn_output.permute(2, 0, 1, 3).contiguous().view(-1, batch_size, self.embed_dim)

        # 输出线性层
        output = self.out(attn_output)  # [seq_len, batch_size, embed_dim]

        return output, attn_weights


class FeedForward(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout=0.1):
        super(FeedForward, self).__init__()
        # 第一层线性变换，将维度从 input_dim 扩展到 hidden_dim
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        # 激活函数 ReLU
        self.relu = nn.ReLU()
        # Dropout 层，用于防止过拟合
        self.dropout = nn.Dropout(dropout)
        # 第二层线性变换，将维度从 hidden_dim 缩小回 input_dim
        self.linear2 = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        # 逐位置应用前馈网络
        x = self.linear1(x)  # 第一个线性层
        x = self.relu(x)      # 激活函数
        x = self.dropout(x)   # Dropout 层
        x = self.linear2(x)   # 第二个线性层
        return x


class Attentionlayer(nn.Module):
    def __init__(self, embedding_dim, num_heads, ffn_dim, dropout):
        super(Attentionlayer, self).__init__()
        self.self_attention = nn.MultiheadAttention(embedding_dim, num_heads, dropout=dropout)
        self.dropout1 = nn.Dropout(p=dropout)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embedding_dim, ffn_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(ffn_dim, embedding_dim),
            nn.Dropout(p=dropout)
        )
        self.norm2 = nn.LayerNorm(embedding_dim)

    def forward(self, x):
        # Transpose x to (sequence_length, batch_size, embedding_dim)

        # Self-attention with attention weights output
        attn_output, attn_weights = self.self_attention(x, x, x, need_weights=True)

        # Apply dropout and residual connection
        x = self.norm1(x + self.dropout1(attn_output))

        # Feed-forward network with dropout
        ffn_output = self.ffn(x)
        x = self.norm2(x + ffn_output)

        # (seq_len, batch_size, embedding_dim)
        return x, attn_weights  # Return output and attention weights

class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.embed_dim = embed_dim

        # 创建一个形状为 (max_len, embed_dim) 的位置编码矩阵
        pe = torch.zeros(max_len, embed_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(1)  # 增加一个批次维度
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [seq_len, batch_size, embed_dim]
        #print(x.shape, self.pe.shape)
        x = x + self.pe[:x.size(0), :, :].expand(-1,x.size(1), -1)
        #print(x.shape)
        return x
class LearnablePositionalEmbedding(nn.Module):
    def __init__(self, max_seq_len, embed_dim):
        super(LearnablePositionalEmbedding, self).__init__()
        # 初始化一个可学习的位置嵌入矩阵
        self.position_embeddings = nn.Parameter(torch.randn(max_seq_len, embed_dim))

    def forward(self, x):
        # x: 输入序列，形状为 (batch_size, seq_len, embed_dim)
        seq_len = x.size(1)
        # 从可学习的位置嵌入中取出前 seq_len 个位置的嵌入
        pos_embeds = self.position_embeddings[:seq_len, :].unsqueeze(0)  # (1, seq_len, embed_dim)
        return x + pos_embeds  # 将位置嵌入直接加到输入特征上

class TransformerEncoder(nn.Module):
    def __init__(self, input_dim, embedding_dim, num_layers, num_heads, ffn_dim,dropout=0.1):
        super(TransformerEncoder, self).__init__()
        self.embedding = nn.Linear(input_dim, embedding_dim)
        self.position_encoding = PositionalEncoding(embedding_dim)
        self.layers = nn.ModuleList([
            Attentionlayer(embedding_dim, num_heads, ffn_dim,dropout) for _ in range(num_layers)
        ])

    def forward(self, x):
        # x = self.embedding(x)
        # x = self.position_encoding(x)
        attention_weights = []  # Store attention weights for each layer
        for layer in self.layers:
            x, attn_weights = layer(x)
            attention_weights.append(attn_weights)
        return x, attention_weights  # Return final encoding and all attention weights

class Encoder_RNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super(Encoder_RNN, self).__init__()
        self.batchnorm = nn.BatchNorm1d(1, 500)
        self.rnn = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
        )

    def forward(self, x):
        # x: [seq_len, batch_size, input_size]
        r_out, h_n = self.rnn(x)
        return r_out, h_n

class Decoder_RNN(nn.Module):
    def __init__(self, embed_dim, hidden_size, output_size, num_layers):
        super(Decoder_RNN, self).__init__()
        self.rnn_de = nn.GRU(
            input_size= embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
        )
        self.out = nn.Sequential(
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, x, hn):
        r_out, h_n = self.rnn_de(x, hn)
        out = self.out(r_out)
        return out
    # def forward(self, x):
    #     r_out, h_n = self.rnn_de(x)
    #     out = self.out(r_out)
    #     return out


# class Seq2seq(nn.Module):
#     def __init__(self, encoder, decoder,embed_dim):
#         super(Seq2seq, self).__init__()
#         self.encoder = encoder
#         self.decoder = decoder
#         self.embed_dim = embed_dim
#         # self.self_attention = SelfAttention(self.embed_dim)
#         self.attention = TransformerEncoder(1,self.embed_dim,2,4,256)
#         self.embedding = nn.Linear(1, self.embed_dim)
#         # self.position_encoding = PositionalEncoding(embed_dim)
#         self.position_encoding = LearnablePositionalEmbedding(1000,self.embed_dim)
#         self.norm = nn.LayerNorm(self.embed_dim)
#         self.relu = nn.ReLU()
#
#
#     def forward(self, x, target, batch_size):
#         # x : [seq_len, batch_size, input_size]
#         total_seq = target.shape[0]
#         out = torch.zeros(batch_size, total_seq, 1).to(device)
#         x = self.relu(self.embedding(x))
#         x_at = self.position_encoding(x)
#         out_at,attn_weights = self.attention(x_at)
#         x_rn = x + out_at
#         x_rn = self.norm(x_rn)
#         r_out,h_n = self.encoder(x_rn)
#         out = self.decoder(x_rn,h_n)
#         #out = self.decoder(x_rn)
#         return out,attn_weights

class Seq2seq(nn.Module):
    def __init__(self, encoder, decoder, embed_dim):
        super(Seq2seq, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.embed_dim = embed_dim

        # Transformer components
        self.embedding = nn.Linear(1, self.embed_dim)  # Embedding layer for input
        self.position_encoding = LearnablePositionalEmbedding(1000, self.embed_dim)  # Positional encoding
        self.transformer = TransformerEncoder(self.embed_dim, self.embed_dim, 2, 4, 512)  # Transformer encoder
        self.norm = nn.LayerNorm(self.embed_dim)
        self.relu = nn.ReLU()

    def forward(self, x, target, batch_size):
        # x : [seq_len, batch_size, input_size]
        total_seq = target.shape[0]
        out = torch.zeros(batch_size, total_seq, 1).to(device)

        # Pass through the RNN Encoder
        r_out, h_n = self.encoder(x)  # r_out: [seq_len, batch_size, hidden_size]

        # Prepare RNN output for Transformer
        #r_out = self.embedding(r_out)  # Embed RNN output to match Transformer input size
        r_out = self.norm(r_out)
        r_out = self.position_encoding(r_out)  # Add positional encoding
        r_out = self.norm(r_out)

        # Pass through the Transformer
        transformer_out, attn_weights = self.transformer(r_out)  # [seq_len, batch_size, embed_dim]
        # Decode the output
        out = self.decoder(transformer_out, h_n)  # Use the RNN hidden state as the decoder's initial state

        return out, attn_weights

