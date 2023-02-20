import math as mt

import torch
import torch.nn as nn


class Position_Encoding(nn.Module):
    def __init__(self, d_model, max_len, device):
        super(Position_Encoding, self).__init__()

        self.encoding = torch.zeros(max_len, d_model, device=device)  # (max_len, d_model)
        self.encoding.requires_grad = False

        pos = torch.arange(0, max_len, device=device)  # (1,max_len)
        pos = pos.float().unsqueeze(dim=1)  # (max_len,1)

        _2i = torch.arange(0, d_model, step=2, device=device).float()

        self.encoding[:, 0::2] = torch.sin(pos / (10000 ** (_2i / d_model)))
        self.encoding[:, 1::2] = torch.cos(pos / (10000 ** (_2i / d_model)))

    def forward(self, x):
        batch_size, seq_len = x.size()
        return self.encoding[:seq_len, :]  # (batch_size,seq_len,d_model)


class TokenEmbedding(nn.Embedding):
    def __init__(self, vocab_size, d_model):
        super(TokenEmbedding, self).__init__(vocab_size, d_model, padding_idx=1)


class TransformerEmbedding(nn.Module):
    """
    token_embedding + position_encoding
    """

    def __init__(self, vocab_size, d_model, max_len, dropout, device):
        super(TransformerEmbedding, self).__init__()
        self.tok_embedd = TokenEmbedding(vocab_size, d_model)
        self.pos_encoded = Position_Encoding(d_model, max_len, device)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        tok_embedd = self.tok_embedd(x)
        pos_encoded = self.pos_encoded(x)
        return self.dropout(tok_embedd + pos_encoded)  # (batch, max_len,d_model)


class LayerNorm(nn.Module):
    def __init__(self, d_model, eps=1e-12):
        super(LayerNorm, self).__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keppdim=True)
        var = x.var(-1, unbiased=False, keepdim=True)

        out = (x - mean) / torch.sqrt(var + self.eps)
        out = self.gamma * out + self.beta
        return out


class ScaleDotProductAtention(nn.Module):
    """
    attention use input as 3 matrix Q,K,V
    Query: given sentence that we focused on (decoder) (seq_len_q, depth)
    Key: every sentence to check relationship with Query (encoder) (seq_len_k,depth)
    Value: every sentence same with Key (encoder) (seq_len_v,depth_v)

    For example, when you search for videos on Youtube,
    the search engine will map your Query (text in the search bar) against a set of Keys (video title, description,...)
    then present you the best matched videos (Values).
    """

    def __init__(self):
        super(ScaleDotProductAtention, self).__init__()
        self.sofmax = nn.Softmax(dim=-1)

    def forward(self, q, k, v, mask=None, e=1e-12):
        # input: [batch, head, len, d_tensor]
        batch, head, len, d_tensor = k.size()

        # 1. dot product Q with K.T to compute similarity
        k_t = k.transpose(2, 3)
        score = (q @ k_t) / mt.sqrt(d_tensor)  # scale dot product, (seq_len_q,seq_len_k)

        # 2. masking
        if mask is not None:
            score = score.masked_fill(mask == 0, -10000)  # pos of mask has value = 0, make pos of score = -10000

        # 3. pass score softmax to make [0,1] range
        score = self.sofmax(score)  # (seq_len_q,seq_len_k)

        # 4. multiply with V
        v = score @ v  # (seq_len_q,depth_v)

        return v, score


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_head):
        super(MultiHeadAttention, self).__init__()
        self.n_head = n_head
        self.attenttion = ScaleDotProductAtention()
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_concat = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, mask=None):
        # 1. dot product with weight matrices
        q, k, v = self.w_q(q), self.w_k(k), self.w_v(v)

        # 2. split tensor by number of heads
        q, k, v = self.split(q), self.split(k), self.split(v)

        # 3. scale dot product to compue similarity
        out, attention = self.attenttion(q, k, v, mask=mask)

        # 4. concat and pass to linear layer
        out = self.concat(out)
        out = self.w_concat(out)

        return out

    def split(self, tensor):
        """
        split tensot by number of head
        :param tensor: [batch, len, d_model]
        :return: [batch, head, len, d_tensor]
        """
        batch, len, d_model = tensor.size()

        d_tensor = d_model // self.n_head

        tensor = tensor.view(batch, len, self.n_head, d_tensor).transpose(1, 2)

        return tensor

    def concat(self, tensor):
        """
        inverse function of split
        :param tensor: [batch,head,len,d_model]
        :return: [batch,len,d_model]
        """
        batch, head, len, d_tensor = tensor.size()
        d_model = head * d_tensor

        tensor = tensor.transpose(1, 2).contigous().view(batch, len, d_model)
        return tensor


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, hidden, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.linear1 = nn.Linear(d_model, hidden)
        self.linear2 = nn.Linear(hidden, d_model)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x


class EncoderLayer(nn.Module):
    def __init__(self, d_model, ffn_hidden, n_head, dropout):
        super(EncoderLayer, self).__init__()
        self.attention = MultiHeadAttention(d_model, n_head)
        self.norm1 = LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        self.ffn = PositionwiseFeedForward(d_model, ffn_hidden, dropout)
        self.norm2 = LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, s_mask):
        # 1. compute self attention
        _x = x
        x = self.attention(q=x, k=x, v=x, mask=s_mask)  # (seq_len, d_model)

        # 2. add and norm
        x = self.dropout1(x)
        x = self.norm1(x + _x)  # (seq_len,d_model)

        # 3. positionwise
        _x = x
        x = self.ffn(x)  # (seq_len,d_model)

        # 4. add and norm
        x = self.dropout2(x)
        x = self.norm2(x + _x)  # (seq_len,d_model)
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, ffn_hidden, n_head, dropout):
        super(DecoderLayer, self).__init__()
        self.attention = MultiHeadAttention(d_model, n_head)
        self.norm1 = LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        self.enc_dec_attention = MultiHeadAttention(d_model, n_head)
        self.norm2 = LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)

        self.ffn = PositionwiseFeedForward(d_model, ffn_hidden, dropout)
        self.norm3 = LayerNorm(d_model)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, dec, enc, t_mask, s_mask):
        # 1. compute attention
        _x = dec
        x = self.attention(dec, dec, dec, t_mask)

        # 2. add and norm
        x = self.dropout1(x)
        x = self.norm1(x + _x)

        if enc is not None:
            # 3. compute encoder-decoder attention
            _x = x
            x = self.enc_dec_attention(x, enc, enc, s_mask)

            # 4. add and norm
            x = self.dropout2(x)
            x = self.norm2(x + _x)

        # 5. positionwise
        _x = x
        x = self.ffn(x)

        # 6. add and norm
        x = self.dropout3(x)
        x = self.norm3(x + _x)
        return x  # (seq_len,d_model)


class Encoder(nn.Module):
    def __init__(self, enc_vocab_size, max_len, d_model, ffn_hidden, n_head, n_layers, dropout, device):
        super(Encoder, self).__init__()
        self.emb = TransformerEmbedding(enc_vocab_size, d_model,
                                        max_len, dropout, device)

        self.layers = nn.ModuleList([EncoderLayer(d_model, ffn_hidden, n_head, dropout)
                                     for i in range(n_layers)])

    def forward(self, x, s_mask):
        x = self.emb(x)  # (batch, max_len, d_model)

        for layer in self.layers:
            x = layer(x, s_mask)

        return x  # (batch,max_len,d_model)


class Decoder(nn.Module):
    def __init__(self, dec_vocab_size, max_len, d_model, ffn_hidden, n_head, n_layers, dropout, device):
        super(Decoder, self).__init__()
        self.emb = TransformerEmbedding(dec_vocab_size, d_model,
                                        max_len, dropout, device)

        self.layers = nn.ModuleList([DecoderLayer(d_model, ffn_hidden, n_head, dropout)
                                     for i in range(n_layers)])

        self.linear = nn.Linear(d_model, dec_vocab_size)

    def forward(self, x, enc, t_mask, s_mask):
        x = self.emb(x)  # (batch, max_len, d_model)

        for layer in self.layers:
            x = layer(x, enc, t_mask, s_mask)

        output = self.linear(x)
        return output  # (batch, max_len, d_model)


class Transformer(nn.Module):
    def __init__(self, src_pad_idx, trg_pad_idx, trg_sos_idx, enc_vocab_size, dec_vocab_size,
                 d_model, n_head, max_len, ffn_hidden, n_layers, dropout, device):
        super(Transformer, self).__init__()
        self.src_pad_idx = src_pad_idx
        self.trg_pad_idx = trg_pad_idx
        self.trg_sos_idx = trg_sos_idx
        self.device = device

        self.encoder = Encoder(enc_vocab_size, max_len, d_model,
                               ffn_hidden, n_head, n_layers, dropout, device)

        self.decoder = Decoder(dec_vocab_size, max_len, d_model,
                               ffn_hidden, n_head, n_layers, dropout, device)

    def forward(self, src, trg):
        src_mask = self.make_pad_mask(src, src, self.src_pad_idx, self.src_pad_idx)

        src_trg_mask = self.make_pad_mask(trg, src, self.trg_pad_idx, self.src_pad_idx)

        trg_mask = self.make_pad_mask(trg, trg, self.trg_pad_idx, self.trg_pad_idx) * self.make_no_peak_mask(trg, trg)

        enc_src = self.encoder(src, src_mask)
        output = self.decoder(trg, enc_src, trg_mask, src_trg_mask)
        return output

    def make_pad_mask(self, q, k, q_pad_idx, k_pad_idx):
        len_q, len_k = q.size(1), k.size(1)

        k = k.ne(k_pad_idx).unsqueeze(1).unsqueeze(2)  # batch x 1 x 1 x len_k
        k = k.repeat(1, 1, len_q, 1)  # batch x 1 x len_q x len_k

        q = q.ne(q_pad_idx).unsqueeze(1).unsqueeze(3)  # batch x 1 x len_q x 1
        q = q.repeat(1, 1, 1, len_k)  # batch x 1 x len_q x len_k

        mask = k & q
        return mask

    def make_no_peak_mask(self, q, k):
        len_q, len_k = q.size(1), k.size(1)

        mask = torch.tril(torch.ones(len_q, len_k)).type(torch.BoolTensor).to(self.device)

        return mask
