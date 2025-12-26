import torch
import torch.nn as nn
import math

class InputEmbedding(nn.Module):

    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self._dmodel = d_model
        self._embeddings = nn.Embedding(vocab_size, d_model)            # (vocab_size, d_model)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # (b, seq_len) -> (b, seq_len, d_model)
        return self._embeddings(token_ids) * math.sqrt(self._dmodel)

class PositionalEncoding(nn.Module):
    
    def __init__(self, d_model: int, max_len: int = 200, dropout: float = 0.1):
        super().__init__()
        self._dropout = nn.Dropout(p=dropout)

        position = torch.arange(0, max_len).unsqueeze(1)                                    # (max_len, 1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))  # (d_model/2)
        pe = torch.zeros(max_len, d_model)                                                  # (max_len, d_model)
        # even indices
        pe[:, 0::2] = torch.sin(position * div_term)                                        # (max_len, d_model/2)
        # odd indices
        pe[:, 1::2] = torch.cos(position * div_term)                                        # (max_len, d_model/2)
        pe = pe.unsqueeze(0)                                                                # (1, max_len, d_model)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (b, seq_len, d_model) + (1, seq_len, d_model) -> (b, seq_len, d_model)
        x = x + (self.pe[:, :x.size(1), :]).requires_grad_(False)
        return self._dropout(x)

class LayerNorm(nn.Module):

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self._alpha = nn.Parameter(torch.ones(d_model))    # (d_model)
        self._bias = nn.Parameter(torch.zeros(d_model))    # (d_model)
        self._eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # mean and std over d_model dimension
        mean = x.mean(-1, keepdim=True)     # (b, seq_len, 1)
        std = x.std(-1, keepdim=True)       # (b, seq_len, 1)
        # (d_model) * (b, seq_len, d_model) - (b, seq_len, 1) / (b, seq_len, 1) + (1) + (d_model) -> (b, seq_len, d_model)
        return self._alpha * (x - mean) / (std + self._eps) + self._bias

class FeedForward(nn.Module):

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self._linear1 = nn.Linear(d_model, d_ff)    # (d_model, d_ff)
        self._linear2 = nn.Linear(d_ff, d_model)    # (d_ff, d_model)
        self._dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # linear1: (b, seq_len, d_model) X (d_model, d_ff) -> (b, seq_len, d_ff)
        # linear2: (b, seq_len, d_ff) X (d_ff, d_model) -> (b, seq_len, d_model)
        return self._linear2(self._dropout(torch.relu(self._linear1(x))))

class MultiHeadAttention(nn.Module):

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()

        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self._dk = d_model // num_heads
        self._num_heads = num_heads

        self._wq = nn.Linear(d_model, d_model)  # (d_model, d_model)
        self._wk = nn.Linear(d_model, d_model)  # (d_model, d_model)
        self._wv = nn.Linear(d_model, d_model)  # (d_model, d_model)
        self._wo = nn.Linear(d_model, d_model)  # (d_model, d_model)
        self._dropout = nn.Dropout(dropout)

    def forward(
            self,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            mask: torch.Tensor = None
        ) -> torch.Tensor:

        batch_size = query.size(0)

        # (b, seq_len, d_model) X (d_model, d_model) -> (b, seq_len, d_model)
        q = self._wq(query)
        # (b, seq_len, d_model) -> (b, seq_len, num_heads, dk)
        q = q.view(batch_size, -1, self._num_heads, self._dk)
        # (b, seq_len, num_heads, dk) -> (b, num_heads, seq_len, dk)
        q = q.transpose(1, 2)
        
        # (b, seq_len, d_model) -> (b, num_heads, seq_len, dk)
        k = self._wk(key).view(batch_size, -1, self._num_heads, self._dk).transpose(1, 2)
        # (b, seq_len, d_model) -> (b, num_heads, seq_len, dk)
        v = self._wv(value).view(batch_size, -1, self._num_heads, self._dk).transpose(1, 2)

        # (b, num_heads, seq_len, dk) X (b, num_heads, dk, seq_len) -> (b, num_heads, seq_len, seq_len)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self._dk)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attn = torch.softmax(scores, dim=-1)    # (b, num_heads, seq_len, seq_len)
        attn = self._dropout(attn)
        # (b, num_heads, seq_len, seq_len) X (b, num_heads, seq_len, dk) -> (b, num_heads, seq_len, dk)
        x = torch.matmul(attn, v)

        # (b, num_heads, seq_len, dk) -> (b, seq_len, num_heads, dk) -> (b, seq_len, d_model)
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self._num_heads * self._dk)
        # (b, seq_len, d_model) X (d_model, d_model) -> (b, seq_len, d_model)
        return self._wo(x)

class ResidualConnection(nn.Module):

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self._layer_norm = LayerNorm(d_model)
        self._dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, sublayer: nn.Module) -> torch.Tensor:
        return x + self._dropout(sublayer(self._layer_norm(x)))     # (b, seq_len, d_model)

class EncoderLayer(nn.Module):

    def __init__(
            self,
            d_model: int,
            num_heads: int,
            d_ff: int,
            dropout: float = 0.1
        ):
        super().__init__()
        self._self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self._feed_forward = FeedForward(d_model, d_ff, dropout)
        self._residual1 = ResidualConnection(d_model, dropout)
        self._residual2 = ResidualConnection(d_model, dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        x = self._residual1(x, lambda x: self._self_attn(x, x, x, mask))    # (b, seq_len, d_model)
        x = self._residual2(x, self._feed_forward)                          # (b, seq_len, d_model)
        return x

class Encoder(nn.Module):

    def __init__(
            self,
            num_layers: int,
            d_model: int,
            num_heads: int,
            d_ff: int,
            dropout: float = 0.1
        ):
        super().__init__()
        self._layers = nn.ModuleList([EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self._layer_norm = LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        for layer in self._layers:
            x = layer(x, mask)          # (b, seq_len, d_model)
        return self._layer_norm(x)      # (b, seq_len, d_model)

class DecoderLayer(nn.Module):

    def __init__(
            self,
            d_model: int,
            num_heads: int,
            d_ff: int,
            dropout: float = 0.1
        ):
        super().__init__()
        self._self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self._cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self._feed_forward = FeedForward(d_model, d_ff, dropout)
        self._residual1 = ResidualConnection(d_model, dropout)
        self._residual2 = ResidualConnection(d_model, dropout)
        self._residual3 = ResidualConnection(d_model, dropout)

    def forward(
            self,
            x: torch.Tensor,
            memory: torch.Tensor,
            src_mask: torch.Tensor = None,
            tgt_mask: torch.Tensor = None
        ) -> torch.Tensor:

        x = self._residual1(x, lambda x: self._self_attn(x, x, x, tgt_mask))            # (b, seq_len, d_model)
        x = self._residual2(x, lambda x: self._cross_attn(x, memory, memory, src_mask)) # (b, seq_len, d_model)
        x = self._residual3(x, self._feed_forward)                                      # (b, seq_len, d_model)
        return x

class Decoder(nn.Module):

    def __init__(
            self,
            num_layers: int,
            d_model: int,
            num_heads: int,
            d_ff: int,
            dropout: float = 0.1
        ):
        super().__init__()
        self._layers = nn.ModuleList([DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self._layer_norm = LayerNorm(d_model)

    def forward(
            self,
            x: torch.Tensor,
            memory: torch.Tensor,
            src_mask: torch.Tensor = None,
            tgt_mask: torch.Tensor = None
        ) -> torch.Tensor:

        for layer in self._layers:
            x = layer(x, memory, src_mask, tgt_mask)    # (b, seq_len, d_model)
        return self._layer_norm(x)                      # (b, seq_len, d_model)

class ProjectionLayer(nn.Module):

    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self._linear = nn.Linear(d_model, vocab_size)   # (d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (b, seq_len, d_model) X (d_model, vocab_size) -> (b, seq_len, vocab_size)
        return self._linear(x)
        #return torch.log_softmax(self._linear(x), dim=-1)

class Transformer(nn.Module):

    def __init__(
            self,
            src_vocab_size: int,
            tgt_vocab_size: int,
            d_model: int = 512,
            num_heads: int = 8,
            d_ff: int = 2048,
            num_layers: int = 6,
            dropout: float = 0.1
        ):
        super().__init__()
        self._src_embedding = InputEmbedding(d_model, src_vocab_size)
        self._tgt_embedding = InputEmbedding(d_model, tgt_vocab_size)
        self._positional_encoding = PositionalEncoding(d_model, dropout=dropout)
        self._encoder = Encoder(num_layers, d_model, num_heads, d_ff, dropout)
        self._decoder = Decoder(num_layers, d_model, num_heads, d_ff, dropout)
        self._projection = ProjectionLayer(d_model, tgt_vocab_size)
        
        self._init_parameters()

    def _init_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
            else:
                nn.init.constant_(p, 0)
    
    def encode(self, src: torch.Tensor, src_mask: torch.Tensor = None) -> torch.Tensor:
        src_embedded = self._positional_encoding(self._src_embedding(src))  #(b, seq_len, d_model)
        return self._encoder(src_embedded, src_mask)                        #(b, seq_len, d_model)
    
    def decode(
            self,
            tgt: torch.Tensor,
            memory: torch.Tensor,
            src_mask: torch.Tensor = None,
            tgt_mask: torch.Tensor = None
        ) -> torch.Tensor:

        tgt_embedded = self._positional_encoding(self._tgt_embedding(tgt))  #(b, seq_len, d_model)
        return self._decoder(tgt_embedded, memory, src_mask, tgt_mask)      #(b, seq_len, d_model)
    
    def project(self, x: torch.Tensor) -> torch.Tensor:
        return self._projection(x)                                         #(b, seq_len, tgt_vocab_size)
    
    def forward(
            self,
            src: torch.Tensor,
            tgt: torch.Tensor,
            src_mask: torch.Tensor = None,
            tgt_mask: torch.Tensor = None
        ) -> torch.Tensor:

        memory = self.encode(src, src_mask)
        output = self.decode(tgt, memory, src_mask, tgt_mask)
        return self.project(output)