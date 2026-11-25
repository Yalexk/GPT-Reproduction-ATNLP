"""transformer.py -- GPT-2 for ATNLP Assignment 2, part 1 (the model).

Usage example:
    from transformer import GPT2
    model = GPT2(vocab_size=8000, emb_dim=512, num_layers=4, num_heads=8, dropout=0.1, max_len=256)
    logits = model(ids, mask)   # ids (B, T), with T <= max_len, mask None or (B, 1, 1, T), where 1 = real token
                                # logits (B, T, vocab_size), no softmax
"""


import math
import random
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_dim, num_heads, dropout=0.1):
        super().__init__()
        # store the number of heads and the dimension of each head
        self.num_heads = num_heads
        assert emb_dim % num_heads == 0, "Embedding dimension must be divisible by number of heads"
        self.head_dim = emb_dim // num_heads
        # first linear layer to compute query, key and value together
        self.linear_q_k_v = nn.Linear(emb_dim, 3* emb_dim)
        # output linear layer to mix the heads
        self.linear_out = nn.Linear(emb_dim, emb_dim)
        # dropout layers for the attention weights and the output
        self.dropout_mha_weights = nn.Dropout(dropout)
        self.dropout_output = nn.Dropout(dropout)
        
    # x: token vectors, shape (B, T, D)
    def forward(self, x, mask=None):
        #D -> numbers per token vector 
        #T -> tokens per row in the batch
        #B -> batch size
        B, T, D = x.shape
        # shape (B, T, 3*D)
        qkv = self.linear_q_k_v(x)
        # split into q, k, v with shape (B, T, D)
        q, k, v = qkv.split(D, dim=-1)
        
        # change shape (B, T, D) -> (B, T, num_heads, head_dim) -> (B, num_heads, T, head_dim) for q, k, v 
        # to prepare for the matrix multiplication step
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        
        # compute matrix multiplication (QK^T)/sqrt(d_k)
        # shape (B, num_heads, T, T)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        
        # create matrix of size (T, T) with True values
        ones = torch.ones(T,T, dtype=torch.bool, device=x.device)
        # keep the entries below and on the diagonal (causal attention), no future information is allowed to be seen
        allowed = torch.tril(ones)
        # add padding mask if any
        if mask is not None: allowed = allowed & mask.bool()
        #apply the mask provided, to restrict attention (~allowed is the negation of allowed)
        scores = scores.masked_fill(~allowed, float("-inf"))
        
        # apply softmax to get the attention weights (shape (B, num_heads, T, T))
        # where B -> which sentence, H -> which head, T -> the query, T -> the token being looked at
        weights = torch.softmax(scores, dim=-1)
        # perform dropout on the attention weights
        weights = self.dropout_mha_weights(weights)
        # finish the attention calculation by multiplying the weights with the value vectors 
        # shape -> (B, num_heads, T, head_dim)
        out = weights @ v
        
        # reshape the output (B, num_heads, T, head_dim) ->(B, T, num_heads, head_dim) -> (B, T, D) 
        # and apply the final linear layer
        out = out.transpose(1, 2).reshape(B, T, D)
        # output layer mixes the heads
        out = self.linear_out(out)
        # apply dropout to the output
        result = self.dropout_output(out)

        return result


class TransformerBlock(nn.Module):
    def __init__(self, emb_dim, num_heads, dropout):
        super().__init__()
        
        # first layer norm
        self.layer_norm1 = nn.LayerNorm(emb_dim, eps=1e-5)
        # multi-head attention layer
        self.mha = MultiHeadAttention(emb_dim, num_heads, dropout)
        #second layer norm
        self.layer_norm2 = nn.LayerNorm(emb_dim, eps=1e-5)
        # feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(emb_dim, 4*emb_dim),
            nn.GELU(approximate='tanh'),
            nn.Linear(4*emb_dim, emb_dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x, mask=None):
        # save the input to add it back after the multi-head attention
        residual = x
        # normalize
        x = self.layer_norm1(x)
        # run through multi-head attention
        x = self.mha(x, mask)
        # residual connection
        x = residual + x
        # save the output of the multi-head attention to add it back after the feed-forward network
        residual = x
        # normalize again
        x = self.layer_norm2(x)
        # put output through the feed-forward network
        x = self.ffn(x)
        # add the output of the feed-forward network to the residual connection
        x = residual + x

        return x


def initialize_gpt2_weights(model):
    def initialize_module(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    model.apply(initialize_module)

    # two residual branches per transformer block
    residual_std = 0.02 / math.sqrt(2 * len(model.layers))
    for layer in model.layers:
        nn.init.normal_(layer.mha.linear_out.weight, mean=0.0, std=residual_std)
        nn.init.normal_(layer.ffn[2].weight, mean=0.0, std=residual_std)


class GPT2(nn.Module):
    def __init__(
        self,
        vocab_size,
        emb_dim=768,
        num_layers=12,
        num_heads=12,
        dropout=0.1,
        max_len=1024,
    ):
        super().__init__()

        # token embedding
        self.token_embedding = nn.Embedding(vocab_size, emb_dim)
        # position embedding (this is what limits input length to max_len)
        self.position_embedding = nn.Embedding(max_len, emb_dim)
        #dropout layer
        self.dropout = nn.Dropout(dropout)
        # transformer blocks (amount defined by num_layers)
        self.layers = nn.ModuleList(
            [TransformerBlock(emb_dim, num_heads, dropout) for _ in range(num_layers)]
        )
        # final layer normalization
        self.final_layer_norm = nn.LayerNorm(emb_dim, eps=1e-5)
        #linear output layer
        self.output_layer = nn.Linear(emb_dim, vocab_size, bias=False)
        
        # initialize weights
        initialize_gpt2_weights(self)
        
        # share output layer weights with token embedding weights
        self.output_layer.weight = self.token_embedding.weight
        
    # x shape (batch_size, seq_len)
    def forward(self, x, mask=None):
        B, T = x.shape
        # create input to the position embeddings
        pos = torch.arange(T, device=x.device)
        # run input through token embedding
        tok_emb = self.token_embedding(x)
        # run input through position embedding
        pos_emb = self.position_embedding(pos)
        # sum the token and position embeddings
        x = tok_emb + pos_emb
        # apply dropout to the embeddings
        x = self.dropout(x)
        # run through the transformer blocks
        for layer in self.layers:
            x = layer(x, mask)
        # apply final layer normalization
        x = self.final_layer_norm(x)
        # run through the output layer to get logits for each token in the vocabulary
        logits = self.output_layer(x)
        
        return logits
