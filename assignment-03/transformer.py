# transformer.py

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import time
import torch
import torch.nn as nn
import numpy as np
import random
from torch import optim
import matplotlib.pyplot as plt
from typing import List
from utils import *
import torch.nn.functional as F
import math

class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        # nn.Linear only precesses the last dimension
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        # tag for whether to use NANOgpt initialization strategy
        self.c_proj.NANOGPT_SCALE_INIT = 1
        # regularization
        self.n_head = config.n_head
        self.n_embd = config.n_embd

    def forward(self, x):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)
        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        # nh is "number of heads", hs is "head size", and C (number of channels) = nh * hs
        # why not explain it clearly? C (number of channels) is the dimension of tokens
        # e.g. in GPT-2 (124M), n_head=12, hs=64, so nh*hs=C=768 channels in the Transformer
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        # before transpose: (batch size, sequence length, numbers of heads, head size) 
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        # Attention(Q, K, V) = softmax(QK^T / √d_k) × V
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True) # flash attention
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side
        # output projection -> (batch size, sequence length, embedding dimensionality) again
        y = self.c_proj(y)
        return y


class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu    = nn.GELU(approximate='tanh')
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x

class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        # two layer norm
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        # residual connection
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


# Wraps an example: stores the raw input string (input), the indexed form of the string (input_indexed),
# a tensorized version of that (input_tensor), the raw outputs (output; a numpy array) and a tensorized version
# of it (output_tensor).
# Per the task definition, the outputs are 0, 1, or 2 based on whether the character occurs 0, 1, or 2 or more
# times previously in the input sequence (not counting the current occurrence).
class LetterCountingExample(object):
    def __init__(self, input: str, output: np.array, vocab_index: Indexer):
        self.input = input
        # convert char into index
        self.input_indexed = np.array([vocab_index.index_of(ci) for ci in input])
        self.input_tensor = torch.LongTensor(self.input_indexed)
        self.output = output
        self.output_tensor = torch.LongTensor(self.output)


# Should contain your overall Transformer implementation. You will want to use Transformer layer to implement
# a single layer of the Transformer; this Module will take the raw words as input and do all of the steps necessary
# to return distributions over the labels (0, 1, or 2).
class Transformer(nn.Module):
    def __init__(self, vocab_size, num_positions, d_model, d_internal, num_classes, num_layers, dropout, use_causal_mask=True):
        """
        :param vocab_size: vocabulary size of the embedding layer
        :param num_positions: max sequence length that will be fed to the model; should be 20
        :param d_model: see TransformerLayer
        :param d_internal: see TransformerLayer
        :param num_classes: number of classes predicted at the output layer; should be 3
        :param num_layers: number of TransformerLayers to use; can be whatever you want
        :param use_causal_mask: True for BEFORE task (causal), False for BEFOREAFTER task (full attention)
        """
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, num_positions = num_positions, batched = True)
        self.layers = nn.ModuleList([TransformerLayer(d_model, d_internal, dropout, use_causal_mask) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, indices):
        """
        :param indices: list of input indices
        :return: A tuple of the softmax log probabilities (should be a 20x3 matrix for single sample, or [batch, 20, 3] for batch) and a list of the attention
        maps you use in your layers (can be variable length, but each should be a 20x20 matrix for single sample, or [batch, 20, 20] for batch)
        """
        # [batch size, sequence length]
        single_sample = indices.dim() == 1
        if single_sample:
            indices = indices.unsqueeze(0)
        
        # [batch size, sequence length, d_model]
        x = self.token_embed(indices)
        x = self.pos_encoder(x)

        # attn_maps: [num_layers, batch size, sequence length, sequence length]
        attn_maps = []
        for layer in self.layers:
            x, attn_map = layer(x)
            attn_maps.append(attn_map)
        
        x = self.final_norm(x)
        # logits: [batch size, sequence length, num_classes]
        logits = self.classifier(x)
        # log_probs: [batch size, sequence length, num_classes]
        log_probs = F.log_softmax(logits, dim = -1)
        
        if single_sample:
            log_probs = log_probs.squeeze(0)
            attn_maps = [attn.squeeze(0) for attn in attn_maps]

        return log_probs, attn_maps


# Your implementation of the Transformer layer goes here. It should take vectors and return the same number of vectors
# of the same length, applying self-attention, the feedforward layer, etc.
class TransformerLayer(nn.Module):
    def __init__(self, d_model, d_internal, dropout = 0.2, use_causal_mask=True):
        """
        :param d_model: The dimension of the inputs and outputs of the layer (note that the inputs and outputs
        have to be the same size for the residual connection to work)
        :param d_internal: The "internal" dimension used in the self-attention computation. Your keys and queries
        should both be of this length.
        :param use_causal_mask: True for causal mask (BEFORE task), False for full attention (BEFOREAFTER task)
        """
        super().__init__()
        self.w_q = nn.Linear(d_model, d_internal)
        self.w_k = nn.Linear(d_model, d_internal)
        self.w_v = nn.Linear(d_model, d_internal)
        self.w_o = nn.Linear(d_internal, d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model)
        )
        self.norm_1 = nn.LayerNorm(d_model)
        self.norm_2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(d_internal)
        self.use_causal_mask = use_causal_mask

    def forward(self, input_vecs):
        """
        :param input_vecs: an input tensor of shape [batch, seq len, d_model]
        :return: a tuple of two elements:
            - a tensor of shape [batch, seq len, d_model]
            - a tensor of shape [batch, seq len, seq len], representing the attention map for this layer
        """
        x = input_vecs
        batch_size, seq_len = x.size(0), x.size(1)
        h1 = self.norm_1(x)
        # [batch, seq len, d_internal]
        q = self.w_q(h1)
        k = self.w_k(h1)
        v = self.w_v(h1)

        # [batch, seq len, seq len]
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        if self.use_causal_mask:
            # lower triangle matrix [seq len, seq len]
            causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=attn_scores.device, dtype=torch.bool))
            # [1, seq len, seq len] -> [batch size, seq len, seq len]
            causal_mask = causal_mask.unsqueeze(0).expand(batch_size, -1, -1)
            # upper triangle without diag is -inf
            attn_scores = attn_scores.masked_fill(~causal_mask, float('-inf'))
        # each row is A certern query's similarity with different keys, key is the -1 dimension
        attn_map = F.softmax(attn_scores, dim=-1)
        attn_map = self.dropout(attn_map)
        # [batch, seq len, d_internal]
        attn_output = torch.matmul(attn_map, v)
        # # [batch, seq len, d_model]
        attn_output = self.w_o(attn_output)
        
        x = x + self.dropout(attn_output)
        h2 = self.norm_2(x)
        ff_output = self.ffn(h2)
        x = x + self.dropout(ff_output)

        return x, attn_map


# Implementation of positional encoding that you can use in your network
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, num_positions: int=20, batched=False):
        """
        :param d_model: dimensionality of the embedding layer to your model; since the position encodings are being
        added to character encodings, these need to match (and will match the dimension of the subsequent Transformer
        layer inputs/outputs)
        :param num_positions: the number of positions that need to be encoded; the maximum sequence length this
        module will see
        :param batched: True if you are using batching, False otherwise
        """
        super().__init__()
        # Dict size
        self.emb = nn.Embedding(num_positions, d_model)
        self.batched = batched

    def forward(self, x):
        """
        :param x: If using batching, should be [batch size, seq len, embedding dim]. Otherwise, [seq len, embedding dim]
        :return: a tensor of the same size with positional embeddings added in
        """
        # Second-to-last dimension will always be sequence length
        input_size = x.shape[-2]
        indices_to_embed = torch.arange(input_size, device = x.device, dtype = torch.long)
        if self.batched:
            # Use unsqueeze to form a [1, seq len, embedding dim] tensor -- broadcasting will ensure that this
            # gets added correctly across the batch
            emb_unsq = self.emb(indices_to_embed).unsqueeze(0)
            return x + emb_unsq
        else:
            return x + self.emb(indices_to_embed)


# This is a skeleton for train_classifier: you can implement this however you want
def train_classifier(args, train, dev):
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    vocab_size = 27
    num_positions = 20
    d_model = 128
    d_internal = 64
    num_layers = 3
    num_epochs = 10
    num_classes = 3
    learning_rate = 1e-3
    batch_size = 64
    dropout = 0.2
    
    use_causal_mask = (args.task == 'BEFORE')
    model = Transformer(
        vocab_size = vocab_size,
        num_positions = num_positions,
        d_model = d_model,
        d_internal = d_internal,
        num_classes = num_classes,
        num_layers = num_layers,
        dropout = dropout,
        use_causal_mask = use_causal_mask
    )
    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay = 5e-4)
    loss_fcn = nn.NLLLoss()

    # activate dropout, bathnorm and grad calculate
    model.train()
    for epoch in range(num_epochs):
        random.shuffle(train)
        epoch_loss = 0.0
        num_batches = 0

        for i in range(0, len(train), batch_size):
            batch_examples = train[i: i + batch_size]
            batch_inputs = torch.stack([ex.input_tensor for ex in batch_examples]).to(device)
            batch_targets = torch.stack([ex.output_tensor for ex in batch_examples]).to(device)
            
            # log_prob: [batch size, seq len, num_classes] -> [batch size * seq len, num_classes]
            log_probs, _ = model(batch_inputs)
            log_probs_flat = log_probs.view(-1, num_classes)
            # targets_flat: [batch size * seq len, num_classes] -> [batch size * seq len] 
            targets_flat = batch_targets.view(-1)
            loss = loss_fcn(log_probs_flat, targets_flat)

            optimizer.zero_grad()
            # get each parameter's gradient
            loss.backward()
            # update each gradient
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1
        
        print(f"Epoch {epoch + 1}/{num_epochs} - average loss: {epoch_loss / num_batches:.4f}")

    # do not use dropout
    model.eval()
    model = model.cpu()
    return model


####################################
# DO NOT MODIFY IN YOUR SUBMISSION #
####################################
def decode(model: Transformer, dev_examples: List[LetterCountingExample], do_print=False, do_plot_attn=False):
    """
    Decodes the given dataset, does plotting and printing of examples, and prints the final accuracy.
    :param model: your Transformer that returns log probabilities at each position in the input
    :param dev_examples: the list of LetterCountingExample
    :param do_print: True if you want to print the input/gold/predictions for the examples, false otherwise
    :param do_plot_attn: True if you want to write out plots for each example, false otherwise
    :return:
    """
    num_correct = 0
    num_total = 0
    if len(dev_examples) > 100:
        print("Decoding on a large number of examples (%i); not printing or plotting" % len(dev_examples))
        do_print = False
        do_plot_attn = False
    for i in range(0, len(dev_examples)):
        ex = dev_examples[i]
        (log_probs, attn_maps) = model.forward(ex.input_tensor)
        predictions = np.argmax(log_probs.detach().numpy(), axis=1)
        if do_print:
            print("INPUT %i: %s" % (i, ex.input))
            print("GOLD %i: %s" % (i, repr(ex.output.astype(dtype=int))))
            print("PRED %i: %s" % (i, repr(predictions)))
        if do_plot_attn:
            for j in range(0, len(attn_maps)):
                attn_map = attn_maps[j]
                fig, ax = plt.subplots()
                im = ax.imshow(attn_map.detach().numpy(), cmap='hot', interpolation='nearest')
                ax.set_xticks(np.arange(len(ex.input)), labels=ex.input)
                ax.set_yticks(np.arange(len(ex.input)), labels=ex.input)
                ax.xaxis.tick_top()
                # plt.show()
                plt.savefig("plots/%i_attns%i.png" % (i, j))
                plt.close()
        acc = sum([predictions[i] == ex.output[i] for i in range(0, len(predictions))])
        num_correct += acc
        num_total += len(predictions)
    print("Accuracy: %i / %i = %f" % (num_correct, num_total, float(num_correct) / num_total))

