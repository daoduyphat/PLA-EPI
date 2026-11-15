
from torch import nn
import torch
import numpy as np



import os

def _find_embedding_path():
    candidates = [
        'nucleotide_transformer_6_kmer_embedding.npy',
        os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'nucleotide_transformer_6_kmer_embedding.npy'),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nucleotide_transformer_6_kmer_embedding.npy'),
        '/content/colab/nucleotide_transformer_6_kmer_embedding.npy',
        '/content/nucleotide_transformer_6_kmer_embedding.npy',
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return 'nucleotide_transformer_6_kmer_embedding.npy'

_emb_path = _find_embedding_path()
if os.path.exists(_emb_path):
    embedding_matrix = torch.tensor(np.load(_emb_path), dtype=torch.float32)
    if embedding_matrix.size(0) == 4096:
        null_pad = torch.zeros(1, embedding_matrix.size(1), dtype=embedding_matrix.dtype)
        embedding_matrix = torch.cat([embedding_matrix, null_pad], dim=0)
    print(f"Loaded embedding from {_emb_path}: shape {embedding_matrix.shape}")
else:
    embedding_matrix = torch.empty(4097, 1280, dtype=torch.float32)
    nn.init.xavier_uniform_(embedding_matrix)


class ImprovedAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=8, dropout=0.05):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=False)
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, need_weights=True):
        q_norm = self.norm(q)
        k_norm = self.norm(k)
        v_norm = self.norm(v)
        attn_out, attn_weights = self.attn(q_norm, k_norm, v_norm, need_weights=need_weights, average_attn_weights = False)
        return self.dropout(attn_out), attn_weights


class BCELossSafe(nn.Module):
    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        p = torch.clamp(preds.float().view(-1), min=1e-7, max=1.0 - 1e-7)
        y = targets.float().view(-1)
        device_type = preds.device.type if preds.is_cuda else "cpu"
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            with torch.amp.autocast(device_type, enabled=False):
                return nn.functional.binary_cross_entropy(p, y)
        elif hasattr(torch.cuda, "amp"):
            with torch.cuda.amp.autocast(enabled=False):
                return nn.functional.binary_cross_entropy(p, y)
        return nn.functional.binary_cross_entropy(p, y)


class EPIModel(nn.Module):
    def __init__(self):
        super(EPIModel, self).__init__()

        #embedding
        self.embedding_en = nn.Embedding(4097, 1280)
        self.embedding_pr = nn.Embedding(4097, 1280)

        self.embedding_en.weight = nn.Parameter(embedding_matrix, requires_grad = False)
        self.embedding_pr.weight = nn.Parameter(embedding_matrix, requires_grad = False)

        # self.embedding_en.weight.requires_grad = False
        # self.embedding_pr.requires_grad = False

        
        self.enhancer_sequential = nn.Sequential(nn.Conv1d(in_channels=1280, out_channels=64, kernel_size=40),
                                                 nn.ReLU(),
                                                 nn.MaxPool1d(kernel_size=20, stride=20),
                                                 nn.BatchNorm1d(64),
                                                 nn.Dropout(p=0.5)
                                                 )
        self.promoter_sequential = nn.Sequential(nn.Conv1d(in_channels=1280, out_channels=64, kernel_size=40),
                                                 nn.ReLU(),
                                                 nn.MaxPool1d(kernel_size=20, stride=20),
                                                 nn.BatchNorm1d(64),
                                                 nn.Dropout(p=0.5)
                                                 )
        

        self.linear_layer = nn.Linear(55, 64)
        self.gru1 = nn.GRU(input_size=64, hidden_size=32, bidirectional=True, num_layers=2)
        self.gru2 = nn.GRU(input_size=64, hidden_size=32, bidirectional=True, num_layers=2)

        self.self_attn_en = ImprovedAttention(embed_dim=64, num_heads=8)
        self.self_attn_pr = ImprovedAttention(embed_dim=64, num_heads=8)

        self.self_attn_cr_en = ImprovedAttention(embed_dim=64, num_heads=8)
        self.self_attn_cr_pr = ImprovedAttention(embed_dim=64, num_heads=8)

        self.self_attn_gen= ImprovedAttention(embed_dim=64, num_heads=8)


        
        self.layer_norm = nn.LayerNorm(1280)
        self.batchnorm1d = nn.BatchNorm1d(64)
        self.dropout = nn.Dropout(p=0.5)

        self.fc = nn.Sequential(nn.Linear(245 * 64, 128),
                                nn.BatchNorm1d(128),
                                nn.ReLU(),
                               nn.Dropout(p=0.5),
                               nn.Linear(128, 1)      
               )
        self.criterion = BCELossSafe()

        

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                 nn.init.xavier_uniform_(m.weight)
                 if m.bias is not None:
                     nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.uniform_(m.weight, -0.1, 0.1)
        
        
    def forward(self, enhancer_ids, promoter_ids, gene_data):

        enhancer_embedding = self.embedding_en(enhancer_ids)
        promoter_embedding = self.embedding_pr(promoter_ids)

        gene_data = self.linear_layer(gene_data)
        gene_data = torch.unsqueeze(gene_data, dim=0)
 

        enhancers_output = self.enhancer_sequential(enhancer_embedding.permute(0, 2, 1))
        promoters_output = self.promoter_sequential(promoter_embedding.permute(0, 2, 1))

        
        enh_out, _ = self.gru1(enhancers_output.permute(2, 0, 1))
        prom_out, _ = self.gru2(promoters_output.permute(2, 0, 1))
        

        enhancers_output, self_enh_weights = self.self_attn_en(enh_out, enh_out, enh_out)
        promoters_output, self_prom_weights = self.self_attn_pr(prom_out, prom_out, prom_out)

        enh_cr_output, enh_cross_attn_weights = self.self_attn_cr_en(enh_out, prom_out, prom_out)
        prom_cr_output, prom_cross_attn_weights = self.self_attn_cr_pr(prom_out, enh_out, enh_out)

        enh_out = enh_out + enhancers_output + enh_cr_output 
        prom_out = prom_out + promoters_output + prom_cr_output

        gene_data, gen_attn_weights = self.self_attn_gen(gene_data, gene_data, gene_data)

        stacked_tensor = torch.cat((enh_out, prom_out), dim=0)
        stacked_tensor = torch.cat((stacked_tensor, gene_data), dim=0).permute(1, 2, 0)
        output = self.batchnorm1d(stacked_tensor)
        output = self.dropout(output)
   
        
      
        result = self.fc(output.flatten(start_dim=1))
       
        attention_dict = {
            'cross_attn_enhancer': enh_cross_attn_weights,
            'cross_attn_promoter': prom_cross_attn_weights,
            'self_enh_weights': self_enh_weights,
            'self_prom_weights': self_prom_weights,
            'gen_attn': gen_attn_weights
        }
        
        return torch.sigmoid(result), attention_dict

    def load_state_dict(self, state_dict, strict=True):
        # Compatibility with author's original checkpoint keys (l1GRU -> gru1, l2GRU -> gru2)
        renamed = {}
        for k, v in state_dict.items():
            k_new = k.replace("l1GRU.", "gru1.").replace("l2GRU.", "gru2.")
            renamed[k_new] = v
        # Compatibility with 4096 vs 4097 embedding
        for emb_key in ["embedding_en.weight", "embedding_pr.weight"]:
            if emb_key in renamed and renamed[emb_key].size(0) == 4096 and self.embedding_en.weight.size(0) == 4097:
                pad = torch.zeros(1, 1280, dtype=renamed[emb_key].dtype, device=renamed[emb_key].device)
                renamed[emb_key] = torch.cat([renamed[emb_key], pad], dim=0)
        return super().load_state_dict(renamed, strict=strict)