import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data

def build_temporal_subgraphs(dynamic_data, time_steps, device):
    """
    edge_time: [num_edges]，值为整数时间步（如 0,1,2,... 或 2010,2011,...）
    time_steps: 排好序的唯一时间步列表，如 [2010, 2011, ..., 2020]
    返回: List[Data], 每个元素是一个时间步的子图
    """
    subgraphs = []
    for t in time_steps:
        filtered_data = Data(
            x=dynamic_data.x,  # 所有节点的特征保持不变
            edge_index=dynamic_data.edge_index[:, dynamic_data.edge_time == t],
            num_nodes=dynamic_data.num_nodes  # 节点总数不变
        ).to(device)
        subgraphs.append(filtered_data)
    return subgraphs

class PyG_TemporalGCNLayer(nn.Module):
    """
    TNA 核心层的 PyG 实现：GCN 提取空间特征 -> GRU 提取时序特征 -> Skip Connection
    """
    def __init__(self, in_channels, out_channels, num_nodes, dropout=0.3, bidirectional=True):
        super().__init__()
        self.num_nodes = num_nodes
        self.bidirectional = bidirectional
        self.out_channels = out_channels
        
        # 空间卷积 (PyG)
        self.gcn = GCNConv(in_channels, out_channels)
        self.gcn_norm = nn.LayerNorm(out_channels)
        
        # 时序处理 (GRU)
        # 注意：为了支持双向，我们在这里使用标准的 nn.GRU 而不是 GRUCell
        self.rnn = nn.GRU(
            input_size=out_channels,
            hidden_size=out_channels,
            num_layers=1,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        # 跳跃连接
        rnn_out_dim = out_channels * 2 if bidirectional else out_channels
        self.skip = nn.Linear(rnn_out_dim + out_channels, rnn_out_dim)
        self.norm = nn.LayerNorm(rnn_out_dim)

    def forward(self, x_seq, edge_index_list):
        """
        x_seq: [num_times, num_nodes, in_channels]
        edge_index_list: List of edge_index for each time step
        """
        num_times = x_seq.size(0)
        
        # 1. 空间维度：逐时间步应用 GCN
        spatial_feats = []
        for t in range(num_times):
            h_t = F.relu(self.gcn(x_seq[t], edge_index_list[t]))
            h_t = self.gcn_norm(h_t)
            spatial_feats.append(h_t.unsqueeze(0))
        
        spatial_feats = torch.cat(spatial_feats, dim=0) # [T, N, out_channels]
        
        # 2. 时序维度：逐节点应用 GRU
        # 重塑为 [N, T, out_channels]
        rnn_input = spatial_feats.transpose(0, 1)
        rnn_output, _ = self.rnn(rnn_input) # [N, T, rnn_out_dim]
        
        # 3. 融合 (Skip Connection)
        # 将原始空间特征拼接到 RNN 输出上
        # spatial_feats.transpose(0, 1) 是 [N, T, out_channels]
        combined = torch.cat([rnn_output, spatial_feats.transpose(0, 1)], dim=-1)
        out = F.leaky_relu(self.skip(combined))
        out = self.norm(out)
        
        # 返回 [T, N, rnn_out_dim]
        return out.transpose(0, 1)
    
class BiTNAImputation(nn.Module):
    def __init__(self, dynamic_data, static_hidden_dim, dynamic_hidden_dim, 
                 dropout=0.3, time_steps=list(range(2013, 2026)), device=None):
        super().__init__()
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.time_steps = time_steps
        self.num_nodes = dynamic_data.num_nodes
        self.node_feat_dim = dynamic_data.x.size(1)
        self.subgraphs = build_temporal_subgraphs(dynamic_data, time_steps, self.device)
        
        # TNA 架构：两层时序图卷积
        # 第一层：从原始特征到中间隐藏层
        self.tna_layer1 = PyG_TemporalGCNLayer(
            self.node_feat_dim, static_hidden_dim, self.num_nodes, dropout, bidirectional=True
        )
        
        # 第二层：输入维度是 layer1 的输出 (static_hidden_dim * 2 因为是双向)
        self.tna_layer2 = PyG_TemporalGCNLayer(
            static_hidden_dim * 2, dynamic_hidden_dim, self.num_nodes, dropout, bidirectional=True
        )

        # 连边预测器 (保持你原来的 MLP 结构)
        # 输入维度：2个节点的嵌入 (2 * dynamic_hidden_dim * 2) + 1个时间特征
        self.edge_predictor = nn.Sequential(
            nn.Linear(4 * dynamic_hidden_dim + 1, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        self.to(self.device)

    def forward(self, node_pairs, time_indices):
        # 1. 准备数据序列
        # x_seq: [T, N, F]
        x_seq = torch.stack([s.x for s in self.subgraphs], dim=0)
        edge_indices = [s.edge_index for s in self.subgraphs]
        
        # 2. TNA 编码阶段
        # Layer 1
        z = self.tna_layer1(x_seq, edge_indices)
        z = F.dropout(z, p=0.3, training=self.training)
        
        # Layer 2
        # z 的形状为 [T, N, dynamic_hidden_dim * 2]
        dynamic_embeddings = self.tna_layer2(z, edge_indices)
        
        # 3. 边预测 (保持你的逻辑)
        unique_times = torch.tensor(self.time_steps).to(self.device)
        num_times = len(unique_times)
        
        predictions = []
        for i, (node_pair, t_idx) in enumerate(zip(node_pairs, time_indices)):
            # 这里的 t_idx 是年份，如 2015
            time_pos = (unique_times == t_idx).nonzero(as_tuple=True)[0]
            if len(time_pos) == 0: continue
            
            t_idx_int = time_pos[0]
            u, v = node_pair[0], node_pair[1]
            
            emb_u = dynamic_embeddings[t_idx_int, u, :] # [2 * dynamic_hidden_dim]
            emb_v = dynamic_embeddings[t_idx_int, v, :] # [2 * dynamic_hidden_dim]
            
            time_var = torch.tensor([t_idx_int.item() / num_times], device=self.device)
            
            pair_features = torch.cat([emb_u, emb_v, time_var], dim=-1)
            prob = self.edge_predictor(pair_features).squeeze(-1)
            predictions.append(prob)
            
        return torch.stack(predictions) if predictions else torch.tensor([], device=self.device)