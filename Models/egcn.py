import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
import math


class EGCN_PyG(nn.Module):
    def __init__(self, dynamic_data, hidden_dims, activation=nn.ReLU(), 
                 num_gru_layers=2, dropout=0.3, time_steps=None, device=None):
        """
        EGCN 的 PyTorch Geometric 版本
        
        Args:
            dynamic_data: 动态图数据，包含 edge_index 和 edge_time
            hidden_dims: 各层隐藏维度列表，如 [input_dim, hidden1, hidden2]
            activation: 激活函数
            num_gru_layers: GRU 演化层数
            dropout: dropout 率
            time_steps: 时间步列表
            device: 设备
        """
        super().__init__()
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.time_steps = time_steps if time_steps else list(range(dynamic_data.edge_time.min(), 
                                                                   dynamic_data.edge_time.max()+1))
        self.year_to_idx = {year: idx for idx, year in enumerate(self.time_steps)}
        
        self.num_nodes = dynamic_data.num_nodes
        
        # 构建时间步子图
        self.subgraphs = self._build_temporal_subgraphs(dynamic_data)
        
        # 初始化 GRCU 层
        self.grcu_layers = nn.ModuleList()
        self.hidden_dims = hidden_dims
        
        for i in range(1, len(hidden_dims)):
            grcu_layer = GRCU_PyG(
                in_feats=hidden_dims[i-1],
                out_feats=hidden_dims[i],
                activation=activation,
                dropout=dropout
            )
            self.grcu_layers.append(grcu_layer)
        
        # 添加边预测器（可选）
        self.edge_predictor = nn.Sequential(
            nn.Linear(2 * hidden_dims[-1] + 1, 256),  # 两个节点嵌入 + 时间特征
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        self.to(self.device)
    
    def _build_temporal_subgraphs(self, dynamic_data):
        """构建时间步子图列表"""
        subgraphs = []
        for t in self.time_steps:
            # 过滤出当前时间步的边
            mask = dynamic_data.edge_time == t
            filtered_edge_index = dynamic_data.edge_index[:, mask]
            
            # 创建子图数据 - 修复 edge_attr 处理
            subgraph_kwargs = {
                'x': dynamic_data.x,
                'edge_index': filtered_edge_index,
                'num_nodes': self.num_nodes
            }
            
            # 只有当 edge_attr 存在且不为 None 时才添加
            if hasattr(dynamic_data, 'edge_attr') and dynamic_data.edge_attr is not None:
                subgraph_kwargs['edge_attr'] = dynamic_data.edge_attr[mask]
            
            subgraph_data = Data(**subgraph_kwargs).to(self.device)
            subgraphs.append(subgraph_data)
        
        return subgraphs
    
    def forward(self, node_pairs, time_indices):
        """
        前向传播
        
        Args:
            node_pairs: [batch_size, 2] 节点对
            time_indices: [batch_size] 时间步年份（如 2013, 2014等）
        
        Returns:
            边存在的概率
        """
        # 初始化节点特征序列
        node_feats_seq = []
        for subgraph in self.subgraphs:
            node_feats_seq.append(subgraph.x.unsqueeze(0))  # [1, num_nodes, feat_dim]
        
        # 堆叠成序列 [num_time_steps, num_nodes, feat_dim]
        node_feats_seq = torch.cat(node_feats_seq, dim=0)
        
        # 通过 GRCU 层
        for grcu_layer in self.grcu_layers:
            node_feats_seq = grcu_layer(self.subgraphs, node_feats_seq)
        
        # 批量处理：将年份转换为索引
        batch_size = len(time_indices)
        
        # 确保 time_indices 是 CPU 上的列表
        if torch.is_tensor(time_indices):
            time_years = time_indices.cpu().numpy()
        else:
            time_years = time_indices
        
        # 转换为索引（处理不在列表中的年份）
        time_positions = []
        for year in time_years:
            if year in self.year_to_idx:
                time_positions.append(self.year_to_idx[year])
            else:
                # 找到最接近的年份
                closest_idx = min(range(len(self.time_steps)), 
                                key=lambda i: abs(self.time_steps[i] - year))
                time_positions.append(closest_idx)
        
        time_positions = torch.tensor(time_positions, device=self.device, dtype=torch.long)
        
        # 确保 node_pairs 是张量
        if not torch.is_tensor(node_pairs):
            node_pairs = torch.tensor(node_pairs, device=self.device, dtype=torch.long)
        
        u_indices = node_pairs[:, 0].long()
        v_indices = node_pairs[:, 1].long()
        
        # 批量获取节点嵌入
        emb_u = node_feats_seq[time_positions, u_indices]  # [batch_size, hidden_dim]
        emb_v = node_feats_seq[time_positions, v_indices]  # [batch_size, hidden_dim]
        
        # 计算内积得分（你可以替换为更复杂的边预测器）
        scores = torch.sum(emb_u * emb_v, dim=1)
        predictions = torch.sigmoid(scores)
        
        # 使用边预测器（而不是简单的内积）
        # 归一化时间特征
        time_normalized = time_positions.float() / len(self.time_steps)
        time_normalized = time_normalized.unsqueeze(1)  # [batch_size, 1]
        
        # 拼接特征
        pair_features = torch.cat([emb_u, emb_v, time_normalized], dim=1)
        
        # 通过边预测器
        predictions = self.edge_predictor(pair_features).squeeze(1)
        
        return predictions

class EGCN_PyG_Vectorized(nn.Module):
    """向量化版本的 EGCN，预计算所有邻接矩阵"""
    def __init__(self, dynamic_data, hidden_dims, activation=nn.ReLU(), 
                 num_gru_layers=2, dropout=0.3, time_steps=None, device=None):
        super().__init__()
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.time_steps = time_steps if time_steps else list(range(dynamic_data.edge_time.min(), 
                                                                   dynamic_data.edge_time.max()+1))
        self.year_to_idx = {year: idx for idx, year in enumerate(self.time_steps)}
        
        self.num_nodes = dynamic_data.num_nodes
        # self.node_feats = dynamic_data.x
        self.node_feats = dynamic_data.x.to(self.device)  # 移动到设备上
        # 预计算所有时间步的稀疏邻接矩阵
        self.adj_matrices = self._precompute_adj_matrices(dynamic_data)
        
        # 初始化 GRCU 层
        self.grcu_layers = nn.ModuleList()
        self.hidden_dims = hidden_dims
        
        for i in range(1, len(hidden_dims)):
            grcu_layer = GRCU_PyG_Vectorized(
                in_feats=hidden_dims[i-1],
                out_feats=hidden_dims[i],
                activation=activation,
                dropout=dropout
            )
            self.grcu_layers.append(grcu_layer)
        
        # 边预测器
        self.edge_predictor = nn.Sequential(
            nn.Linear(2 * hidden_dims[-1] + 1, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        self.to(self.device)
    
    def _precompute_adj_matrices(self, dynamic_data):
        """预计算所有时间步的稀疏邻接矩阵"""
        adj_matrices = []
        
        for t in self.time_steps:
            mask = dynamic_data.edge_time == t
            filtered_edge_index = dynamic_data.edge_index[:, mask]
            
            if filtered_edge_index.size(1) > 0:
                # 计算归一化系数
                row, col = filtered_edge_index
                num_edges = row.size(0)
                
                # 使用 bincount 计算度
                deg = torch.bincount(row, minlength=self.num_nodes).float()
                deg_inv_sqrt = deg.pow(-0.5)
                deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
                norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
                
                # 创建稀疏邻接矩阵
                adj = torch.sparse_coo_tensor(
                    filtered_edge_index,
                    norm,
                    size=(self.num_nodes, self.num_nodes)
                )
            else:
                # 空图的邻接矩阵
                adj = torch.sparse_coo_tensor(
                    torch.empty((2, 0), dtype=torch.long),
                    torch.empty((0,)),
                    size=(self.num_nodes, self.num_nodes)
                )
            
            adj_matrices.append(adj.coalesce().to(self.device))
        
        return adj_matrices
    
    def forward(self, node_pairs, time_indices):
        # 初始化节点特征序列
        node_feats_seq = self.node_feats.unsqueeze(0).expand(len(self.time_steps), -1, -1)
        
        # 通过 GRCU 层
        for grcu_layer in self.grcu_layers:
            node_feats_seq = grcu_layer(self.adj_matrices, node_feats_seq)
        
        # 将年份转换为索引
        if torch.is_tensor(time_indices):
            time_years = time_indices.cpu().numpy()
        else:
            time_years = time_indices
        
        time_positions = []
        for year in time_years:
            if year in self.year_to_idx:
                time_positions.append(self.year_to_idx[year])
            else:
                closest_idx = min(range(len(self.time_steps)), 
                                key=lambda i: abs(self.time_steps[i] - year))
                time_positions.append(closest_idx)
        
        time_positions = torch.tensor(time_positions, device=self.device, dtype=torch.long)
        
        if not torch.is_tensor(node_pairs):
            node_pairs = torch.tensor(node_pairs, device=self.device, dtype=torch.long)
        
        u_indices = node_pairs[:, 0].long()
        v_indices = node_pairs[:, 1].long()
        
        # 批量获取节点嵌入
        emb_u = node_feats_seq[time_positions, u_indices]
        emb_v = node_feats_seq[time_positions, v_indices]
        
        # 归一化时间特征
        time_normalized = time_positions.float() / len(self.time_steps)
        time_normalized = time_normalized.unsqueeze(1)
        
        # 拼接特征并通过边预测器
        pair_features = torch.cat([emb_u, emb_v, time_normalized], dim=1)
        predictions = self.edge_predictor(pair_features).squeeze(1)
        
        return predictions

class GRCU_PyG_Vectorized(nn.Module):
    """向量化版本的 GRCU 层，使用预计算的稀疏邻接矩阵"""
    def __init__(self, in_feats, out_feats, activation, dropout=0.3):
        super().__init__()
        self.in_feats = in_feats
        self.out_feats = out_feats
        self.activation = activation
        
        # 权重演化单元
        self.evolve_weights = MatGRUCell_PyG(rows=in_feats, cols=out_feats)
        
        # 初始 GCN 权重
        self.gcn_init_weights = nn.Parameter(torch.Tensor(in_feats, out_feats))
        self.reset_param(self.gcn_init_weights)
        
        self.dropout = nn.Dropout(dropout)
    
    def reset_param(self, t):
        stdv = 1. / math.sqrt(t.size(1))
        t.data.uniform_(-stdv, stdv)
    
    def forward(self, adj_matrices, node_feats_seq):
        num_timesteps = len(adj_matrices)
        
        # 初始化权重
        gcn_weights = self.gcn_init_weights
        
        # 存储每个时间步的输出
        out_seq = []
        
        for t in range(num_timesteps):
            node_feats = node_feats_seq[t]
            adj_matrix = adj_matrices[t]
            
            # 演化权重
            gcn_weights = self.evolve_weights(gcn_weights, node_feats)
            
            # 线性变换
            transformed = node_feats @ gcn_weights
            
            # 稀疏矩阵乘法（非常高效）
            if adj_matrix._nnz() > 0:  # 检查是否有非零元素
                aggregated = torch.sparse.mm(adj_matrix, transformed)
                out = aggregated + transformed  # 自连接
            else:
                out = transformed  # 只有自连接
            
            # 激活和 dropout
            out = self.activation(out)
            out = self.dropout(out)
            
            out_seq.append(out.unsqueeze(0))
        
        return torch.cat(out_seq, dim=0)

class GRCU_PyG(nn.Module):
    """PyG 版本的 GRCU 层"""
    def __init__(self, in_feats, out_feats, activation, dropout=0.3):
        super().__init__()
        self.in_feats = in_feats
        self.out_feats = out_feats
        self.activation = activation
        
        # 权重演化单元
        self.evolve_weights = MatGRUCell_PyG(rows=in_feats, cols=out_feats)
        
        # 初始 GCN 权重
        self.gcn_init_weights = nn.Parameter(torch.Tensor(in_feats, out_feats))
        self.reset_param(self.gcn_init_weights)
        
        # dropout
        self.dropout = nn.Dropout(dropout)
    
    def reset_param(self, t):
        """参数初始化"""
        stdv = 1. / math.sqrt(t.size(1))
        t.data.uniform_(-stdv, stdv)
    
    def forward(self, subgraphs, node_feats_seq):
        """
        Args:
            subgraphs: 时间步子图列表
            node_feats_seq: 节点特征序列 [num_timesteps, num_nodes, in_feats]
        
        Returns:
            更新后的节点特征序列 [num_timesteps, num_nodes, out_feats]
        """
        num_timesteps = len(subgraphs)
        num_nodes = node_feats_seq.size(1)
        
        # 初始化权重
        gcn_weights = self.gcn_init_weights
        
        # 存储每个时间步的输出
        out_seq = []
        
        for t in range(num_timesteps):
            # 当前时间步的节点特征
            node_feats = node_feats_seq[t]  # [num_nodes, in_feats]
            
            # 演化权重
            gcn_weights = self.evolve_weights(gcn_weights, node_feats)
            
            # 获取当前图的邻接关系
            subgraph = subgraphs[t]
            edge_index = subgraph.edge_index
            num_edges = edge_index.size(1)
            
            if num_edges > 0:
                # 计算归一化系数（GCN 的对称归一化）
                row, col = edge_index
                deg = torch.zeros(num_nodes, device=node_feats.device)
                deg = deg.scatter_add_(0, row, torch.ones(num_edges, device=node_feats.device))
                deg_inv_sqrt = deg.pow(-0.5)
                deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
                norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
                
                # 线性变换
                transformed = node_feats @ gcn_weights  # [num_nodes, out_feats]
                
                # 消息传递（手动实现 GCN 卷积）
                out = torch.zeros_like(transformed)
                for i in range(num_edges):
                    src, dst = col[i], row[i]
                    out[dst] += transformed[src] * norm[i]
                
                # 自连接（添加自身特征）
                out = out + transformed
                
                # 激活和 dropout
                out = self.activation(out)
                out = self.dropout(out)
            else:
                # 如果没有边，只做线性变换
                out = node_feats @ gcn_weights
                out = self.activation(out)
                out = self.dropout(out)
            
            out_seq.append(out.unsqueeze(0))
        
        # 堆叠成序列
        return torch.cat(out_seq, dim=0)


class MatGRUCell_PyG(nn.Module):
    """PyG 版本的矩阵 GRU 单元"""
    def __init__(self, rows, cols):
        super().__init__()
        self.rows = rows
        self.cols = cols
        
        # 三个门控
        self.update_gate = MatGRUGate_PyG(rows, cols, torch.nn.Sigmoid())
        self.reset_gate = MatGRUGate_PyG(rows, cols, torch.nn.Sigmoid())
        self.candidate_gate = MatGRUGate_PyG(rows, cols, torch.nn.Tanh())
        
        # TopK 选择（可选，用于稀疏化）
        self.use_topk = False
        if self.use_topk:
            self.topk = TopK_PyG(feats=rows, k=cols)
    
    def forward(self, prev_weights, node_feats, mask=None):
        """
        Args:
            prev_weights: 上一时间步的权重 [rows, cols]
            node_feats: 节点特征 [num_nodes, rows]
            mask: 可选掩码
        
        Returns:
            新权重 [rows, cols]
        """
        # 聚合节点特征（取均值）
        aggregated = torch.mean(node_feats, dim=0, keepdim=True)  # [1, rows]
        
        if self.use_topk and mask is not None:
            z_topk = self.topk(aggregated, mask)
        else:
            z_topk = aggregated.t()  # [rows, 1]
        
        # 更新门
        update = self.update_gate(z_topk, prev_weights)
        
        # 重置门
        reset = self.reset_gate(z_topk, prev_weights)
        
        # 候选状态
        h_cap = reset * prev_weights
        h_cap = self.candidate_gate(z_topk, h_cap)
        
        # 新权重
        new_weights = (1 - update) * prev_weights + update * h_cap
        
        return new_weights


class MatGRUGate_PyG(nn.Module):
    """PyG 版本的矩阵 GRU 门"""
    def __init__(self, rows, cols, activation):
        super().__init__()
        self.activation = activation
        
        # 权重矩阵
        self.W = nn.Parameter(torch.Tensor(rows, rows))
        self.U = nn.Parameter(torch.Tensor(rows, rows))
        self.bias = nn.Parameter(torch.zeros(rows, cols))
        
        # 初始化
        self.reset_param(self.W)
        self.reset_param(self.U)
    
    def reset_param(self, t):
        stdv = 1. / math.sqrt(t.size(1))
        t.data.uniform_(-stdv, stdv)
    
    def forward(self, x, hidden):
        # x: [rows, 1] 或 [rows, cols]
        # hidden: [rows, cols]
        
        # 确保维度匹配
        if x.dim() == 2 and x.size(1) == 1:
            x = x.expand(-1, hidden.size(1))
        
        out = self.activation(
            self.W @ x + 
            self.U @ hidden + 
            self.bias
        )
        return out


class TopK_PyG(nn.Module):
    """PyG 版本的 TopK 选择"""
    def __init__(self, feats, k):
        super().__init__()
        self.scorer = nn.Parameter(torch.Tensor(feats, 1))
        self.reset_param(self.scorer)
        self.k = k
    
    def reset_param(self, t):
        stdv = 1. / math.sqrt(t.size(0))
        t.data.uniform_(-stdv, stdv)
    
    def forward(self, node_embs, mask):
        # node_embs: [1, feats]
        # mask: 可选
        
        scores = node_embs @ self.scorer / self.scorer.norm()
        
        if mask is not None:
            scores = scores + mask
        
        # 选择 top-k
        vals, indices = torch.topk(scores.view(-1), min(self.k, scores.numel()))
        
        # 创建输出
        out = torch.zeros(self.k, node_embs.size(1), device=node_embs.device)
        num_selected = indices.size(0)
        out[:num_selected] = node_embs[0, indices]
        
        return out.t()  # [feats, k]