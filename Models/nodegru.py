import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
import torch
import torch.nn as nn
# from torch_geometric.utils import subgraph

def build_temporal_subgraphs(dynamic_data, time_steps, device):
    """
    edge_time: [num_edges]，值为整数时间步（如 0,1,2,... 或 2010,2011,...）
    time_steps: 排好序的唯一时间步列表，如 [2010, 2011, ..., 2020]
    返回: List[Data], 每个元素是一个时间步的子图
    """
    subgraphs = []
    for t in time_steps:
        # 方法3：确保节点特征与节点数量一致
        filtered_data = Data(
            x=dynamic_data.x,  # 所有节点的特征保持不变
            edge_index=dynamic_data.edge_index[:, dynamic_data.edge_time == t],
            num_nodes=dynamic_data.num_nodes  # 节点总数不变
        ).to(device)
        subgraphs.append(filtered_data)
    return subgraphs

class BiGRUImputation(nn.Module):
    def __init__(self, dynamic_data:Data, static_hidden_dim, dynamic_hidden_dim, 
                 num_gcn_layers=2, num_rnn_layers=1, dropout=0.3, 
                 time_steps=list(range(2013, 2026)), device=None):
        super().__init__()
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 存储静态图数据
        self.time_steps=time_steps
        self.dynamic_data = dynamic_data.to(self.device)
        self.num_nodes = dynamic_data.num_nodes
        node_feat_dim = dynamic_data.x.size(1)
        self.subgraphs=build_temporal_subgraphs(dynamic_data, time_steps, self.device)
        
        # 1. 静态图编码器 (GCN)
        self.static_encoder = GCNEncoder(
            input_dim=node_feat_dim,
            hidden_dim=static_hidden_dim,
            output_dim=static_hidden_dim,
            num_layers=num_gcn_layers,
            dropout=dropout
        )
        
        # 2. 动态时序编码器 (Bi-GRU) - 替换LSTM为GRU
        self.temporal_encoder = nn.GRU(
            input_size=static_hidden_dim,
            hidden_size=dynamic_hidden_dim,
            num_layers=num_rnn_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_rnn_layers > 1 else 0
        )
        
        # 3. 连边预测器 (保持不变)
        self.edge_predictor = nn.Sequential(
            nn.Linear(4 * dynamic_hidden_dim + 1, 256),  # 多了一个时间维度
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        self.dynamic_hidden_dim = dynamic_hidden_dim
        self.static_hidden_dim = static_hidden_dim
        self.to(self.device)
        # 预计算静态嵌入（可选，如果内存允许）
        self.cached_static_embeddings = None

    def forward(self, node_pairs, time_indices):
        """
        node_pairs: [batch_size, 2] 要预测的节点对
        time_indices: [batch_size] 每个节点对对应的时间步索引
        """
        # time_indices 是20XX的年份
                
        # 处理时间序列 - 这里我们假设每个batch包含多个时间步的节点对
        # 我们需要根据time_indices来组织数据
        
        unique_times, time_groups = torch.unique(time_indices, return_inverse=True)
        num_times = len(unique_times)
        
        # 为每个时间步创建节点嵌入序列
        time_embeddings = []
        for subgraph in self.subgraphs:
            static_embeddings = self.static_encoder(subgraph)
            time_embeddings.append(static_embeddings.unsqueeze(0))  # [1, num_nodes, static_hidden_dim]
        
        # 堆叠所有时间步 [num_times, num_nodes, static_hidden_dim]
        static_sequence = torch.cat(time_embeddings, dim=0)
        
        # 重塑用于GRU [num_nodes, num_times, static_hidden_dim]
        self.gru_input = static_sequence.transpose(0, 1)
        
        # 应用双向GRU [num_nodes, num_times, 2*dynamic_hidden_dim]
        # GRU只返回一个输出，而LSTM返回(output, (h_n, c_n))
        dynamic_sequence, _ = self.temporal_encoder(self.gru_input)
        
        # 转回 [num_times, num_nodes, 2*dynamic_hidden_dim]
        dynamic_embeddings = dynamic_sequence.transpose(0, 1)
        
        # 边预测
        predictions = []
        for i, (node_pair, t_idx) in enumerate(zip(node_pairs, time_indices)):
            # 找到对应的时间索引
            time_pos = (unique_times == t_idx).nonzero(as_tuple=True)[0]
            if len(time_pos) == 0:
                continue
                
            time_pos = time_pos[0]
            u, v = node_pair[0], node_pair[1]
            
            # 获取节点u和v在对应时间步的动态嵌入
            emb_u = dynamic_embeddings[time_pos, u, :]  # [2*dynamic_hidden_dim]
            emb_v = dynamic_embeddings[time_pos, v, :]  # [2*dynamic_hidden_dim]

            time_var = torch.Tensor([time_pos/num_times]).to(self.device)
            
            # 拼接特征并预测
            pair_features = torch.cat([emb_u, emb_v, time_var], dim=-1)  # [4*dynamic_hidden_dim+1] 引入了时间信息
            prob = self.edge_predictor(pair_features).squeeze(-1)
            predictions.append(prob)
        
        return torch.stack(predictions) if predictions else torch.tensor([], device=self.device)

class BiLstmImputation(nn.Module):
    def __init__(self, dynamic_data:Data, static_hidden_dim, dynamic_hidden_dim, 
                 num_gcn_layers=2, num_rnn_layers=1, dropout=0.3, 
                 time_steps=list(range(2013, 2026)), device=None):
        super().__init__()
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 存储静态图数据
        self.time_steps=time_steps
        self.dynamic_data = dynamic_data.to(self.device)
        self.num_nodes = dynamic_data.num_nodes
        node_feat_dim = dynamic_data.x.size(1)
        self.subgraphs=build_temporal_subgraphs(dynamic_data, time_steps, self.device)
        
        # 1. 静态图编码器 (GCN)
        self.static_encoder = GCNEncoder(
            input_dim=node_feat_dim,
            hidden_dim=static_hidden_dim,
            output_dim=static_hidden_dim,
            num_layers=num_gcn_layers,
            dropout=dropout
        )
        
        # 2. 动态时序编码器 (Bi-LSTM)
        self.temporal_encoder = nn.LSTM(
            input_size=static_hidden_dim,
            hidden_size=dynamic_hidden_dim,
            num_layers=num_rnn_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_rnn_layers > 1 else 0
        )
        
        # 3. 连边预测器
        self.edge_predictor = nn.Sequential(
            nn.Linear(4 * dynamic_hidden_dim+1, 256),  # 多了一个时间维度
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        self.dynamic_hidden_dim = dynamic_hidden_dim
        self.static_hidden_dim = static_hidden_dim
        self.to(self.device)
        # 预计算静态嵌入（可选，如果内存允许）
        self.cached_static_embeddings = None

    def forward(self, node_pairs, time_indices):
        """
        node_pairs: [batch_size, 2] 要预测的节点对
        time_indices: [batch_size] 每个节点对对应的时间步索引
        """
        # time_indices 是20XX的年份
          # [num_nodes, static_hidden_dim]
                
        # 处理时间序列 - 这里我们假设每个batch包含多个时间步的节点对
        # 我们需要根据time_indices来组织数据
        
        unique_times, time_groups = torch.unique(time_indices, return_inverse=True)
        num_times = len(unique_times)
        
        # 为每个时间步创建节点嵌入序列
        time_embeddings = []
        for subgraph in self.subgraphs:
            static_embeddings = self.static_encoder(subgraph)
            time_embeddings.append(static_embeddings.unsqueeze(0))  # [1, num_nodes, static_hidden_dim]
        
        # 堆叠所有时间步 [num_times, num_nodes, static_hidden_dim]
        static_sequence = torch.cat(time_embeddings, dim=0)
        
        # 重塑用于LSTM [num_nodes, num_times, static_hidden_dim]
        self.lstm_input = static_sequence.transpose(0, 1)
        
        # 应用双向LSTM [num_nodes, num_times, 2*dynamic_hidden_dim]
        dynamic_sequence, _ = self.temporal_encoder(self.lstm_input)
        
        # 转回 [num_times, num_nodes, 2*dynamic_hidden_dim]
        dynamic_embeddings = dynamic_sequence.transpose(0, 1)
        
        # 边预测
        predictions = []
        for i, (node_pair, t_idx) in enumerate(zip(node_pairs, time_indices)):
            # 找到对应的时间索引
            time_pos = (unique_times == t_idx).nonzero(as_tuple=True)[0]
            if len(time_pos) == 0:
                continue
                
            time_pos = time_pos[0]
            u, v = node_pair[0], node_pair[1]
            
            # 获取节点u和v在对应时间步的动态嵌入
            emb_u = dynamic_embeddings[time_pos, u, :]  # [2*dynamic_hidden_dim]
            emb_v = dynamic_embeddings[time_pos, v, :]  # [2*dynamic_hidden_dim]

            time_var=torch.Tensor([time_pos/num_times]).to(self.device)
            
            # 拼接特征并预测
            pair_features = torch.cat([emb_u, emb_v, time_var], dim=-1)  # [4*dynamic_hidden_dim+1] 引入了时间信息
            prob = self.edge_predictor(pair_features).squeeze(-1)
            predictions.append(prob)
        
        return torch.stack(predictions) if predictions else torch.tensor([], device=self.device)

class GCNEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.3):
        super().__init__()
        self.convs = nn.ModuleList()
        
        # 输入层
        self.convs.append(GCNConv(input_dim, hidden_dim))
        
        # 隐藏层
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        
        # 输出层
        if num_layers > 1:
            self.convs.append(GCNConv(hidden_dim, output_dim))
        
        self.dropout = dropout
        self.num_layers = num_layers

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i != self.num_layers - 1:  # 除了最后一层都加激活函数和dropout
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        return x