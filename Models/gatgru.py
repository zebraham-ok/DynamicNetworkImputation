import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv
from torch_geometric.data import Data
import torch
import torch.nn as nn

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

class BiGRUImputationWithGAT(nn.Module):
    def __init__(self, dynamic_data:Data, static_hidden_dim, dynamic_hidden_dim, 
                 num_gat_layers=2, num_rnn_layers=1, dropout=0.3, 
                 time_steps=list(range(2013, 2026)), device=None, heads=4):
        super().__init__()
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 存储静态图数据
        self.time_steps=time_steps
        self.dynamic_data = dynamic_data.to(self.device)
        self.num_nodes = dynamic_data.num_nodes
        node_feat_dim = dynamic_data.x.size(1)
        self.subgraphs=build_temporal_subgraphs(dynamic_data, time_steps, self.device)
        
        # 1. 静态图编码器 (GAT - 图注意力机制)
        self.static_encoder = GATEncoder(
            input_dim=node_feat_dim,
            hidden_dim=static_hidden_dim,
            output_dim=static_hidden_dim,
            num_layers=num_gat_layers,
            dropout=dropout,
            heads=heads
        )
        
        # 2. 动态时序编码器 (Bi-GRU)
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

class GATEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.3, heads=4):
        super().__init__()
        self.convs = nn.ModuleList()
        self.dropout = dropout
        self.num_layers = num_layers
        self.heads = heads

        current_dim = input_dim
        for i in range(num_layers):
            if i == num_layers - 1:
                # 最后一层：单头，输出 output_dim
                conv = GATConv(current_dim, output_dim, heads=1, concat=False, dropout=dropout)
                current_dim = output_dim
            else:
                # 中间层：多头，concat=True（默认），输出 hidden_dim * heads
                conv = GATConv(current_dim, hidden_dim, heads=heads, dropout=dropout)
                current_dim = hidden_dim * heads
            self.convs.append(conv)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i != self.num_layers - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x

# 可以创建混合GCN+GAT的编码器
class HybridGraphEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=3, dropout=0.3, heads=4):
        super().__init__()
        self.convs = nn.ModuleList()
        
        # 第一层：GCN捕获全局结构
        self.convs.append(GCNConv(input_dim, hidden_dim))
        
        # 中间层：GAT捕获注意力机制
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_dim, hidden_dim, heads=heads, dropout=dropout))
            # 如果使用多头GAT，需要调整维度
            hidden_dim = hidden_dim * heads  # 调整维度以匹配多头输出
        
        # 输出层：GCN或GAT
        if num_layers > 1:
            # 如果是多头GAT的下一层，需要调整输入维度
            if isinstance(self.convs[-1], GATConv):
                self.convs.append(GCNConv(hidden_dim, output_dim))
            else:
                self.convs.append(GATConv(hidden_dim, output_dim, heads=1, dropout=dropout))
        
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

# 可选：在边预测器中添加注意力机制
class AttentionEdgePredictor(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
            nn.Softmax(dim=0)
        )
        
        self.predictor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        self.dropout = dropout
    
    def forward(self, pair_features):
        # pair_features: [batch_size, feature_dim]
        # 使用注意力机制加权特征
        attention_weights = self.attention(pair_features)
        weighted_features = attention_weights * pair_features
        prob = self.predictor(weighted_features)
        return prob.squeeze(-1)

if __name__=="__main__":
    dynamic_data=Data()
    static_hidden_dim=128
    dynamic_hidden_dim=64
    model = BiGRUImputationWithGAT(dynamic_data, static_hidden_dim, dynamic_hidden_dim, 
                 num_gat_layers=2, num_rnn_layers=3, dropout=0.3, 
                 time_steps=list(range(2013, 2026)), device=None, heads=2)
    # rnn层数和之前是一样的，内部也是Bi-GRU
    # gat层数跟之前的gcn层数一样的