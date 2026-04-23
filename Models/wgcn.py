import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
from typing import List, Dict, Optional, Tuple

class SocialTemporalGCN(nn.Module):
    """
    面向社会网络的时序图神经网络模型
    结合时序嵌入和非时序嵌入进行动态网络连边预测
    """
    
    def __init__(self, 
                 num_nodes: int,
                 num_timesteps: int,
                 node_attr_dim: int = 256,
                 emb_dim: int = 100,
                 temperature: float = 0.1,
                 static_ratio: float = 0.8,
                 device: str = "cuda:0",
                 random_seed: int = 1024,
                 use_year_as_var=False,
                 available_years=[]):
        """
        初始化模型
        
        Args:
            num_nodes: 节点数量
            num_timesteps: 时间步数量
            node_attr_dim: 节点属性维度
            emb_dim: 嵌入维度
            temperature: 对比学习温度参数
            static_ratio: 静态嵌入权重比例
            device: 设备
            random_seed: 随机种子
        """
        super(SocialTemporalGCN, self).__init__()
        
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        print(f"SocialTemporalGCN is using device: {self.device}")
        torch.manual_seed(random_seed)
        
        self.num_nodes = num_nodes
        self.num_timesteps = num_timesteps
        self.emb_dim = emb_dim
        self.temperature = temperature
        self.static_ratio = torch.tensor([static_ratio]).to(self.device)
        self.use_year_as_var=use_year_as_var
        self.available_years=available_years
        
        # 节点属性处理层 - 将256维属性映射到目标维度
        self.node_attr_projection = nn.Linear(node_attr_dim, emb_dim)
        
        # 全局静态节点嵌入 (不随时间变化)
        self.global_node_embedding = nn.Embedding(num_nodes, emb_dim)
        
        # 时序节点嵌入 (每个时间步都有不同的嵌入)
        self.temporal_node_embedding = nn.Embedding(num_nodes * num_timesteps, emb_dim)
        
        # 图卷积层
        self.static_gcn1 = GCNConv(emb_dim, emb_dim)
        self.static_gcn2 = GCNConv(emb_dim, emb_dim)
        
        self.temporal_gcn1 = GCNConv(emb_dim, emb_dim)
        self.temporal_gcn2 = GCNConv(emb_dim, emb_dim)
        
        # 边预测头 - 添加非线性变换
        self.edge_predictor = nn.Sequential(
            nn.Linear(emb_dim * 2, emb_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(emb_dim, 1)
        )
        
        self.to(self.device)
        self._init_weights()
        
    def _init_weights(self):
        """初始化模型权重"""
        nn.init.xavier_normal_(self.global_node_embedding.weight.data)
        nn.init.xavier_normal_(self.temporal_node_embedding.weight.data)
        nn.init.xavier_normal_(self.node_attr_projection.weight.data)
        
    def get_temporal_node_ids(self, node_ids: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        """
        获取时序节点ID: 1, 2, 3, 4...
        形式类似于A_2013, A_2014...A_2025, B_2013...
        
        Args:
            node_ids: 原始节点ID [batch_size]
            timesteps: 时间步 [batch_size]
            
        Returns:
            时序节点ID [batch_size]
        """
        return node_ids * self.num_timesteps + timesteps
    
    def forward_static_graph(self, 
            static_graph: Data, 
            node_ids: torch.Tensor,
            node_attributes: torch.Tensor) -> torch.Tensor:
        """
        静态图前向传播 - 学习节点全局结构特征
        
        Args:
            static_graph: 静态图数据
            node_ids: 目标节点ID
            node_attributes: 节点属性
            
        Returns:
            节点嵌入 [batch_size, emb_dim]
        """
        
        # 获取静态节点嵌入（所有节点的static_graph.node_id包含该batch的输入node_ids）
        static_emb = self.global_node_embedding(static_graph.node_id)
        
        # 结合节点属性
        attr_emb = self.node_attr_projection(node_attributes)
        static_emb = static_emb + attr_emb[static_graph.node_id]  # 相加比连接更节省参数，且实验表明效果相当
        
        # 两层GCN传播
        x = F.relu(self.static_gcn1(static_emb, static_graph.edge_index))
        x = F.dropout(x, p=0.3, training=self.training)
        static_emb = self.static_gcn2(x, static_graph.edge_index) + static_emb
        
        return static_emb[node_ids]
    
    def forward_temporal_graph(self,
            temporal_graph: Data,
            node_ids: torch.Tensor,
            timesteps: torch.Tensor,
            node_attributes: torch.Tensor) -> torch.Tensor:
        """
        时序图前向传播 - 学习节点时序演化特征
        
        Args:
            temporal_graph: 时序图数据
            node_ids: 目标节点ID
            timesteps: 时间步
            node_attributes: 节点属性
            
        Returns:
            节点嵌入 [batch_size, emb_dim]
        """
        # 获取时序节点ID
        temp_node_ids = self.get_temporal_node_ids(temporal_graph.node_id, temporal_graph.timestep)
        
        # 获取时序节点嵌入
        temporal_emb = self.temporal_node_embedding(temp_node_ids)
        
        # 结合节点属性
        attr_emb = self.node_attr_projection(node_attributes)
        temporal_emb = temporal_emb + attr_emb[temporal_graph.node_id]
        
        # 两层GCN传播
        x = F.relu(self.temporal_gcn1(temporal_emb, temporal_graph.edge_index))
        x = F.dropout(x, p=0.3, training=self.training)
        temporal_emb = self.temporal_gcn2(x, temporal_graph.edge_index) + temporal_emb
        
        # 获取目标节点的嵌入 - 修复索引问题
        target_temp_ids = self.get_temporal_node_ids(node_ids, timesteps)
        
        # 使用更安全的方法查找索引
        target_node_indices = []
        for target_id in target_temp_ids:
            matches = (temp_node_ids == target_id).nonzero(as_tuple=True)[0]
            if len(matches) > 0:
                target_node_indices.append(matches[0])
            else:
                # 如果找不到，使用最近的节点（这里简化处理，实际应该避免）
                target_node_indices.append(0)
        
        target_node_indices = torch.tensor(target_node_indices, device=self.device)
        return temporal_emb[target_node_indices]
    
    def forward(self,
            static_graph: Data,
            temporal_graph: Data,
            source_nodes: torch.Tensor,
            target_nodes: torch.Tensor,
            timesteps: torch.Tensor,
            node_attributes: torch.Tensor) -> torch.Tensor:
        """
        模型前向传播
        
        Args:
            static_graph: 静态图
            temporal_graph: 时序图
            source_nodes: 源节点 [batch_size]
            target_nodes: 目标节点 [batch_size] 
            timesteps: 时间步(0,1,2...) [batch_size]
            node_attributes: 节点属性 [num_nodes, attr_dim]
            
        Returns:
            连边预测得分 [batch_size]
        """
        batch_size = len(source_nodes)
        
        # 获取静态嵌入
        source_static_emb = self.forward_static_graph(static_graph, source_nodes, node_attributes)
        target_static_emb = self.forward_static_graph(static_graph, target_nodes, node_attributes)
        
        # 获取时序嵌入
        source_temp_emb = self.forward_temporal_graph(temporal_graph, source_nodes, timesteps, node_attributes)
        target_temp_emb = self.forward_temporal_graph(temporal_graph, target_nodes, timesteps, node_attributes)
        
        # 融合静态和时序嵌入
        source_emb = source_static_emb * self.static_ratio + source_temp_emb * (1 - self.static_ratio)
        target_emb = target_static_emb * self.static_ratio + target_temp_emb * (1 - self.static_ratio)
        
        # 引入时间变量
        if self.use_year_as_var:
            time_car=timesteps/max(self.available_years)
            pair_emb = torch.cat([source_emb, target_emb, time_car], dim=1)
        else:  
            pair_emb = torch.cat([source_emb, target_emb], dim=1)
            
        # 改进的边预测 - 使用MLP而不是简单的点积
        edge_scores = self.edge_predictor(pair_emb).squeeze(-1)
        
        return edge_scores
    
    def forward_ssl(self,
            temporal_graph: Data,
            node_ids: torch.Tensor,
            timesteps: torch.Tensor,
            node_attributes: torch.Tensor,
            num_negatives: int = 500) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        自监督学习前向传播 - 用于对比学习
        
        Args:
            temporal_graph: 时序图
            node_ids: 节点ID
            timesteps: 时间步
            node_attributes: 节点属性
            num_negatives: 负样本数量
            
        Returns:
            对比学习损失
        """
        batch_size = len(node_ids)
        
        # 获取正样本嵌入
        pos_emb = self.forward_temporal_graph(temporal_graph, node_ids, timesteps, node_attributes)
        
        # 生成负样本
        neg_nodes = torch.randint(0, self.num_nodes, (batch_size, num_negatives), device=self.device)
        neg_timesteps = torch.randint(0, self.num_timesteps, (batch_size, num_negatives), device=self.device)
        
        # 获取负样本嵌入
        neg_emb = []
        for i in range(num_negatives):
            neg_emb_i = self.forward_temporal_graph(temporal_graph, 
                neg_nodes[:, i], 
                neg_timesteps[:, i], 
                node_attributes)
            neg_emb.append(neg_emb_i)
        neg_emb = torch.stack(neg_emb, dim=1)  # [batch_size, num_negatives, emb_dim]
        
        # 计算对比学习相似度
        pos_sim = F.cosine_similarity(pos_emb.unsqueeze(1), pos_emb.unsqueeze(0), dim=2)
        pos_sim = pos_sim / self.temperature
        
        neg_sim = torch.bmm(neg_emb, pos_emb.unsqueeze(2)).squeeze(2) / self.temperature
        
        return pos_sim, neg_sim