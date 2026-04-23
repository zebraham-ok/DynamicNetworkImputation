import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data, Batch
from torch_geometric.utils import to_networkx, k_hop_subgraph
import networkx as nx
from collections import deque

class BatchSubgraphExtractor:
    """批量提取子图"""
    def __init__(self, k_hop=2, batch_size=32, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.k_hop = k_hop
        self.batch_size = batch_size
        self.device=device
        
    def batch_extract_subgraphs(self, data, link_indices, current_times):
        """
        批量提取子图
        Args:
            data: 全图数据
            link_indices: [batch_size, 2] 链接节点索引
            current_times: [batch_size] 当前时间
        """
        batch_subgraphs = []
        
        # 因为一次推理只能使用一个图，所以干脆将一个batch中涉及到的所有节点合并为一个子图提取出来（假设这些子图之间是相互不影响的），这是为了加速计算
        
        for i in range(0, len(link_indices), self.batch_size):
            batch_links = link_indices[i:i+self.batch_size]
            batch_times = current_times[i:i+self.batch_size]
            
            batch_data = self._extract_batch_subgraphs(data, batch_links, batch_times)
            batch_subgraphs.append(batch_data)
            
        return batch_subgraphs
    
    def _extract_batch_subgraphs(self, data, batch_links, batch_times):
        """提取单个batch的子图"""
        subgraph_list = []
        
        for (a_idx, b_idx), current_time in zip(batch_links, batch_times):
            subgraph_data = self._extract_single_subgraph(data, a_idx, b_idx, current_time)
            # 转换为PyG Data对象便于批量处理
            pyg_data = Data(
                x=subgraph_data['x'],
                edge_index=subgraph_data['edge_index'],
                edge_attr=subgraph_data['temporal_weights'].unsqueeze(1),
                node_labels=subgraph_data['node_labels'],
                a_mapping=torch.tensor([subgraph_data['a_mapping']]),
                b_mapping=torch.tensor([subgraph_data['b_mapping']]),
                num_nodes=subgraph_data['x'].size(0)
            ).to(self.device)
            subgraph_list.append(pyg_data)
        
        # 使用PyG的Batch来合并子图
        batch = Batch.from_data_list(subgraph_list)
        return batch
    
    def _extract_single_subgraph(self, data, a_idx, b_idx, current_time):
        """
        提取包含节点A和B的k阶邻域子图，并进行节点标记
        """
        # 获取k-hop邻域节点
        subset, edge_index, mapping, edge_mask = k_hop_subgraph(
            [a_idx, b_idx], self.k_hop, data.edge_index, relabel_nodes=True, 
            num_nodes=data.num_nodes
        )
        
        # 获取子图中的节点特征
        subgraph_x = data.x[subset]
        
        # 获取子图中边的时间信息
        subgraph_edge_time = data.edge_time[edge_mask]
        
        # 计算时间权重
        time_diff = torch.abs(subgraph_edge_time - current_time)
        temporal_weights = 1.0 / (time_diff + 1.0)
        
        # 创建节点标签 - 基于到A和B的最短路径距离
        node_labels = self._create_node_labels(
            data, subset, a_idx, b_idx
        )
        
        subgraph_data = {
            'x': subgraph_x,
            'edge_index': edge_index,
            'edge_time': subgraph_edge_time,
            'temporal_weights': temporal_weights,
            'node_labels': node_labels,
            'a_mapping': mapping[0],  # A节点在新子图中的索引
            'b_mapping': mapping[1],  # B节点在新子图中的索引
            'original_nodes': subset  # 原始图中的节点索引
        }
        
        return subgraph_data
    
    def _create_node_labels(self, data, subset, a_idx, b_idx):
        """
        基于双源最短路径距离创建节点标签
        label(x) = (dist(x, a), dist(x, b))
        """
        # 将PyG图转换为NetworkX图以计算最短路径
        G = to_networkx(data, to_undirected=True)
        
        # 计算所有节点到a和b的最短路径距离
        labels = []
        for node in subset:
            node_idx = node.item()
            
            try:
                # 计算到源节点A的距离
                dist_to_a = nx.shortest_path_length(G, source=a_idx.item(), target=node_idx)
            except nx.NetworkXNoPath:
                dist_to_a = float('inf')
                
            try:
                # 计算到目标节点B的距离  
                dist_to_b = nx.shortest_path_length(G, source=b_idx.item(), target=node_idx)
            except nx.NetworkXNoPath:
                dist_to_b = float('inf')
            
            # 将距离对编码为单一标签
            # 使用一个简单的编码策略: label = dist_to_a * (max_possible_distance) + dist_to_b
            # 或者使用SEAL论文中的双半径标签(DRNL)
            label = self._encode_distance_pair(dist_to_a, dist_to_b)
            labels.append(label)
        
        return torch.tensor(labels, dtype=torch.long)

    def _encode_distance_pair(self, dist_a, dist_b):
        """
        将距离对(distance_to_a, distance_to_b)编码为单一整数标签
        使用SEAL论文中的双半径标签(DRNL)方案
        """
        if dist_a == float('inf') or dist_b == float('inf'):
            return 0  # 不可达节点标记为0
            
        # DRNL编码方案
        d1 = min(dist_a, dist_b)
        d2 = max(dist_a, dist_b)
        
        # 这个公式就是为了把(d1, d2)映射到单整数空间，没有什么特别的意义
        label = 1 + d1 + (d2 * (d2 + 1)) // 2
        
        # 限制标签范围以避免过大值
        max_label_value = self.k_hop*2+1  # 将最大值设置为k_hop不可达的长度
        return min(label, max_label_value)

    def _bfs_shortest_path(self, graph, start_node, target_nodes):
        """
        使用BFS计算从起始节点到目标节点的最短路径距离
        对于大型图更高效的实现
        """
        distances = {}
        visited = set()
        queue = deque([(start_node, 0)])
        
        while queue and len(distances) < len(target_nodes):
            current, dist = queue.popleft()
            if current in visited:
                continue
                
            visited.add(current)
            
            if current in target_nodes:
                distances[current] = dist
                
            for neighbor in graph.neighbors(current):
                if neighbor not in visited:
                    queue.append((neighbor, dist + 1))
                    
        return distances

class BatchDynamicGNNWithLabeling(nn.Module):
    """支持批量处理的动态GNN"""
    def __init__(self, in_channels, hidden_channels, out_channels, num_labels, time_weighed=False):
        super().__init__()
        self.label_embedding = nn.Embedding(num_labels, 8)
        self.conv1 = GCNConv(in_channels + 8, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)
        self.time_weighed=time_weighed  # 表示是否使用时间权重
        
    def forward(self, batch_data):
        # batch_data.x就是图自带的节点属性信息！所以其实这里是带了属性的
        label_emb = self.label_embedding(batch_data.node_labels)
        x_with_labels = torch.cat([batch_data.x, label_emb], dim=1)
        
        # 批量GNN处理（根据是否有time_weighed决定用不用连边权重）
        x = self.conv1(x_with_labels, batch_data.edge_index, 
                       edge_weight=batch_data.edge_attr.view(-1) if self.time_weighed else None).relu()
        x = self.conv2(x, batch_data.edge_index, 
                       edge_weight=batch_data.edge_attr.view(-1) if self.time_weighed else None)
        return x

class SEALWithTemporalWeighting(nn.Module):
    """批量处理的SEAL框架"""
    def __init__(self, num_features, hidden_dim, k_hop=2, batch_size=32, 
                 device='cuda' if torch.cuda.is_available() else 'cpu'):
        super().__init__()
        self.batch_size = batch_size
        self.subgraph_extractor = BatchSubgraphExtractor(k_hop=k_hop, batch_size=batch_size, device=device)
        
        self.dynamic_gnn = BatchDynamicGNNWithLabeling(
            num_features, hidden_dim, hidden_dim, k_hop*2+2, time_weighed=True
        ).to(device)
        self.static_gnn = BatchDynamicGNNWithLabeling(  # 复用，权重不同
            num_features, hidden_dim, hidden_dim, k_hop*2+2
        ).to(device)
        self.device=device
        
        # 改进的链接预测头
        self.link_predictor = nn.Sequential(
            nn.Linear(4 * hidden_dim + 1, 2 * hidden_dim),
            nn.BatchNorm1d(2 * hidden_dim),  # 使用LayerNorm替代BatchNorm1d
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        self.to(self.device)
        
    def forward(self, data, link_indices, current_times):
        """
        批量处理多个链接
        Args:
            link_indices: [batch_size, 2] 链接节点索引
            current_times: [batch_size] 当前时间
        """
        # 批量提取子图
        batch_subgraphs = self.subgraph_extractor.batch_extract_subgraphs(
            data, link_indices, current_times
        )
        
        all_predictions = []
        
        for batch_data in batch_subgraphs:
            # 批量GNN处理
            dynamic_embeddings = self.dynamic_gnn(batch_data)
            static_embeddings = self.static_gnn(batch_data)
            
            # 批量提取A和B节点的嵌入
            batch_size = batch_data.num_graphs
            a_embeddings = []
            b_embeddings = []
            
            # 根据batch划分提取对应节点的嵌入
            for i in range(batch_size):
                graph_mask = batch_data.batch == i
                node_indices = torch.where(graph_mask)[0]
                
                a_idx_in_subgraph = batch_data.a_mapping[i] + node_indices[0]
                b_idx_in_subgraph = batch_data.b_mapping[i] + node_indices[0]
                
                a_dynamic = dynamic_embeddings[a_idx_in_subgraph]
                b_dynamic = dynamic_embeddings[b_idx_in_subgraph]
                a_static = static_embeddings[a_idx_in_subgraph]
                b_static = static_embeddings[b_idx_in_subgraph]
                
                a_embeddings.append(torch.cat([a_static, a_dynamic]))
                b_embeddings.append(torch.cat([b_static, b_dynamic]))
            
            a_embeddings = torch.stack(a_embeddings)
            b_embeddings = torch.stack(b_embeddings)
            
            # 批量链接预测
            feature_vectors = torch.cat([
                a_embeddings, 
                b_embeddings, 
                current_times[:batch_size].unsqueeze(1)
            ], dim=1)
            
            batch_predictions = self.link_predictor(feature_vectors)
            all_predictions.append(batch_predictions.squeeze(-1))
        
        # print(all_predictions)
        return torch.cat(all_predictions)
        # if len(all_predictions)>1:
        #     return torch.cat(all_predictions)
        # else:
        #     return all_predictions[0]
