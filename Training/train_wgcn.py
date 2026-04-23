import torch
from torch.utils.data import DataLoader
import random
from typing import List, Tuple, Dict, Optional
import torch.nn as nn
import torch.nn.functional as F
# from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
from tqdm import tqdm
from sklearn.metrics import precision_score, recall_score, accuracy_score, f1_score
import time
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from Models.wgcn import SocialTemporalGCN
from Data.company_dataset_wgcn import CompanySupplyDataset, create_datasets

class DynamicSocialNetworkProcessor:
    """
    动态社会网络数据处理器，兼容CompanySupplyDataset的动态负例功能
    """
    
    def __init__(self, company_dataset: CompanySupplyDataset, window_size: int = 3, device: Optional[str] = None):
        """
        初始化数据处理器
        
        Args:
            company_dataset: CompanySupplyDataset实例
            window_size: 时间窗口大小
            device: 目标设备
        """
        self.dataset = company_dataset
        self.device = torch.device(device if device else ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.window_size = window_size
        
        # 从company_dataset获取必要信息
        self.company_embeddings = company_dataset.company_embeddings
        self.available_years = company_dataset.available_years
        self.company_ids = company_dataset.company_ids
        self.num_companies = len(self.company_ids)
        self.num_years = len(self.available_years)
        
        # 创建节点ID映射
        self.node_id_map = {company_id: idx for idx, company_id in enumerate(self.company_ids)}
        self.reverse_node_id_map = {idx: company_id for idx, company_id in enumerate(self.company_ids)}
        
        # 准备节点属性
        self.node_attributes = self._prepare_node_attributes().to(self.device)
        
    def _prepare_node_attributes(self) -> torch.Tensor:
        """准备节点属性矩阵"""
        attributes = []
        for company_id in self.company_ids:
            emb = self.company_embeddings[company_id]
            if isinstance(emb, np.ndarray):
                emb = torch.tensor(emb, dtype=torch.float)
            attributes.append(emb)
        return torch.stack(attributes)  # [num_nodes, attr_dim]
    
    def to(self, device):
        """移动处理器内部数据到指定设备"""
        self.device = torch.device(device)
        self.node_attributes = self.node_attributes.to(self.device)
        return self
    
    def prepare_static_graph(self, edges: List[Tuple]) -> Data:
        """准备静态图数据"""
        edge_index = []
        for source_id, target_id, year in edges:
            if source_id in self.node_id_map and target_id in self.node_id_map:
                src_idx = self.node_id_map[source_id]
                tgt_idx = self.node_id_map[target_id]
                edge_index.append([src_idx, tgt_idx])

        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous() if edge_index else torch.empty((2, 0), dtype=torch.long)
        node_ids = torch.arange(self.num_companies, dtype=torch.long)

        static_graph = Data(
            edge_index=edge_index,
            node_id=node_ids,
            num_nodes=self.num_companies
        ).to(self.device)

        return static_graph
    
    def prepare_temporal_graph_with_window(self, edges: List[Tuple], target_year: int) -> Data:
        """
        准备带时间窗口的时序图数据
        """
        min_year = min(self.available_years)
        max_year = max(self.available_years)

        # 计算窗口半径（改为向两侧取）
        if self.window_size % 2 == 1:
            # 奇数：完全对称
            half = self.window_size // 2
            start_year = target_year - half
            end_year = target_year + half
        else:
            # 偶数：向左偏（早一年）
            left_half = self.window_size // 2
            right_half = left_half - 1
            start_year = target_year - left_half
            end_year = target_year + right_half

        # 确保不超出可用年份范围
        start_year = max(min_year, start_year)
        end_year = min(max_year, end_year)
        
        # 收集时间窗口内的所有边
        temporal_edges = []
        for src, tgt, year in edges:
            if start_year <= year <= end_year:
                if src in self.node_id_map and tgt in self.node_id_map:
                    src_idx = self.node_id_map[src]
                    tgt_idx = self.node_id_map[tgt]
                    temporal_edges.append([src_idx, tgt_idx])

        edge_index = torch.tensor(temporal_edges, dtype=torch.long).t().contiguous() if temporal_edges else torch.empty((2, 0), dtype=torch.long)
        node_ids = torch.arange(self.num_companies, dtype=torch.long)
        
        # 所有节点都使用目标年份的时间步
        timesteps = torch.full((self.num_companies,), target_year - min_year, dtype=torch.long)

        temporal_graph = Data(
            edge_index=edge_index,
            node_id=node_ids,
            timestep=timesteps,
            num_nodes=self.num_companies
        ).to(self.device)

        return temporal_graph
    
    def get_node_attributes(self) -> torch.Tensor:
        """获取所有节点属性"""
        return self.node_attributes
    
    def convert_to_model_input(self, batch_data: Tuple) -> Dict:
        """
        将CompanySupplyDataset的batch数据转换为模型输入格式
        
        Args:
            batch_data: (features, labels, source_id, target_id, year) 来自CompanySupplyDataset
            
        Returns:
            模型输入字典
        """
        features, labels, source_ids, target_ids, years = batch_data
        batch_size = len(features)
        
        # 直接使用提供的source_id和target_id，但需要经过self.node_id_map映射
        source_nodes = torch.tensor([self.node_id_map[id.item()] for id in source_ids], 
                                device=self.device)
        target_nodes = torch.tensor([self.node_id_map[id.item()] for id in target_ids], 
                                device=self.device)
        
        # 将年份转换为时间步索引
        min_year = min(self.available_years)
        timesteps = (years - min_year).to(self.device)
        
        return {
            'source_nodes': source_nodes,
            'target_nodes': target_nodes,
            'timesteps': timesteps,
            'labels': labels.to(self.device)
        }
    
    def _find_closest_node(self, embedding: torch.Tensor) -> int:
        """通过嵌入相似度找到最接近的节点ID"""
        min_distance = float('inf')
        closest_id = 0
        
        for node_id, node_emb in self.company_embeddings.items():
            if isinstance(node_emb, np.ndarray):
                node_emb = torch.tensor(node_emb, dtype=torch.float)
            distance = F.mse_loss(embedding, node_emb.to(embedding.device), reduction='sum')
            if distance < min_distance:
                min_distance = distance
                closest_id = node_id
        
        return self.node_id_map[closest_id]

def contrastive_loss(pos_sim: torch.Tensor, neg_sim: torch.Tensor) -> torch.Tensor:
    """对比学习损失函数"""
    batch_size = pos_sim.size(0)
    
    # 正样本损失
    pos_loss = -torch.log(torch.exp(torch.diag(pos_sim)) / 
                         (torch.exp(torch.diag(pos_sim)) + torch.exp(neg_sim).sum(dim=1)))
    
    # 负样本损失
    neg_loss = -torch.log(torch.exp(neg_sim) / 
                         (torch.exp(torch.diag(pos_sim).unsqueeze(1)) + torch.exp(neg_sim).sum(dim=1, keepdim=True)))
    
    total_loss = pos_loss.mean() + neg_loss.mean()
    return total_loss


def edge_prediction_loss(pos_scores: torch.Tensor, 
                        neg_scores: torch.Tensor, 
                        margin: float = 1.0) -> torch.Tensor:
    """连边预测损失函数 (基于间隔损失)"""
    loss = F.relu(neg_scores - pos_scores + margin)
    return loss.mean()

def calculate_metrics(pos_scores: torch.Tensor, neg_scores: torch.Tensor, threshold: float = 0.0) -> Dict:
    """
    计算分类指标
    
    Args:
        pos_scores: 正样本得分
        neg_scores: 负样本得分
        threshold: 分类阈值
        
    Returns:
        指标字典
    """
    # 合并正负样本
    all_scores = torch.cat([pos_scores, neg_scores])
    all_labels = torch.cat([torch.ones_like(pos_scores), torch.zeros_like(neg_scores)])
    
    # 预测标签
    pred_labels = (all_scores > threshold).float()
    true_labels = all_labels
    
    # 转换为numpy计算指标
    pred_np = pred_labels.cpu().numpy()
    true_np = true_labels.cpu().numpy()
    
    # 计算指标
    accuracy = accuracy_score(true_np, pred_np)
    precision = precision_score(true_np, pred_np, zero_division=0)
    recall = recall_score(true_np, pred_np, zero_division=0)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall
    }

# 修改 main_with_dynamic_negatives 函数
def main_with_dynamic_negatives():
    """使用动态负例的主函数示例"""
    import logging
    logging.getLogger("neo4j").setLevel(logging.ERROR)
    logging.getLogger("urllib3").setLevel(logging.ERROR)

    # 修改：使用新的create_datasets函数创建数据集
    # 这会返回完整数据集、训练集和测试集，并在训练集内部进行过采样
    full_dataset, train_dataset, val_dataset = create_datasets(
        negative_ratio=1,  # 1:1的正负例比例
        embedding_name="company_embedding",
        train_ratio=0.8  # 训练集比例
    )
    
    # 注意：现在train_dataset和val_dataset已经是CompanySupplyDataset的实例
    # 不需要再进行random_split
    
    print(f"完整数据集大小: {len(full_dataset)}")
    print(f"训练集大小: {len(train_dataset)}") 
    print(f"验证集大小: {len(val_dataset)}")
    
    # 创建动态数据处理器 - 使用完整数据集来初始化（为什么？因为后面构建static_graph的时候是）
    data_processor = DynamicSocialNetworkProcessor(full_dataset)
    
    # 创建模型
    model = SocialTemporalGCN(
        num_nodes=len(full_dataset.company_embeddings),
        num_timesteps=len(full_dataset.available_years),
        node_attr_dim=128,  # 根据实际嵌入维度调整
        emb_dim=64,
        static_ratio=0.7,
        device="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    
    # 训练模型（使用动态负例）
    trained_model = train_model_with_dynamic_negatives(
        model=model,
        data_processor=data_processor,
        train_subset=train_dataset,             # 直接使用训练集
        val_subset=val_dataset,                 # 直接使用验证集
        num_epochs=5,
        batch_size=128,
        ssl_weight=0.3
    )


# 修改 extract_positive_samples_from_dataset 函数，确保它能正确处理新的数据集结构
def extract_positive_samples_from_dataset(dataset, batch_size: int = 1024) -> List[Tuple]:
    """
    从数据子集中提取正样本（去重）
    
    Args:
        dataset: CompanySupplyDataset实例或子集
        batch_size: 批量处理大小，避免内存溢出
        
    Returns:
        去重后的正样本列表
    """
    positive_samples = set()  # 使用set自动去重
    
    # 创建DataLoader来批量处理数据集
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    print("正在提取正样本...")
    for batch_data in tqdm(dataloader):
        # 解包数据，现在包含5个元素
        features, labels, source_ids, target_ids, years = batch_data
        
        # 找出正样本（label == 1.0）
        positive_mask = (labels == 1.0)
        
        # 提取正样本的三元组
        batch_positive_samples = [
            (source_ids[i].item(), target_ids[i].item(), years[i].item())
            for i in range(len(labels)) if positive_mask[i]
        ]
        
        # 添加到集合中（自动去重）
        positive_samples.update(batch_positive_samples)
    
    positive_samples_list = list(positive_samples)
    print(f"提取到 {len(positive_samples_list)} 个唯一正样本")
    
    return positive_samples_list

# 在 train_model_with_dynamic_negatives 函数中，可能需要添加一些调试信息
def train_model_with_dynamic_negatives(
    model: SocialTemporalGCN,
    data_processor: DynamicSocialNetworkProcessor,
    train_subset,
    val_subset,
    num_epochs: int = 50,
    batch_size: int = 128,
    learning_rate: float = 0.001,
    ssl_weight: float = 0.2,
    save_dir: str = 'best_social_temporal_model.pth'):
    """
    使用动态负例训练模型
    """
    
    # 创建TensorBoard写入器
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    writer = SummaryWriter(f'runs/social_temporal_gcn_dynamic_{timestamp}')
    
    print("准备训练数据...")
    
    # 创建DataLoader，使用动态负例
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)
    
    node_attributes = data_processor.get_node_attributes()
    
    # 从训练子集中提取正样本（去重）
    print("从训练集中提取正样本构建图结构...")
    train_positive_edges = extract_positive_samples_from_dataset(train_subset)
    print(f"训练集正样本数量（去重后）: {len(train_positive_edges)}")
    
    # 调试信息：查看训练集和验证集的样本分布
    print("检查训练集和验证集的标签分布:")
    train_labels = []
    for batch_data in train_loader:
        features, labels, source_ids, target_ids, years = batch_data
        train_labels.extend(labels.cpu().numpy())
    
    val_labels = []
    for batch_data in val_loader:
        features, labels, source_ids, target_ids, years = batch_data
        val_labels.extend(labels.cpu().numpy())
    
    print(f"训练集 - 正样本: {np.sum(train_labels)}, 负样本: {len(train_labels) - np.sum(train_labels)}")
    print(f"验证集 - 正样本: {np.sum(val_labels)}, 负样本: {len(val_labels) - np.sum(val_labels)}")
    
    # 准备静态图（使用训练集正样本，去重后）
    static_graph = data_processor.prepare_static_graph(train_positive_edges)
    
    # 为每个年份创建带时间窗口的时序图（使用训练集正样本）
    temporal_graphs = {}
    for year in data_processor.available_years:
        temporal_graphs[year] = data_processor.prepare_temporal_graph_with_window(
            train_positive_edges, year
        )
        print(f"年份 {year} 的时序图包含 {temporal_graphs[year].edge_index.shape[1]} 条边")
    
    # 优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.BCEWithLogitsLoss()  # 使用二元交叉熵损失
    
    # 训练循环
    best_val_loss = float('inf')
    patience = 10
    patience_counter = 0
    
    print("开始训练...")
    global_step = 0
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        total_batches = 0
        
        # 训练阶段
        for batch_idx, batch_data in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")):
            global_step += 1
            
            # 转换数据格式
            batch_dict = data_processor.convert_to_model_input(batch_data)
            source_nodes = batch_dict['source_nodes']
            target_nodes = batch_dict['target_nodes']
            timesteps = batch_dict['timesteps']
            labels = batch_dict['labels']
            
            # 调试：检查当前batch的正负样本比例
            pos_ratio = labels.sum().item() / len(labels)
            if batch_idx % 50 == 0:
                print(f"Batch {batch_idx}: 正样本比例 = {pos_ratio:.3f}")
            
            batch_size = len(source_nodes)
            
            # 按年份分组处理（因为不同年份可能需要不同的时序图）
            batch_scores = []
            for i in range(batch_size):
                # 获取当前样本的实际年份
                year_offset = timesteps[i].item()
                current_year = data_processor.available_years[year_offset]
                
                # 使用对应年份的时间窗口图
                temporal_graph = temporal_graphs[current_year]
                
                # 计算单个样本的得分
                single_src = source_nodes[i].unsqueeze(0)
                single_tgt = target_nodes[i].unsqueeze(0)
                single_timestep = timesteps[i].unsqueeze(0)
                
                score = model(static_graph, temporal_graph, single_src, single_tgt, single_timestep, node_attributes)
                batch_scores.append(score)
            
            scores = torch.cat(batch_scores)
            
            # 计算损失
            edge_loss = criterion(scores, labels)
            ssl_loss=torch.Tensor([0])
            
            # 自监督学习损失（可选）
            if ssl_weight > 0 and batch_size > 1:
                # 随机选择一个年份的图进行SSL
                random_year = random.choice(data_processor.available_years)
                temporal_graph = temporal_graphs[random_year]
                
                ssl_nodes = torch.randint(0, data_processor.num_companies, (min(batch_size, 32),), device=model.device)
                ssl_timesteps = torch.full((len(ssl_nodes),), random_year - min(data_processor.available_years), 
                                         dtype=torch.long, device=model.device)
                
                pos_sim, neg_sim = model.forward_ssl(temporal_graph, ssl_nodes, ssl_timesteps, node_attributes)
                ssl_loss = contrastive_loss(pos_sim, neg_sim)
                loss = (1-ssl_weight) * edge_loss + ssl_weight * ssl_loss
            
            else:
                loss = edge_loss
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # 计算指标
            preds = (torch.sigmoid(scores) > 0.5).float()
            accuracy = (preds == labels).float().mean()

            # 计算Precision和Recall
            preds_np = preds.cpu().numpy()
            labels_np = labels.cpu().numpy()

            # 处理只有单一类别的情况
            if len(np.unique(labels_np)) == 1:
                precision = 1.0 if np.all(preds_np == labels_np) else 0.0
                recall = 1.0 if np.all(preds_np == labels_np) else 0.0
                f1 = 1.0 if np.all(preds_np == labels_np) else 0.0
            else:
                precision = precision_score(labels_np, preds_np, zero_division=0)
                recall = recall_score(labels_np, preds_np, zero_division=0)
                f1 = f1_score(labels_np, preds_np, zero_division=0)

            # 记录到TensorBoard
            writer.add_scalar('Train/Loss', loss.item(), global_step)
            writer.add_scalar('Train/Accuracy', accuracy.item(), global_step)
            writer.add_scalar('Train/Edge_Loss', edge_loss.item(), global_step)
            writer.add_scalar('Train/SSL_Loss', ssl_loss.item(), global_step)
            writer.add_scalar('Train/Precision', precision, global_step)
            writer.add_scalar('Train/Recall', recall, global_step)
            writer.add_scalar('Train/F1', f1, global_step)
            
            total_loss += loss.item()
            total_batches += 1
            
            # 打印每个batch的指标
            if batch_idx % 50 == 0:
                print(f"Epoch {epoch+1}, Batch {batch_idx}: "
                      f"Loss = {loss.item():.4f}, "
                      f"Accuracy = {accuracy.item():.4f}, "
                      f"Precision = {precision:.4f}, Recall = {recall:.4f}")
        
        # 计算epoch平均损失
        avg_train_loss = total_loss / total_batches if total_batches > 0 else 0
        writer.add_scalar('Train/Epoch_Loss', avg_train_loss, epoch)
        
        # 验证阶段
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        val_batches = 0
        val_preds = []
        val_labels = []
        
        with torch.no_grad():
            for batch_data in val_loader:
                # 解包验证数据
                features, labels, source_ids, target_ids, years = batch_data
                batch_size = len(features)
                
                # 转换数据格式
                source_nodes = torch.tensor([data_processor.node_id_map[id.item()] for id in source_ids], 
                                        device=model.device)
                target_nodes = torch.tensor([data_processor.node_id_map[id.item()] for id in target_ids], 
                                        device=model.device)
                timesteps = (years - min(data_processor.available_years)).to(model.device)
                
                # 按样本处理验证集
                batch_scores = []
                for i in range(batch_size):
                    current_year = years[i].item()
                    temporal_graph = temporal_graphs[current_year]
                    
                    single_src = source_nodes[i].unsqueeze(0)
                    single_tgt = target_nodes[i].unsqueeze(0)
                    single_timestep = timesteps[i].unsqueeze(0)
                    
                    score = model(static_graph, temporal_graph, single_src, single_tgt, single_timestep, node_attributes)
                    batch_scores.append(score)
                
                scores = torch.cat(batch_scores)
                
                # 计算验证损失和准确率
                batch_loss = criterion(scores, labels.to(model.device))
                preds = (torch.sigmoid(scores) > 0.5).float()
                batch_correct = (preds == labels.to(model.device)).float().sum()
                
                # 累积验证集的预测和标签
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())
                
                val_loss += batch_loss.item()
                val_correct += batch_correct.item()
                val_total += batch_size
                val_batches += 1
        
        # 计算验证集的Precision和Recall
        val_preds = np.array(val_preds)
        val_labels = np.array(val_labels)
        
        if len(np.unique(val_labels)) == 1:
            val_precision = 1.0 if np.all(val_preds == val_labels) else 0.0
            val_recall = 1.0 if np.all(val_preds == val_labels) else 0.0
            val_f1 = 1.0 if np.all(val_preds == val_labels) else 0.0
        else:
            val_precision = precision_score(val_labels, val_preds, zero_division=0)
            val_recall = recall_score(val_labels, val_preds, zero_division=0)
            val_f1 = f1_score(val_labels, val_preds, zero_division=0)
        
        avg_val_loss = val_loss / val_batches if val_batches > 0 else 0
        avg_val_accuracy = val_correct / val_total if val_total > 0 else 0
        
        # 记录验证指标到TensorBoard
        writer.add_scalar('Val/Loss', avg_val_loss, epoch)
        writer.add_scalar('Val/Accuracy', avg_val_accuracy, epoch)
        writer.add_scalar('Val/Precision', val_precision, epoch)
        writer.add_scalar('Val/Recall', val_recall, epoch)
        writer.add_scalar('Val/F1', val_f1, epoch)
        
        # 打印验证集的Precision和Recall
        print(f"Epoch {epoch+1} 验证集指标: "
            f"Loss = {avg_val_loss:.4f}, "
            f"Accuracy = {avg_val_accuracy:.4f}, "
            f"Precision = {val_precision:.4f}, "
            f"Recall = {val_recall:.4f}, "
            f"F1 = {val_f1:.4f}")
        
        # 早停
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                'epoch': epoch,
                'test_precision': val_precision,
                'test_recall': val_recall,
                }, save_dir)
            print(f"保存最佳模型，验证损失: {avg_val_loss:.4f}")
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print("早停触发!")
            break
    
    # 关闭TensorBoard写入器
    writer.close()
    print(f"TensorBoard日志保存在: runs/social_temporal_gcn_dynamic_{timestamp}")
    print("训练完成!")
    return model

if __name__ == "__main__":
    main_with_dynamic_negatives()