import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
from Data.neo4j_SPLC import Neo4jClient
from tqdm import tqdm
import logging
logging.getLogger("neo4j").setLevel(logging.ERROR)
logging.getLogger("urllib3").setLevel(logging.ERROR)

import torch
from torch.utils.data import Dataset, DataLoader
import random
from typing import List, Tuple, Dict
from torch_geometric.data import Data

class CompanySupplyDataset(Dataset):
    """
        修改后的数据集类，适配SEALWithTemporalWeighting模型
        如果使用toy_mode，仅包含256个样本，以便用于快速测试
    """
    
    def __init__(self, negative_ratio: int = 1, embedding_name="company_embedding", 
                 neg_dir="stopped_neg_sample.csv",
                 device='cuda' if torch.cuda.is_available() else 'cpu', 
                 toy_mode=False, sample_seed=None, neg_only=False,
                 positive_samples=None, predifined_neg_data=None):
        """
        修改：增加positive_samples和predifined_neg_data参数，用于从外部传入数据
        """
        self.embedding_name = embedding_name
        self.negative_ratio = negative_ratio
        self.neo4j_host = Neo4jClient()
        self.device=device
        self.toy_mode=toy_mode
        self.neg_only=neg_only  # 一旦为True，就代表该数据集只会返回生成的负例（不包含预定义负例，因为很可能和训练集重复）
        
        if isinstance(sample_seed, int):
            self.random=random.Random(sample_seed)
        else:
            self.random=random.Random(42)
        
        # 缓存公司信息
        self._cache_company_info()
        
        # 修改：如果从外部传入正样本，则使用传入的样本
        if positive_samples is not None:
            self.original_positive_samples = positive_samples
        else:
            self.original_positive_samples = self._get_positive_samples()
            
        # 修改：只在需要时构建年份分布和重采样
        if positive_samples is None:
            self._build_year_distribution()
            self.positive_samples = self._resample_positive_samples()
        else:
            # 如果是从外部传入的样本，直接使用
            self.positive_samples = self.original_positive_samples
        
        # 修改：如果从外部传入预定义负样本，则使用传入的样本
        if predifined_neg_data is not None:
            self.predifined_neg_data = predifined_neg_data
        else:
            self.predifined_neg_data = []
            if neg_dir:
                with open(neg_dir) as f:
                    s = f.read().strip()
                str_list = s.split("\n")
                self.predifined_neg_data = [tuple(int(j) for j in i.split(",")) for i in str_list[1:]]
                self.predifined_neg_data = [t for t in self.predifined_neg_data if t[0] in self.company_ids and t[1] in self.company_ids]
    
    def _cache_company_info(self):
        """缓存公司节点信息，避免重复查询"""
        result = self.neo4j_host.execute_query(f"""
            MATCH (c:Company)
            WHERE c.{self.embedding_name} IS NOT NULL
            RETURN id(c) as company_id, c.{self.embedding_name} as embedding, c.industry_1st as industry
        """)
        
        # 建立neo4j中的id与Pyg.Data中节点序号之间的关系
        self.node_mapping = {record["company_id"]:i for i, record in enumerate(result)}
        self.reverse_node_mapping = {v: k for k, v in self.node_mapping.items()}
        
        self.company_embeddings = {}
        self.company_ids = []
        self.industry2company = {}
        self.company2industry = {}
        
        for record in result:
            company_id = record["company_id"]
            embedding = record["embedding"]
            industry = record["industry"]
            if embedding is not None:
                self.company_embeddings[company_id] = embedding
                self.company_ids.append(company_id)
                
                self.company2industry[company_id] = industry
                if industry not in self.industry2company:
                    self.industry2company[industry] = [company_id]
                else:
                    self.industry2company[industry].append(company_id)
        
        # 获取所有年份
        result = self.neo4j_host.execute_query("""
            MATCH ()-[r:Supply]->()
            WHERE r.year IS NOT NULL
            RETURN DISTINCT r.year as year
            ORDER BY r.year
        """)
        self.available_years = [record["year"] for record in result]
    
    def _build_year_distribution(self):
        """构建年份分布信息，用于均匀采样，避免模型对于特定年份的偏见"""
        self.year_counts = {}
        for source_id, target_id, year in self.original_positive_samples:
            self.year_counts[year] = self.year_counts.get(year, 0) + 1
        
        # 这里之前使用的是max，但是这会导致样本泄露到测试集，尤其是样本数量少的年份
        self.target_samples_per_year = min(self.year_counts.values())
        self.year_weights = {}
        total_samples = len(self.original_positive_samples)
        
        for year, count in self.year_counts.items():
            self.year_weights[year] = total_samples / count
        
        total_weight = sum(self.year_weights.values())
        for year in self.year_weights:
            self.year_weights[year] /= total_weight
        
        self.weighted_years = []
        for year, weight in self.year_weights.items():
            self.weighted_years.extend([year] * int(weight * 1000))
    
    def _resample_positive_samples(self):
        """对正样本进行重采样，使每个年份的样本数均匀"""
        samples_by_year = {}
        for source_id, target_id, year in self.original_positive_samples:
            if year not in samples_by_year:
                samples_by_year[year] = []
            samples_by_year[year].append((source_id, target_id, year))
        
        resampled_samples = []
        for year, samples in samples_by_year.items():
            if len(samples) < self.target_samples_per_year:
                selected = self.random.choices(samples, k=self.target_samples_per_year)
            else:          # 这里使用了设置好的随机种子，确保每次内部采样是一致的
                selected = self.random.sample(samples, self.target_samples_per_year)
            resampled_samples.extend(selected)
        # 不过顺序就不保证了
        random.shuffle(resampled_samples)
        return resampled_samples
    
    def _generate_negative_sample(self, positive_triple: Tuple) -> Tuple:
        """为给定的正样本生成负样本，使用均匀年份采样"""
        source_id, target_id, year = positive_triple
        random_number = random.random()
        
        # 同行业内替换：行业间替换=1:1
        # 替换供应商：替换客户=2:1  
        # 时间替换（占10%）      
        
        # 策略1+
        if random_number < 0.2:
            category = self.company2industry.get(source_id)
            if category in self.industry2company:
                for _ in range(10):
                    new_target = random.choice(self.industry2company[category])
                    if new_target != target_id and not self._check_relation_exists(source_id, new_target, year):
                        return (source_id, new_target, year)
            # 失败则退回到策略1，年份不变
            new_target = random.choice(self.company_ids)
            while self._check_relation_exists(source_id, new_target, year):
                new_target = random.choice(self.company_ids)
            return (source_id, new_target, year)
        
        # 策略2+
        elif random_number < 0.5:
            category = self.company2industry.get(source_id)
            if category in self.industry2company:
                for _ in range(10):
                    new_source = random.choice(self.industry2company[category])
                    if new_source != source_id and not self._check_relation_exists(new_source, target_id, year):
                        return (new_source, target_id, year)
            # 失败则退回到策略2
            new_source = random.choice(self.company_ids)
            while self._check_relation_exists(new_source, target_id, year):
                new_source = random.choice(self.company_ids)
            return (new_source, target_id, year)
        
        # 策略1：随机替换目标公司
        elif random_number < 0.7:
            new_target = random.choice(self.company_ids)
            while self._check_relation_exists(source_id, new_target, year):
                new_target = random.choice(self.company_ids)
            return (source_id, new_target, year)
        
        # 策略2：随机替换源公司
        elif random_number < 1:
            new_source = random.choice(self.company_ids)
            while self._check_relation_exists(new_source, target_id, year):
                new_source = random.choice(self.company_ids)
            return (new_source, target_id, year)
        
        # 策略3：保持公司对不变，使用不同年份
        else:
            for _ in range(10):
                sampled_year = random.choice(self.weighted_years)
                if sampled_year != year and not self._check_relation_exists(source_id, target_id, sampled_year):
                    return (source_id, target_id, sampled_year)
            new_target = random.choice(self.company_ids)
            sampled_year = random.choice(self.weighted_years)
            while self._check_relation_exists(source_id, new_target, sampled_year):
                new_target = random.choice(self.company_ids)
            return (source_id, new_target, sampled_year)
    
    def _get_positive_samples(self, limit: int = None) -> List[Tuple]:
        """获取正样本并统计年份分布"""
        query = f"""
            MATCH (c1:InnerCompany)-[r:Supply]->(c2:InnerCompany)
            WHERE c1.{self.embedding_name} IS NOT NULL AND c2.{self.embedding_name} IS NOT NULL AND r.year IS NOT NULL
            RETURN id(c1) as source_id, id(c2) as target_id, r.year as year
        """
        if limit:
            query += f" LIMIT {limit}"
            
        result = self.neo4j_host.execute_query(query)
        samples = [(record["source_id"], record["target_id"], record["year"]) 
                  for record in result]
        
        return samples
    
    def _check_relation_exists(self, source_id: int, target_id: int, year: int):
        """检查关系是否存在"""
        result = self.neo4j_host.execute_query("""
            MATCH (c1)-[r:Supply]->(c2)
            WHERE id(c1) = $source_id AND id(c2) = $target_id AND r.year = $year
            RETURN r LIMIT 1
        """, parameters={"source_id": source_id, "target_id": target_id, "year": year})
        return len(result) > 0
    
    def __len__(self):
        """动态计算数据集大小"""
        
        assumed_len=len(self.positive_samples) * (1 + self.negative_ratio) + len(self.predifined_neg_data)
        if self.toy_mode and self.neg_only:
            if len(self.positive_samples)*self.negative_ratio>128:
                return 128
            else:
                return len(self.positive_samples)*self.negative_ratio
        elif self.neg_only:
            return len(self.positive_samples)*self.negative_ratio
        elif self.toy_mode and assumed_len>128:
            return 128
        else:
            return assumed_len 
    
    def __getitem__(self, idx):
        """获取训练样本，返回新模型所需的格式"""
        total_positive = len(self.positive_samples)
        
        if self.neg_only:
            # 动态生成的负样本
            positive_idx = (idx - total_positive) % total_positive
            source_id, target_id, year = self._generate_negative_sample(
                self.positive_samples[positive_idx]
            )
            label = 0.0
        else:
            if idx < total_positive:
                # 正样本
                source_id, target_id, year = self.positive_samples[idx]
                label = 1.0
            elif idx < total_positive * (1 + self.negative_ratio):
                # 动态生成的负样本
                positive_idx = (idx - total_positive) % total_positive
                source_id, target_id, year = self._generate_negative_sample(
                    self.positive_samples[positive_idx]
                )
                label = 0.0
            else:
                # 预定义的负样本
                negative_idx = idx - total_positive * (1 + self.negative_ratio)
                source_id, target_id, year = self.predifined_neg_data[negative_idx]
                label = 0.0
        
        # 转换为图中的节点索引（这个在训练集、测试集和全集中应该是统一的！应该被full_dataset传参出去
        source_idx = self.node_mapping[source_id]
        target_idx = self.node_mapping[target_id]
        
        # 返回新模型所需的格式
        link_indices = torch.tensor([source_idx, target_idx], dtype=torch.long).to(self.device)
        current_time = torch.tensor(year, dtype=torch.float).to(self.device)
        label = torch.tensor(label, dtype=torch.float).to(self.device)
        
        # 暂时不返回Embedding，但之后可能需要
        return link_indices, current_time, label

def build_static_graph(full_set:CompanySupplyDataset, edge_info_dataset: Dataset):
    """构建静态图数据对象，从full_set获取节点信息，从edge_info_dataset获取连边信息，二者可以是同一个，也可以不同"""
    
    reverse_node_mapping=full_set.reverse_node_mapping
    company_embeddings=full_set.company_embeddings
    # company_embeddings是以neo4j_index索引的，因此要通过reverse_node_mapping[i]进行逆转换
    node_features=[company_embeddings[reverse_node_mapping[i]] for i in range(len(reverse_node_mapping))]
    
    edge_indices=[]
    edge_times=[]
    for link_indices, current_time, label in tqdm(edge_info_dataset, desc="loading static graph"):
        if label:
            edge_indices.append(link_indices.tolist())
            edge_times.append(current_time.item())
    
    # 转换为PyG Data对象
    edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
    x = torch.tensor(node_features, dtype=torch.float)
    edge_time = torch.tensor(edge_times, dtype=torch.float)
    
    dynamic_data = Data(
        x=x,
        edge_index=edge_index,
        edge_time=edge_time,
        num_nodes=len(node_features)
    )
    
    return dynamic_data

def create_datasets(negative_ratio=1, embedding_name="company_embedding", 
                      neg_dir="stopped_neg_sample.csv", train_ratio=0.8, toy_mode=False, random_state=None):
    """修改：在训练集内部进行过采样，避免数据泄露"""
    
    # 1. 先创建完整的数据集，但不进行重采样
    full_dataset = CompanySupplyDataset(
        negative_ratio=0,  # 暂时不生成负样本
        embedding_name=embedding_name,
        neg_dir=neg_dir,
        toy_mode=toy_mode
    )
    
    # 2. 获取原始正样本并按年份分层划分
    from sklearn.model_selection import train_test_split
    import numpy as np
    
    # 提取年份信息用于分层抽样
    years = [sample[2] for sample in full_dataset.original_positive_samples]
    
    # 划分训练集和测试集的正样本
    train_pos_samples, test_pos_samples = train_test_split(
        full_dataset.original_positive_samples, 
        test_size=1-train_ratio, 
        random_state=random_state,
        stratify=years  # 按年份分层
    )
    
    # 3. 划分预定义的负样本
    if full_dataset.predifined_neg_data:
        train_neg_count = int(len(full_dataset.predifined_neg_data) * train_ratio)
        train_neg_samples = full_dataset.predifined_neg_data[:train_neg_count]
        test_neg_samples = full_dataset.predifined_neg_data[train_neg_count:]
    else:
        train_neg_samples = []
        test_neg_samples = []
    
    # 4. 在训练集内部进行过采样
    # 构建训练集的年份分布
    train_year_counts = {}
    for source_id, target_id, year in train_pos_samples:
        train_year_counts[year] = train_year_counts.get(year, 0) + 1
    
    # 计算每个年份的目标样本数（使用训练集中最大的样本数）
    train_target_samples_per_year = max(train_year_counts.values())
    
    # 对训练集进行重采样
    train_samples_by_year = {}
    for source_id, target_id, year in train_pos_samples:
        if year not in train_samples_by_year:
            train_samples_by_year[year] = []
        train_samples_by_year[year].append((source_id, target_id, year))
    
    resampled_train_pos_samples = []
    for year, samples in train_samples_by_year.items():
        if len(samples) < train_target_samples_per_year:
            # 对于样本数不足的年份，使用重复采样
            selected = random.choices(samples, k=train_target_samples_per_year)
        else:
            # 对于样本数足够的年份，随机采样
            selected = random.sample(samples, train_target_samples_per_year)
        resampled_train_pos_samples.extend(selected)
    
    random.shuffle(resampled_train_pos_samples)
    
    # 5. 创建训练集和测试集数据集
    train_dataset = CompanySupplyDataset(
        negative_ratio=negative_ratio,
        embedding_name=embedding_name,
        neg_dir=None,  # 不读取文件，使用传入的负样本
        toy_mode=toy_mode,
        positive_samples=resampled_train_pos_samples,
        predifined_neg_data=train_neg_samples
    )
    
    test_dataset = CompanySupplyDataset(
        negative_ratio=negative_ratio, 
        embedding_name=embedding_name,
        neg_dir=None,  # 不读取文件，使用传入的负样本
        toy_mode=toy_mode,
        positive_samples=test_pos_samples,
        predifined_neg_data=test_neg_samples
    )
    
    return full_dataset, train_dataset, test_dataset
    
def create_dataloaders(negative_ratio=1, embedding_name="company_embedding", 
                      neg_dir="stopped_neg_sample.csv", batch_size=32, 
                      train_ratio=0.8, toy_mode=False, random_state=None):
    """创建训练和测试数据加载器"""
    
    # 使用修改后的create_datasets函数
    full_dataset, train_dataset, test_dataset = create_datasets(
        negative_ratio=negative_ratio,
        embedding_name=embedding_name,
        neg_dir=neg_dir,
        train_ratio=train_ratio,
        toy_mode=toy_mode,
        random_state=random_state
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    # 获取静态图数据（使用训练集构建图结构）
    static_data = build_static_graph(full_set=full_dataset, edge_info_dataset=train_dataset)
    
    return static_data, train_loader, test_loader

# 使用示例
if __name__ == "__main__":
    # 创建数据加载器
    static_data, train_loader, test_loader = create_dataloaders(
        negative_ratio=1,
        embedding_name="company_embedding",
        batch_size=32
    )
    
    print(f"静态图数据: {static_data}")
    print(f"节点数: {static_data.num_nodes}")
    print(f"边数: {static_data.edge_index.shape[1]}")
    print(f"节点特征维度: {static_data.x.shape[1]}")
    
    # 测试数据加载器
    for batch_idx, (link_indices, current_times, labels) in enumerate(train_loader):
        print(f"Batch {batch_idx}:")
        print(f"  link_indices shape: {link_indices.shape}")  # [batch_size, 2]
        print(f"  current_times shape: {current_times.shape}")  # [batch_size]
        print(f"  labels shape: {labels.shape}")  # [batch_size]
        
        if batch_idx == 2:  # 只看前3个batch
            break
    
    # 模型使用示例
    # model = SEALWithTemporalWeighting(...)
    # for link_indices, current_times, labels in train_loader:
    #     predictions = model(static_data, link_indices, current_times)
    #     # 计算损失和进行训练...