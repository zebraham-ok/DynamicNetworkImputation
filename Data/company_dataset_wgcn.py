import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
from Data.neo4j_SPLC import Neo4jClient
import logging
logging.getLogger("neo4j").setLevel(logging.ERROR)
logging.getLogger("urllib3").setLevel(logging.ERROR)

# 这个代码和另外两个是不一样的

'''
    只要将neo4j GDS生成的节点嵌入保存起来
    graph_embedding: FastRP
    graphsage_embedding: GraphSage
'''

import torch
from torch.utils.data import Dataset
import random
from typing import List, Tuple, Dict

class CompanySupplyDataset(Dataset):
    "注意：它返回的年份已经是归一化之后的了"
    def __init__(self, negative_ratio: int = 1, embedding_name="company_embedding", 
                 neg_dir="stopped_neg_sample.csv", positive_samples=None, predifined_neg_data=None,
                 sample_seed=None, toy_mode=False, neg_only=False):
        """
        修改：增加positive_samples和predifined_neg_data参数，用于从外部传入数据
        """
        self.embedding_name=embedding_name
        self.negative_ratio = negative_ratio
        self.neo4j_host=Neo4jClient()
        self._cache_company_info()
        self.toy_mode=toy_mode
        self.neg_only=neg_only
        
        if isinstance(sample_seed, int):
            self.random=random.Random(sample_seed)
        else:
            self.random=random.Random(42)
        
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
            self.predifined_neg_data=[]
            if neg_dir:
                with open(neg_dir) as f:
                    s=f.read().strip()
                str_list=s.split("\n")
                self.predifined_neg_data=[tuple(int(j) for j in i.split(",")) for i in str_list[1:]]
                self.predifined_neg_data=[t for t in self.predifined_neg_data if t[0] in self.company_ids and t[1] in self.company_ids]
    
    def _cache_company_info(self):
        """缓存公司节点信息，避免重复查询"""
        result = self.neo4j_host.execute_query(f"""
            MATCH (c:InnerCompany)
            where c.{self.embedding_name} is not null
            RETURN id(c) as company_id, c.{self.embedding_name} as embedding, c.industry_1st as industry
        """)
        
        self.node_mapping = {record["company_id"]:i for i, record in enumerate(result)}
        self.reverse_node_mapping = {v: k for k, v in self.node_mapping.items()}
        self.company_embeddings = {}
        self.company_ids = []
        self.industry2company={}
        self.company2industry={}
        
        for record in result:
            company_id = record["company_id"]
            embedding = record["embedding"]
            industry=record["industry"]
            if embedding is not None:
                self.company_embeddings[company_id] = torch.tensor(embedding, dtype=torch.float)
                self.company_ids.append(company_id)
                
                self.company2industry[company_id]=industry
                if industry not in self.industry2company:
                    self.industry2company[industry]=[company_id]
                else:
                    self.industry2company[industry].append(company_id)
        
        # 获取所有年份
        result = self.neo4j_host.execute_query("""
            MATCH ()-[r:Supply]->()
            where r.year is not null
            RETURN DISTINCT r.year as year
            ORDER BY r.year
        """)
        self.available_years = [record["year"] for record in result]
    
    def _build_year_distribution(self):
        """构建年份分布信息，用于均匀采样"""
        # 统计每个年份的正样本数量
        self.year_counts = {}
        for source_id, target_id, year in self.original_positive_samples:
            self.year_counts[year] = self.year_counts.get(year, 0) + 1
        
        # 目标采样数量：取所有年份的最小样本数或平均值
        # self.target_samples_per_year = min(self.year_counts.values())
        self.target_samples_per_year = max(self.year_counts.values())
        # 或者使用平均值：self.target_samples_per_year = sum(self.year_counts.values()) // len(self.year_counts)
        self.year_weights = {}
        total_samples = len(self.original_positive_samples)
        
        # 计算每个年份的采样权重（与样本数量成反比，实现均匀采样）
        for year, count in self.year_counts.items():
            self.year_weights[year] = total_samples / count  # 样本少的年份权重高
        
        # 归一化权重
        total_weight = sum(self.year_weights.values())
        for year in self.year_weights:
            self.year_weights[year] /= total_weight
        
        # 构建按权重采样的年份列表
        self.weighted_years = []
        for year, weight in self.year_weights.items():
            self.weighted_years.extend([year] * int(weight * 1000))  # 放大权重便于采样
            
        print(f"原始正样本年份分布:")
        for year in sorted(self.year_counts.keys()):
            print(f"  年份 {year}: {self.year_counts[year]} 个样本")
        print(f"目标每年份样本数: {self.target_samples_per_year}")
    
    def _resample_positive_samples(self):
        """对正样本进行重采样，使每个年份的样本数均匀"""
        # 按年份分组
        samples_by_year = {}
        for source_id, target_id, year in self.original_positive_samples:
            if year not in samples_by_year:
                samples_by_year[year] = []
            samples_by_year[year].append((source_id, target_id, year))
        
        # 对每个年份进行重采样
        resampled_samples = []
        for year, samples in samples_by_year.items():
            if len(samples) <= self.target_samples_per_year:
                # 样本少的年份：有放回采样（可能会在划分训练集-测试集的时候导致样本泄露？）
                selected = random.choices(samples, k=self.target_samples_per_year)
            else:
                # 样本多的年份：无放回采样
                selected = random.sample(samples, self.target_samples_per_year)
            resampled_samples.extend(selected)
        
        # 打乱顺序
        random.shuffle(resampled_samples)
        
        # 验证重采样结果
        year_dist_after = {}
        for _, _, year in resampled_samples:
            year_dist_after[year] = year_dist_after.get(year, 0) + 1
        
        print(f"重采样后正样本年份分布:")
        for year in sorted(year_dist_after.keys()):
            print(f"  年份 {year}: {year_dist_after[year]} 个样本")
        
        return resampled_samples
    
    def _generate_negative_sample(self, positive_triple: Tuple) -> Tuple:
        """为给定的正样本生成负样本，使用均匀年份采样"""
        source_id, target_id, year = positive_triple
        # print(self.weighted_years)
        
        random_number=random.random()
        
        # 同行业内替换：行业间替换=1:1
        # 替换供应商：替换客户=2:1  
        # 时间替换（占10%）      
        
        # 策略1+：随机选择一个与原来公司同一Category下的公司
        if random_number<0.2:
            category=self.company2industry.get(source_id)
            for _ in range(10):
                new_target = random.choice(self.industry2company[category])
                if new_target != target_id and not self._check_relation_exists(source_id, new_target, year):
                    return (source_id, new_target, year)
            # 失败则退回到策略1，但使用均匀采样的年份
            new_target = random.choice(self.company_ids)
            while self._check_relation_exists(source_id, new_target, year):
                new_target = random.choice(self.company_ids)
            return (source_id, new_target, year)
        
        if random_number<0.5:
            category=self.company2industry.get(source_id)
            for _ in range(10):
                new_source = random.choice(self.industry2company[category])
                if new_source != source_id and not self._check_relation_exists(new_source, target_id, year):
                    return (new_source, target_id, year)
            # 失败则退回到策略1，但使用均匀采样的年份
            new_source = random.choice(self.company_ids)
            while self._check_relation_exists(new_source, target_id, year):
                new_source = random.choice(self.company_ids)
            return (new_source, target_id, year)
        
        # 策略1：随机替换目标公司，使用均匀采样的年份
        elif random_number < 0.7:
            new_target = random.choice(self.company_ids)
            while self._check_relation_exists(source_id, new_target, year):
                new_target = random.choice(self.company_ids)
            return (source_id, new_target, year)
        
        # 策略2：随机替换源公司，使用均匀采样的年份（为了避免对特定年份的偏见，尝试禁用这个策略）
        elif random_number < 1:
            new_source = random.choice(self.company_ids)
            while self._check_relation_exists(new_source, target_id, year):
                new_source = random.choice(self.company_ids)
            return (new_source, target_id, year)
        
        # 策略3：保持公司对不变，使用均匀采样的不同年份
        else:
            for _ in range(10):
                sampled_year = random.choice(self.weighted_years)
                if sampled_year != year and not self._check_relation_exists(source_id, target_id, sampled_year):
                    return (source_id, target_id, sampled_year)
            # 失败则退回到策略1，但使用均匀采样的年份
            new_target = random.choice(self.company_ids)
            sampled_year = random.choice(self.weighted_years)
            while self._check_relation_exists(source_id, new_target, sampled_year):
                new_target = random.choice(self.company_ids)
            return (source_id, new_target, sampled_year)
    
    def _get_positive_samples(self, limit: int = None) -> List[Tuple]:
        """获取正样本并统计年份分布"""
        query = f"""
            MATCH (c1:InnerCompany)-[r:Supply]->(c2:InnerCompany)
            WHERE c1.{self.embedding_name} IS NOT NULL AND c2.{self.embedding_name} IS NOT NULL AND r.year is not null
            RETURN id(c1) as source_id, id(c2) as target_id, r.year as year
        """
        if limit:
            query += f" LIMIT {limit}"
            
        result = self.neo4j_host.execute_query(query)
        samples = [(record["source_id"], record["target_id"], record["year"]) 
                  for record in result]
        
        # 打印年份分布信息
        year_dist = {}
        for _, _, year in samples:
            year_dist[year] = year_dist.get(year, 0) + 1
        
        # print("正样本年份分布:")
        # for year in sorted(year_dist.keys()):
        #     print(f"  年份 {year}: {year_dist[year]} 个样本")
        
        return samples
    
    def _check_relation_exists(self, source_id: int, target_id: int, year: int):
        """检查关系是否存在"""
        result = self.neo4j_host.execute_query("""
            MATCH (c1)-[r:Supply]->(c2)
            WHERE id(c1) = $source_id AND id(c2) = $target_id AND r.year = $year
            RETURN r LIMIT 1
        """, parameters={"source_id":source_id, "target_id":target_id, "year":year})
        return result
    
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
        """获取训练样本，batch有多大，dataloader就会在一次循环中调用多少次这个方法"""
        # print("start generating sample")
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
        
        # 获取节点嵌入
        source_embedding = self.company_embeddings.get(source_id)
        target_embedding = self.company_embeddings.get(target_id)
        
        if source_embedding is None or target_embedding is None:
            # 如果嵌入缺失，递归调用获取下一个样本
            # return self.__getitem__((idx + 1) % len(self))
            if source_embedding is None:
                raise ValueError(f"Source Embedding for {source_id} is None")
            if target_embedding is None:
                raise ValueError(f"Source Embedding for {target_id} is None")
        
        # 构建特征：源公司嵌入 + 目标公司嵌入 + 年份（归一化）
        year_normalized = (year - min(self.available_years)) / (
            max(self.available_years) - min(self.available_years)
        )
        
        features = torch.cat([
            source_embedding,
            target_embedding,
            torch.tensor([year_normalized], dtype=torch.float)
        ])
        
        # print("return sample sucessful")
        return features, torch.tensor(label, dtype=torch.float), source_id, target_id, year
        # 在返回内容中新增了三项备用

def create_datasets(negative_ratio=1, embedding_name="company_embedding", 
                   neg_dir="stopped_neg_sample.csv", train_ratio=0.8,
                   toy_mode=False, random_state=42):
    """修改：在训练集内部进行过采样，避免数据泄露"""
    
    # 1. 先创建完整的数据集，但不进行重采样
    full_dataset = CompanySupplyDataset(
        negative_ratio=0,  # 暂时不生成负样本
        embedding_name=embedding_name,
        neg_dir=neg_dir,
        toy_mode=toy_mode,
        sample_seed=random_state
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
        random_state=42,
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
    
    # 打印训练集重采样后的分布
    train_year_dist_after = {}
    for _, _, year in resampled_train_pos_samples:
        train_year_dist_after[year] = train_year_dist_after.get(year, 0) + 1
    
    print(f"训练集重采样后正样本年份分布:")
    for year in sorted(train_year_dist_after.keys()):
        print(f"  年份 {year}: {train_year_dist_after[year]} 个样本")
    
    # 5. 创建训练集和测试集数据集
    train_dataset = CompanySupplyDataset(
        negative_ratio=negative_ratio,
        embedding_name=embedding_name,
        neg_dir=None,  # 不读取文件，使用传入的负样本
        positive_samples=resampled_train_pos_samples,
        predifined_neg_data=train_neg_samples
    )
    
    test_dataset = CompanySupplyDataset(
        negative_ratio=negative_ratio, 
        embedding_name=embedding_name,
        neg_dir=None,  # 不读取文件，使用传入的负样本
        positive_samples=test_pos_samples,
        predifined_neg_data=test_neg_samples
    )
    
    return full_dataset, train_dataset, test_dataset

# 使用示例
if __name__ == "__main__":
    # 创建数据集
    full_dataset, train_dataset, test_dataset = create_datasets(
        negative_ratio=1,
        embedding_name="company_embedding"
    )
    
    print(f"完整数据集大小: {len(full_dataset)}")
    print(f"训练集大小: {len(train_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")
    
    # 测试数据加载
    for i in range(3):
        features, label, source_id, target_id, year = train_dataset[i]
        print(f"样本 {i}: 特征形状 {features.shape}, 标签 {label}, 源公司 {source_id}, 目标公司 {target_id}, 年份 {year}")