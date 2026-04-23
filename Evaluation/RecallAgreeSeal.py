from Training.train_dualseal import *
from Data.company_dataset import *
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import recall_score
import os
# import random

data_dir="bootstrap"

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# 加载测试数据
test_data_0 = pd.read_csv(os.path.join(data_dir, "test_loader_3.csv"), index_col=0)
# test_data_0 = pd.read_csv(os.path.join(data_dir, "test_loader_0.csv"), index_col=0)
test_data_1 = pd.read_csv(os.path.join(data_dir, "test_loader_1.csv"), index_col=0)
test_data_2 = pd.read_csv(os.path.join(data_dir, "test_loader_2.csv"), index_col=0)

# 确保所有 DataFrame 都有相同的列名，并且 year 是数值类型
for df in [test_data_0, test_data_1, test_data_2]:
    df['year'] = pd.to_numeric(df['year'], errors='coerce')

# 参数设置
static_hidden_dim = 128
dynamic_hidden_dim = 64

# 获取完整的公司数据集（用于生成负例和构建静态图）
full_company_dataset = CompanySupplyDataset(negative_ratio=1, sample_seed=42)

# 为每个模型创建单独的测试数据集
print("\n创建各模型的测试数据集...")

# 从CSV文件中提取测试集正例
def extract_positive_samples_from_csv(df):
    """从CSV文件中提取正例样本"""
    positive_samples = []
    # 假设CSV中有label列，label=1表示正例
    if 'label' in df.columns:
        pos_df = df[df['label'] == 1]
    else:
        # 如果没有label列，假设所有样本都是正例
        pos_df = df
    
    for _, row in pos_df.iterrows():
        source = int(row['source'])
        target = int(row['target'])
        year = int(row['year'])
        positive_samples.append((source, target, year))
    
    return positive_samples

# 提取各模型的测试集正例
test_positives_0 = extract_positive_samples_from_csv(test_data_0)
test_positives_1 = extract_positive_samples_from_csv(test_data_1)
test_positives_2 = extract_positive_samples_from_csv(test_data_2)

print(f"模型0测试集正例数: {len(test_positives_0)}")
print(f"模型1测试集正例数: {len(test_positives_1)}")
print(f"模型2测试集正例数: {len(test_positives_2)}")

# 创建各模型的测试数据集（仅包含正例，用于Recall评估）
test_dataset_0 = CompanySupplyDataset(
    negative_ratio=0,  # 不生成负例
    embedding_name="company_embedding",
    neg_dir=None,
    positive_samples=test_positives_0,
    predifined_neg_data=[]  # 没有预定义负例
)

test_dataset_1 = CompanySupplyDataset(
    negative_ratio=0,
    embedding_name="company_embedding",
    neg_dir=None,
    positive_samples=test_positives_1,
    predifined_neg_data=[]
)

test_dataset_2 = CompanySupplyDataset(
    negative_ratio=0,
    embedding_name="company_embedding",
    neg_dir=None,
    positive_samples=test_positives_2,
    predifined_neg_data=[]
)

# 获取静态图数据
print("\n构建静态图...")
dynamic_data_0=torch.load(os.path.join(data_dir, "dynamic_data_3.pyg"),weights_only=False).to(device)
# dynamic_data_0=torch.load(os.path.join(data_dir, "dynamic_data_0.pyg"),weights_only=False).to(device)
dynamic_data_1=torch.load(os.path.join(data_dir, "dynamic_data_1.pyg"),weights_only=False).to(device)
dynamic_data_2=torch.load(os.path.join(data_dir, "dynamic_data_2.pyg"),weights_only=False).to(device)
dynamic_data_list=[dynamic_data_0, dynamic_data_1, dynamic_data_2]

# 参数设置
num_features=128
hidden_dim = 128
k_hop = 2
batch_size = 8
    
model_0 = SEALWithTemporalWeighting(
        num_features=num_features,
        hidden_dim=hidden_dim,
        k_hop=k_hop,
        batch_size=batch_size
    )

model_1 = SEALWithTemporalWeighting(
        num_features=num_features,
        hidden_dim=hidden_dim,
        k_hop=k_hop,
        batch_size=batch_size
    )

model_2 = SEALWithTemporalWeighting(
        num_features=num_features,
        hidden_dim=hidden_dim,
        k_hop=k_hop,
        batch_size=batch_size
    )

# 加载训练好的权重
print("\n加载训练好的模型权重...")
data_dict_0 = torch.load(os.path.join(data_dir, "best_dynamic_graph_model_3.pth"))
# data_dict_0 = torch.load(os.path.join(data_dir, "best_dynamic_graph_model_0.pth"))
data_dict_1 = torch.load(os.path.join(data_dir, "best_dynamic_graph_model_1.pth"))
data_dict_2 = torch.load(os.path.join(data_dir, "best_dynamic_graph_model_2.pth"))

print(f"训练轮数: {data_dict_0['epoch']}/{data_dict_1['epoch']}/{data_dict_2['epoch']}")
print(f"测试Precision分数: {data_dict_0['test_precision']:.4f}/{data_dict_1['test_precision']:.4f}/{data_dict_2['test_precision']:.4f}")
print(f"测试Recall分数: {data_dict_0['test_recall']:.4f}/{data_dict_1['test_recall']:.4f}/{data_dict_2['test_recall']:.4f}")

model_0.load_state_dict(state_dict=data_dict_0["model_state_dict"])
model_1.load_state_dict(state_dict=data_dict_1["model_state_dict"])
model_2.load_state_dict(state_dict=data_dict_2["model_state_dict"])

# 将模型移到设备并设置为评估模式
models = [model_0.to(device), model_1.to(device), model_2.to(device)]
for model in models:
    model.eval()

def prepare_batch_data(triplets, device):
    """准备批次数据用于模型预测"""
    sources = [int(triplet[0]) for triplet in triplets]
    targets = [int(triplet[1]) for triplet in triplets]
    years = [int(triplet[2]) for triplet in triplets]
    
    # 转换为张量
    node_pairs = torch.tensor(list(zip(sources, targets)), dtype=torch.long, device=device)
    time_indices = torch.tensor(years, dtype=torch.long, device=device)
    
    return node_pairs, time_indices

def get_model_predictions_on_dataset(model:SEALWithTemporalWeighting, dataset, dynamic_data:Data, batch_size=128):
    """获取模型在数据集上的预测得分"""
    predictions = []
    
    with torch.no_grad():
        # 创建数据加载器
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=False
        )
        
        for link_indices, current_times, labels in tqdm(dataloader):
            node_pairs = link_indices
            time_indices = current_times.long()
            
            # 获取预测
            preds = model(dynamic_data, node_pairs, time_indices)
            predictions.append(preds.cpu().numpy())
    
    # 合并所有批次的预测结果
    if predictions:
        return np.concatenate(predictions)
    else:
        return np.array([])

# 生成负例用于Agreement评估（使用neg_only模式）
print("\n生成负例用于Agreement评估...")

import random

# 收集生成的负例
negative_samples = []
neg_loader = torch.utils.data.DataLoader(full_company_dataset, batch_size=128, shuffle=False)

for link_indices, current_times, labels in tqdm(neg_loader):
    # 将张量转换回原始ID
    for i in range(len(link_indices)):
        source_idx = link_indices[i][0].item()
        target_idx = link_indices[i][1].item()
        year = int(current_times[i].item())
        
        # 使用反向映射获取原始公司ID
        source_id = full_company_dataset.reverse_node_mapping[source_idx]
        target_id = full_company_dataset.reverse_node_mapping[target_idx]
        
        negative_samples.append((source_id, target_id, year))

print(f"生成的负例数量: {len(negative_samples)}")

# 随机抽取一定比例的负例（比如10%）
sample_ratio = 0.05  # 调整这个比例
sample_size = int(len(negative_samples) * sample_ratio)
negative_samples_sampled = random.sample(negative_samples, sample_size)

print(f"抽样后的负例数量: {len(negative_samples_sampled)}")

# 创建负例数据集
neg_eval_dataset = CompanySupplyDataset(
    negative_ratio=0,
    embedding_name="company_embedding",
    neg_dir=None,
    positive_samples=negative_samples_sampled,  # 使用抽样后的负例
    predifined_neg_data=[]
)

# 获取各模型在各自测试集上的预测（用于Recall计算）
print("\n计算各模型在测试集上的预测（用于Recall）...")
test_predictions = []
test_datasets = [test_dataset_0, test_dataset_1, test_dataset_2]

for model_idx, (model, test_dataset) in enumerate(zip(models, test_datasets)):
    print(f"计算模型{model_idx}的预测...")
    preds = get_model_predictions_on_dataset(model, test_dataset, dynamic_data=dynamic_data_list[model_idx])
    test_predictions.append(preds)
    print(f"  模型{model_idx}预测数量: {len(preds)}")

# 获取各模型在负例集上的预测（用于Agreement计算）
print("\n计算各模型在负例集上的预测（用于Agreement）...")
neg_predictions = []
for model_idx, model in enumerate(models):
    print(f"计算模型{model_idx}在负例集上的预测...")
    preds = get_model_predictions_on_dataset(model, neg_eval_dataset, dynamic_data=dynamic_data_list[model_idx])
    neg_predictions.append(preds)
    print(f"  模型{model_idx}预测数量: {len(preds)}")

# 定义阈值范围
thresholds = np.arange(0.01, 1, 0.001)
print(f"\n评估 {len(thresholds)} 个阈值")

# 存储结果
results = []

for threshold in thresholds:
    # 计算每个模型在各自测试集上的Recall
    model_recalls = []
    for model_idx in range(len(models)):
        # 将预测得分转换为二值预测
        binary_preds = (test_predictions[model_idx] >= threshold).astype(int)
        # 计算Recall（测试集中的样本都是正例，所以真实标签都是1）
        recall = recall_score(np.ones_like(binary_preds), binary_preds, zero_division=0)
        model_recalls.append(recall)
    
    # 计算平均Recall
    avg_recall = np.mean(model_recalls)
    
    # 计算模型对在负例集上的Agreement
    model_pairs = [(0, 1), (0, 2), (1, 2)]
    pairwise_agreements = []
    
    for i, j in model_pairs:
        # 获取两个模型在负例集上的预测
        pred_i = neg_predictions[i]
        pred_j = neg_predictions[j]
        
        # 转换为二值预测
        binary_pred_i = (pred_i >= threshold).astype(int)
        binary_pred_j = (pred_j >= threshold).astype(int)
        
        # 计算Agreement（预测一致的比例）
        agreement = np.mean(binary_pred_i == binary_pred_j)
        pairwise_agreements.append(agreement)
    
    # 计算平均Agreement
    avg_agreement = np.mean(pairwise_agreements)
    
    # 存储结果
    results.append({
        'threshold': threshold,
        'avg_recall': avg_recall,
        'avg_agreement': avg_agreement,
        'model_recalls': model_recalls.copy(),
        'pairwise_agreements': pairwise_agreements.copy()
    })

# 转换为DataFrame
results_df = pd.DataFrame(results)

# 绘制Recall和Agreement的权衡关系
print("\n绘制Recall和Agreement的权衡关系...")
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. Recall和Agreement随阈值变化
axes[0, 0].plot(results_df['threshold'], results_df['avg_recall'], 'b-', label='Average Recall', linewidth=2)
axes[0, 0].plot(results_df['threshold'], results_df['avg_agreement'], 'r-', label='Average Agreement', linewidth=2)
axes[0, 0].set_xlabel('Threshold')
axes[0, 0].set_ylabel('Score')
axes[0, 0].set_title('Recall and Agreement vs. Threshold')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. 各模型的Recall曲线
for model_idx in range(len(models)):
    model_recalls = [r['model_recalls'][model_idx] for r in results]
    axes[0, 1].plot(thresholds, model_recalls, label=f'Model {model_idx}', linewidth=1.5, alpha=0.8)
axes[0, 1].set_xlabel('Threshold')
axes[0, 1].set_ylabel('Recall')
axes[0, 1].set_title('Recall by Model (on respective test sets)')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# 3. 各模型对的Agreement曲线
pair_labels = [f'Models {i}-{j}' for i, j in model_pairs]
for pair_idx, pair in enumerate(model_pairs):
    pair_agreements = [r['pairwise_agreements'][pair_idx] for r in results]
    axes[1, 0].plot(thresholds, pair_agreements, label=pair_labels[pair_idx], linewidth=1.5, alpha=0.8)
axes[1, 0].set_xlabel('Threshold')
axes[1, 0].set_ylabel('Agreement')
axes[1, 0].set_title('Agreement by Model Pair (on negative samples)')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# 4. Recall和Agreement的散点图（权衡关系）
scatter = axes[1, 1].scatter(results_df['avg_recall'], results_df['avg_agreement'], 
                            c=results_df['threshold'], cmap='viridis', s=30, alpha=0.8)
axes[1, 1].set_xlabel('Average Recall')
axes[1, 1].set_ylabel('Average Agreement')
axes[1, 1].set_title('Recall-Agreement Trade-off')
plt.colorbar(scatter, ax=axes[1, 1], label='Threshold')

# 标记几个关键阈值点
key_thresholds = [0.05, 0.1, 0.3, 0.5, 0.7, 0.9]
for thresh in key_thresholds:
    idx = np.argmin(np.abs(results_df['threshold'] - thresh))
    axes[1, 1].annotate(f'{thresh}', 
                       (results_df.iloc[idx]['avg_recall'], results_df.iloc[idx]['avg_agreement']),
                       textcoords="offset points", xytext=(0,10), ha='center', fontsize=8)

plt.tight_layout()
plt.savefig('recall_agreement_tradeoff_separate_test_sets.png', dpi=300, bbox_inches='tight')
plt.show()

# 输出关键阈值点的结果
print("\n=== 关键阈值点结果 ===")
key_thresholds = [0.1, 0.3, 0.5, 0.7, 0.9]
for thresh in key_thresholds:
    idx = np.argmin(np.abs(results_df['threshold'] - thresh))
    row = results_df.iloc[idx]
    print(f"\n阈值 = {thresh:.1f}:")
    print(f"  平均Recall: {row['avg_recall']:.4f}")
    print(f"  平均Agreement: {row['avg_agreement']:.4f}")
    print(f"  各模型Recall: [{', '.join([f'{r:.4f}' for r in row['model_recalls']])}]")
    print(f"  各模型对Agreement: [{', '.join([f'{a:.4f}' for a in row['pairwise_agreements']])}]")

# 寻找最佳权衡点（Recall和Agreement都较高的点）
# 使用调和平均数作为权衡指标
results_df['harmonic_mean'] = 2 * results_df['avg_recall'] * results_df['avg_agreement'] / (results_df['avg_recall'] + results_df['avg_agreement'] + 1e-10)
best_idx = results_df['harmonic_mean'].idxmax()
best_row = results_df.iloc[best_idx]

print("\n=== 最佳权衡点 ===")
print(f"阈值 = {best_row['threshold']:.3f}:")
print(f"  平均Recall: {best_row['avg_recall']:.4f}")
print(f"  平均Agreement: {best_row['avg_agreement']:.4f}")
print(f"  调和平均数: {best_row['harmonic_mean']:.4f}")

# 保存详细结果
detailed_results = results_df.copy()
# 添加各模型Recall列
for i in range(len(models)):
    detailed_results[f'model_{i}_recall'] = detailed_results['model_recalls'].apply(lambda x: x[i])
# 添加各模型对Agreement列
for idx, (i, j) in enumerate(model_pairs):
    detailed_results[f'model_{i}_{j}_agreement'] = detailed_results['pairwise_agreements'].apply(lambda x: x[idx])

# 删除列表列
detailed_results = detailed_results.drop(columns=['model_recalls', 'pairwise_agreements'])
detailed_results.to_csv('recall_agreement_analysis_separate_test_sets.csv', index=False)
print("\n详细结果已保存到 'recall_agreement_analysis_separate_test_sets.csv'")

# 额外分析：不同阈值下的不一致性类型
print("\n=== 不一致性类型分析 (在负例集上) ===")
selected_thresholds = [0.3, 0.5, 0.7]
for thresh in selected_thresholds:
    idx = np.argmin(np.abs(results_df['threshold'] - thresh))
    print(f"\n阈值 = {thresh:.1f}:")
    
    # 分析负例上的预测分布
    thresholded_preds = []
    for model_idx in range(len(models)):
        binary_preds = (neg_predictions[model_idx] >= thresh).astype(int)
        thresholded_preds.append(binary_preds)
    
    # 统计不一致性类型
    for i, j in model_pairs:
        pred_i = thresholded_preds[i]
        pred_j = thresholded_preds[j]
        
        # 不一致类型
        i1_j0 = np.sum((pred_i == 1) & (pred_j == 0))
        i0_j1 = np.sum((pred_i == 0) & (pred_j == 1))
        total = len(pred_i)
        
        print(f"  模型{i}-{j}: {i1_j0}个(i=1,j=0), {i0_j1}个(i=0,j=1), 总计{total}个样本")

# 保存预测结果以便进一步分析
print("\n保存预测结果...")
predictions_dict = {
    'thresholds': thresholds,
    'test_predictions': test_predictions,
    'neg_predictions': neg_predictions
}

np.save('model_predictions.npy', predictions_dict, allow_pickle=True)
print("预测结果已保存到 'model_predictions.npy'")