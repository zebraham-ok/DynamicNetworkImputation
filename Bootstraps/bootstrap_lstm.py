from Training.train_bilstm import *
from Data.company_dataset import *
import torch
import pandas as pd
import numpy as np
# from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
# import seaborn as sns
# from itertools import combinations
# from torch_geometric.data import Data

data_dir="bootstrap"

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# 加载测试数据
test_data_0 = pd.read_csv(os.path.join(data_dir, "test_loader_0.csv"), index_col=0)
test_data_1 = pd.read_csv(os.path.join(data_dir, "test_loader_1.csv"), index_col=0)
test_data_2 = pd.read_csv(os.path.join(data_dir, "test_loader_2.csv"), index_col=0)

# 确保所有 DataFrame 都有相同的列名，并且 year 是数值类型
for df in [test_data_0, test_data_1, test_data_2]:
    df['year'] = pd.to_numeric(df['year'], errors='coerce')

# 找出每对模型共享的三元组
model_pairs = [(0, 1), (0, 2), (1, 2)]
shared_data_by_pair = {}

for i, j in model_pairs:
    # 找出模型i和模型j共享的三元组
    common_triplets = test_data_0 if i == 0 else test_data_1 if i == 1 else test_data_2
    common_triplets = common_triplets.merge(
        test_data_0 if j == 0 else test_data_1 if j == 1 else test_data_2,
        on=['source', 'target', 'year'], 
        how='inner'
    )
    common_triplets = common_triplets.drop_duplicates()
    shared_array = common_triplets[['source', 'target', 'year']].values.tolist()
    shared_data_by_pair[(i, j)] = shared_array
    print(f"模型 {i} 和模型 {j} 共享的三元组数量: {len(shared_array)}")

# 参数设置
static_hidden_dim = 128
dynamic_hidden_dim = 64

# 获取静态图数据（假设这些函数已定义）
# company_supply_dataset = CompanySupplyDataset(negative_ratio=0)
# dynamic_data = build_static_graph(full_set=company_supply_dataset, edge_info_dataset=company_supply_dataset)

dynamic_data_0=torch.load(os.path.join(data_dir, "dynamic_data_0.pyg"),weights_only=False)
dynamic_data_1=torch.load(os.path.join(data_dir, "dynamic_data_1.pyg"),weights_only=False)
dynamic_data_2=torch.load(os.path.join(data_dir, "dynamic_data_2.pyg"),weights_only=False)

for dynamic_data in [dynamic_data_0, dynamic_data_1, dynamic_data_2]:
    dynamic_data = dynamic_data.to(device)

# 创建模型
model_0 = BiLstmImputation(dynamic_data=dynamic_data_0, static_hidden_dim=static_hidden_dim, 
                          dynamic_hidden_dim=dynamic_hidden_dim, num_gcn_layers=2, 
                          num_lstm_layers=2, dropout=0.3)
model_1 = BiLstmImputation(dynamic_data=dynamic_data_1, static_hidden_dim=static_hidden_dim, 
                          dynamic_hidden_dim=dynamic_hidden_dim, num_gcn_layers=2, 
                          num_lstm_layers=2, dropout=0.3)
model_2 = BiLstmImputation(dynamic_data=dynamic_data_2, static_hidden_dim=static_hidden_dim, 
                          dynamic_hidden_dim=dynamic_hidden_dim, num_gcn_layers=2, 
                          num_lstm_layers=2, dropout=0.3)

# 加载训练好的权重
data_dict_0 = torch.load(os.path.join(data_dir, "best_dynamic_graph_model_0.pth"))
data_dict_1 = torch.load(os.path.join(data_dir, "best_dynamic_graph_model_1.pth"))
data_dict_2 = torch.load(os.path.join(data_dir, "best_dynamic_graph_model_2.pth"))

print(f"训练轮数: {data_dict_0['epoch']}/{data_dict_1['epoch']}/{data_dict_2['epoch']}")
print(f"测试F1分数: {data_dict_0['test_f1']:.4f}/{data_dict_1['test_f1']:.4f}/{data_dict_2['test_f1']:.4f}")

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

def evaluate_model_pair(models, model_indices, shared_triplets, batch_size=128):
    """评估一对模型在共享数据上的一致性"""
    model_i, model_j = models[model_indices[0]], models[model_indices[1]]
    predictions_i, predictions_j = [], []
    
    with torch.no_grad():
        for i in range(0, len(shared_triplets), batch_size):
            batch_triplets = shared_triplets[i:i+batch_size]
            node_pairs, time_indices = prepare_batch_data(batch_triplets, device)
            
            # 获取两个模型的预测
            preds_i = model_i(node_pairs, time_indices)
            preds_j = model_j(node_pairs, time_indices)
            
            # 将概率转换为二进制预测 (阈值0.5)
            binary_preds_i = (preds_i > 0.5).float().cpu().numpy()
            binary_preds_j = (preds_j > 0.5).float().cpu().numpy()
            
            predictions_i.append(binary_preds_i)
            predictions_j.append(binary_preds_j)
    
    # 合并所有批次的预测结果
    predictions_i = np.concatenate(predictions_i)
    predictions_j = np.concatenate(predictions_j)
    
    return predictions_i, predictions_j

def calculate_pairwise_metrics(predictions_i, predictions_j):
    """计算一对模型的评估指标"""
    # 一致性指标
    agreement = np.mean(predictions_i == predictions_j)
    
    # 准确率、精确率、召回率、F1（如果知道真实标签）
    # 这里我们主要关注一致性，所以只计算一致性相关指标
    
    # 预测分布
    pos_ratio_i = np.mean(predictions_i)
    pos_ratio_j = np.mean(predictions_j)
    
    # 不一致案例
    disagreement_mask = predictions_i != predictions_j
    disagreement_count = np.sum(disagreement_mask)
    disagreement_ratio = disagreement_count / len(predictions_i)
    
    # 不一致案例的详细分析
    disagreement_cases = []
    if disagreement_count > 0:
        # 模型i预测为1而模型j预测为0的比例
        i1_j0 = np.mean((predictions_i == 1) & (predictions_j == 0))
        # 模型i预测为0而模型j预测为1的比例
        i0_j1 = np.mean((predictions_i == 0) & (predictions_j == 1))
    else:
        i1_j0 = i0_j1 = 0
    
    return {
        'agreement': agreement,
        'disagreement_ratio': disagreement_ratio,
        'disagreement_count': disagreement_count,
        'i1_j0_ratio': i1_j0,
        'i0_j1_ratio': i0_j1,
        'pos_ratio_i': pos_ratio_i,
        'pos_ratio_j': pos_ratio_j,
        'total_samples': len(predictions_i)
    }
def plot_pairwise_agreement(results):
    """绘制两两一致性分析图表"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 将模型对转换为字符串标签
    pair_labels = [f"{i}-{j}" for i, j in results.keys()]
    agreements = [results[pair]['agreement'] for pair in results.keys()]
    
    # 1. 两两一致性
    axes[0, 0].bar(pair_labels, agreements)
    axes[0, 0].set_ylabel('Agreement Ratio')
    axes[0, 0].set_title('Pairwise Model Agreement')
    axes[0, 0].set_ylim(0, 1)
    
    # 2. 不一致分析
    i1_j0_ratios = [results[pair]['i1_j0_ratio'] for pair in results.keys()]
    i0_j1_ratios = [results[pair]['i0_j1_ratio'] for pair in results.keys()]
    
    x = np.arange(len(pair_labels))
    width = 0.35
    axes[0, 1].bar(x - width/2, i1_j0_ratios, width, label='Model i=1, j=0')
    axes[0, 1].bar(x + width/2, i0_j1_ratios, width, label='Model i=0, j=1')
    axes[0, 1].set_ylabel('Disagreement Ratio')
    axes[0, 1].set_title('Types of Disagreement')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(pair_labels)
    axes[0, 1].legend()
    
    # 3. 各模型的阳性预测比例
    pos_ratios = {}
    for pair, metrics in results.items():
        i, j = pair
        pos_ratios[f'Model {i}'] = metrics['pos_ratio_i']
        pos_ratios[f'Model {j}'] = metrics['pos_ratio_j']
    
    # 去重并计算平均值
    unique_models = {}
    for model, ratio in pos_ratios.items():
        if model in unique_models:
            unique_models[model].append(ratio)
        else:
            unique_models[model] = [ratio]
    
    model_names = list(unique_models.keys())
    avg_pos_ratios = [np.mean(unique_models[model]) for model in model_names]
    
    axes[1, 0].bar(model_names, avg_pos_ratios)
    axes[1, 0].set_ylabel('Positive Prediction Ratio')
    axes[1, 0].set_title('Average Positive Prediction Ratio by Model')
    axes[1, 0].set_ylim(0, 1)
    
    # 4. 共享数据量
    sample_counts = [results[pair]['total_samples'] for pair in results.keys()]
    axes[1, 1].bar(pair_labels, sample_counts)
    axes[1, 1].set_ylabel('Number of Shared Samples')
    axes[1, 1].set_title('Number of Shared Samples for Each Pair')
    
    plt.tight_layout()
    plt.savefig('pairwise_model_agreement_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

# 执行两两评估
print("\n开始两两模型一致性评估...")
pairwise_results = {}

for pair in model_pairs:
    print(f"\n评估模型 {pair[0]} 和模型 {pair[1]}...")
    shared_triplets = shared_data_by_pair[pair]
    
    # 评估这对模型
    pred_i, pred_j = evaluate_model_pair(models, pair, shared_triplets)
    metrics = calculate_pairwise_metrics(pred_i, pred_j)
    pairwise_results[pair] = metrics
    
    # 输出结果
    print(f"  共享样本数: {metrics['total_samples']}")
    print(f"  一致性比例: {metrics['agreement']:.4f}")
    print(f"  不一致比例: {metrics['disagreement_ratio']:.4f}")
    print(f"  模型{pair[0]}阳性比例: {metrics['pos_ratio_i']:.4f}")
    print(f"  模型{pair[1]}阳性比例: {metrics['pos_ratio_j']:.4f}")
    if metrics['disagreement_count'] > 0:
        print(f"  模型{pair[0]}=1, 模型{pair[1]}=0: {metrics['i1_j0_ratio']:.4f}")
        print(f"  模型{pair[0]}=0, 模型{pair[1]}=1: {metrics['i0_j1_ratio']:.4f}")

# 计算总体统计
print("\n=== 总体统计 ===")
all_agreements = [metrics['agreement'] for metrics in pairwise_results.values()]
avg_agreement = np.mean(all_agreements)
min_agreement = min(all_agreements)
max_agreement = max(all_agreements)

print(f"平均一致性: {avg_agreement:.4f}")
print(f"最小一致性: {min_agreement:.4f} (模型对 {list(pairwise_results.keys())[all_agreements.index(min_agreement)]})")
print(f"最大一致性: {max_agreement:.4f} (模型对 {list(pairwise_results.keys())[all_agreements.index(max_agreement)]})")

# 可视化结果
print("\n生成可视化分析...")
plot_pairwise_agreement(pairwise_results)

# 保存详细结果
detailed_results = []
for pair, metrics in pairwise_results.items():
    detailed_results.append({
        'model_pair': f"{pair[0]}-{pair[1]}",
        'shared_samples': metrics['total_samples'],
        'agreement_ratio': metrics['agreement'],
        'disagreement_ratio': metrics['disagreement_ratio'],
        'model_i_positive_ratio': metrics['pos_ratio_i'],
        'model_j_positive_ratio': metrics['pos_ratio_j'],
        'i1_j0_ratio': metrics['i1_j0_ratio'],
        'i0_j1_ratio': metrics['i0_j1_ratio']
    })

results_df = pd.DataFrame(detailed_results)
results_df.to_csv('pairwise_model_agreement_results.csv', index=False)
print("\n详细结果已保存到 'pairwise_model_agreement_results.csv'")

# 额外：找出所有模型都共享的数据（如果存在）并评估三个模型的一致性
print("\n=== 三个模型共享数据评估 (如果存在) ===")
common_all = test_data_0.merge(test_data_1, on=['source', 'target', 'year'], how='inner')
common_all = common_all.merge(test_data_2, on=['source', 'target', 'year'], how='inner')
common_all = common_all.drop_duplicates()

if len(common_all) > 0:
    shared_all = common_all[['source', 'target', 'year']].values.tolist()
    print(f"三个模型共享的三元组数量: {len(shared_all)}")
    
    # 评估三个模型的一致性
    all_predictions = []
    with torch.no_grad():
        for i in range(0, len(shared_all), 128):
            batch_triplets = shared_all[i:i+128]
            node_pairs, time_indices = prepare_batch_data(batch_triplets, device)
            
            batch_predictions = []
            for model in models:
                preds = model(node_pairs, time_indices)
                binary_preds = (preds > 0.5).float()
                batch_predictions.append(binary_preds.cpu().numpy())
            
            all_predictions.append(batch_predictions)
    
    # 合并预测结果
    model_predictions = []
    for i in range(len(models)):
        model_preds = np.concatenate([batch[i] for batch in all_predictions])
        model_predictions.append(model_preds)
    
    # 计算完全一致性
    complete_agreement = 0
    for i in range(len(shared_all)):
        sample_preds = [pred[i] for pred in model_predictions]
        if len(set(sample_preds)) == 1:
            complete_agreement += 1
    
    complete_agreement_ratio = complete_agreement / len(shared_all)
    print(f"三个模型完全一致比例: {complete_agreement_ratio:.4f}")
    
    # 保存三个模型共享数据的预测结果
    triple_model_results = pd.DataFrame({
        'source': [t[0] for t in shared_all],
        'target': [t[1] for t in shared_all],
        'year': [t[2] for t in shared_all],
        'model_0_pred': model_predictions[0],
        'model_1_pred': model_predictions[1],
        'model_2_pred': model_predictions[2]
    })
    triple_model_results.to_csv('three_model_shared_predictions.csv', index=False)
    print("三个模型共享数据的预测结果已保存到 'three_model_shared_predictions.csv'")
else:
    print("没有三个模型都共享的数据")