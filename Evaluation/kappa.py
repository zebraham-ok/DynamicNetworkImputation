import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import recall_score
import os

def fleiss_kappa(binary_predictions):
    """
    计算Fleiss' Kappa统计量
    binary_predictions: numpy数组，形状为(n_samples, n_raters)，每个元素为0或1
    返回: Fleiss' Kappa值
    """
    n_samples, n_raters = binary_predictions.shape
    
    # 计算每个样本的同意统计
    # 对于每个样本，统计选择类别0和1的评估者数量
    category_counts = np.zeros((n_samples, 2))  # 两个类别：0和1
    
    for j in range(2):  # 对于每个类别
        category_counts[:, j] = np.sum(binary_predictions == j, axis=1)
    
    # 计算每个类别的总体比例
    p_j = np.sum(category_counts, axis=0) / (n_samples * n_raters)
    
    # 计算每个样本的同意比例
    P_i = np.zeros(n_samples)
    for i in range(n_samples):
        # 对于每个样本，计算评估者之间的一致程度
        sum_squares = np.sum(category_counts[i, :] * (category_counts[i, :] - 1))
        P_i[i] = sum_squares / (n_raters * (n_raters - 1))
    
    # 计算平均同意比例
    P_bar = np.mean(P_i)
    
    # 计算期望的随机同意比例
    P_e = np.sum(p_j ** 2)
    
    # 计算Fleiss' Kappa
    if P_e == 1:  # 避免除以零
        return 1.0  # 完全一致
    else:
        kappa = (P_bar - P_e) / (1 - P_e)
        return max(kappa, -1)  # 确保不小于-1

# 加载之前保存的预测结果
print("加载预测结果...")
predictions_dict = np.load('model_predictions.npy', allow_pickle=True).item()

thresholds = predictions_dict['thresholds']
test_predictions = predictions_dict['test_predictions']
neg_predictions = predictions_dict['neg_predictions']

print(f"阈值数量: {len(thresholds)}")
print(f"测试预测结果形状: {[len(p) for p in test_predictions]}")
print(f"负例预测结果形状: {[len(p) for p in neg_predictions]}")

# 计算每个模型在每个阈值下的Recall
print("\n计算每个模型的Recall随阈值变化...")

# 存储每个模型的Recall
model_recalls = []

for model_idx in range(3):
    print(f"处理模型 {model_idx}...")
    
    recalls = []
    # 计算该模型在自己测试集上的Recall
    for threshold in thresholds:
        binary_preds = (test_predictions[model_idx] >= threshold).astype(int)
        recall = recall_score(np.ones_like(binary_preds), binary_preds, zero_division=0)
        recalls.append(recall)
    
    model_recalls.append(np.array(recalls))

# 计算平均Recall
print("\n计算平均Recall...")
avg_recalls = np.mean(model_recalls, axis=0)

# 计算三个模型整体的Fleiss' Kappa
print("\n计算三个模型整体的Fleiss' Kappa...")
overall_kappas = []

for thresh_idx, threshold in enumerate(thresholds):
    # 构建三个模型在负例集上的预测矩阵
    # 形状为(n_samples, 3)，包含三个模型的预测
    n_samples = len(neg_predictions[0])  # 假设三个模型的负例集大小相同
    predictions_matrix = np.zeros((n_samples, 3), dtype=int)
    
    for model_idx in range(3):
        predictions_matrix[:, model_idx] = (neg_predictions[model_idx] >= threshold).astype(int)
    
    # 计算Fleiss' Kappa
    kappa = fleiss_kappa(predictions_matrix)
    overall_kappas.append(kappa)
    
    # 打印进度
    if (thresh_idx + 1) % 10 == 0 or thresh_idx == 0 or thresh_idx == len(thresholds) - 1:
        print(f"  阈值 {threshold:.3f}: Fleiss' Kappa = {kappa:.4f}")

overall_kappas = np.array(overall_kappas)

# 创建第一个图：三个模型的Recall随Threshold变化
print("\n创建第一个图：三个模型的Recall随Threshold变化...")
plt.figure(figsize=(12, 6))

# 定义颜色
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # 蓝色、橙色、绿色

# 为每个模型绘制Recall-阈值曲线
for model_idx in range(3):
    plt.plot(thresholds, model_recalls[model_idx], 
             color=colors[model_idx], 
             linewidth=2.5,
             label=f'Model {model_idx}',
             marker='',  # 不在所有点添加标记
             markersize=6)
    
    # 标记关键阈值点
    key_thresholds = [0.1, 0.3, 0.5, 0.7, 0.9]
    for thresh in key_thresholds:
        # 找到最接近的阈值索引
        thresh_idx = np.argmin(np.abs(thresholds - thresh))
        
        # 获取对应的Recall值
        recall_val = model_recalls[model_idx][thresh_idx]
        
        # 绘制标记点
        plt.scatter(thresh, recall_val, 
                   color=colors[model_idx], 
                   s=80, 
                   alpha=0.8,
                   edgecolors='white',
                   linewidth=1.5,
                   zorder=5)

# 绘制平均Recall曲线
plt.plot(thresholds, avg_recalls, 
         color='#d62728',  # 红色
         linewidth=3,
         linestyle='--',
         label='Average Recall',
         marker='',  # 不在所有点添加标记
         markersize=6)

# 添加装饰和标签
plt.xlabel('Threshold', fontsize=14, fontweight='bold')
plt.ylabel('Recall', fontsize=14, fontweight='bold')
plt.title('Recall vs. Threshold for Individual Models', fontsize=16, fontweight='bold', pad=20)

# 添加图例
plt.legend(loc='best', fontsize=12, framealpha=0.9)

# 设置网格
plt.grid(True, alpha=0.3, linestyle='--')

# 设置坐标轴范围
plt.xlim([0, 1])
plt.ylim([0, 1.05])

plt.tight_layout()
plt.savefig('recall_vs_threshold_individual_models.png', dpi=300, bbox_inches='tight')
print("图像已保存为: 'recall_vs_threshold_individual_models.png'")
plt.show()

# 创建第二个图：平均Recall和Fleiss' Kappa随Threshold变化
print("\n创建第二个图：平均Recall和Fleiss' Kappa随Threshold变化...")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

# 子图1：平均Recall vs. Threshold
ax1.plot(thresholds, avg_recalls, 
         color='#d62728',  # 红色
         linewidth=2.5,
         label='Average Recall')

# 标记关键阈值点
key_thresholds = [0.1, 0.3, 0.5, 0.7, 0.9]
for thresh in key_thresholds:
    thresh_idx = np.argmin(np.abs(thresholds - thresh))
    recall_val = avg_recalls[thresh_idx]
    ax1.scatter(thresh, recall_val, color='#d62728', s=80, alpha=0.8, edgecolors='white', linewidth=1.5, zorder=5)
    ax1.annotate(f'{recall_val:.2f}', xy=(thresh, recall_val), 
                 xytext=(0, 10), textcoords='offset points',
                 ha='center', fontsize=9, fontweight='bold')

ax1.set_ylabel('Average Recall', fontsize=14, fontweight='bold')
ax1.set_title('Average Recall vs. Threshold', fontsize=15, fontweight='bold', pad=10)
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.set_ylim([0, 1.05])
ax1.legend(loc='best', fontsize=12)

# 子图2：Fleiss' Kappa vs. Threshold
ax2.plot(thresholds, overall_kappas, 
         color='#9467bd',  # 紫色
         linewidth=2.5,
         label="Fleiss' Kappa")

# 添加Kappa解释参考线
kappa_levels = [0, 0.2, 0.4, 0.6, 0.8]
kappa_labels = ['Poor', 'Slight', 'Fair', 'Moderate', 'Substantial', 'Almost Perfect']
kappa_colors = ['gray', 'green', 'blue', 'orange', 'red']

for i, level in enumerate(kappa_levels):
    ax2.axhline(y=level, color=kappa_colors[i], linestyle=':', alpha=0.4, linewidth=1)
    # 添加标签
    ax2.text(1.02, level, f'{level}: {kappa_labels[i]}', 
             transform=ax2.get_yaxis_transform(), fontsize=9, 
             verticalalignment='center', color=kappa_colors[i], alpha=0.7)

# 标记关键阈值点
for thresh in key_thresholds:
    thresh_idx = np.argmin(np.abs(thresholds - thresh))
    kappa_val = overall_kappas[thresh_idx]
    ax2.scatter(thresh, kappa_val, color='#9467bd', s=80, alpha=0.8, edgecolors='white', linewidth=1.5, zorder=5)
    ax2.annotate(f'{kappa_val:.2f}', xy=(thresh, kappa_val), 
                 xytext=(0, 10), textcoords='offset points',
                 ha='center', fontsize=9, fontweight='bold')

ax2.set_xlabel('Threshold', fontsize=14, fontweight='bold')
ax2.set_ylabel("Fleiss' Kappa", fontsize=14, fontweight='bold')
ax2.set_title("Fleiss' Kappa vs. Threshold", fontsize=15, fontweight='bold', pad=10)
ax2.grid(True, alpha=0.3, linestyle='--')
ax2.set_ylim([-0.1, 1.05])
ax2.legend(loc='best', fontsize=12)

plt.suptitle('Average Recall and Fleiss\' Kappa vs. Threshold', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('avg_recall_kappa_vs_threshold.png', dpi=300, bbox_inches='tight')
print("图像已保存为: 'avg_recall_kappa_vs_threshold.png'")
plt.show()

# 创建第三个图：平均Recall与Fleiss' Kappa的权衡关系
print("\n创建第三个图：平均Recall与Fleiss' Kappa的权衡关系...")
plt.figure(figsize=(12, 8))

# 绘制权衡曲线
plt.plot(avg_recalls, overall_kappas, 
         color='#17becf',  # 青色
         linewidth=3,
         label='Average Recall vs. Kappa Trade-off')

# 标记关键阈值点
for thresh in key_thresholds:
    thresh_idx = np.argmin(np.abs(thresholds - thresh))
    recall_val = avg_recalls[thresh_idx]
    kappa_val = overall_kappas[thresh_idx]
    
    # 绘制标记点
    plt.scatter(recall_val, kappa_val, 
               color='#d62728',  # 红色
               s=120, 
               alpha=0.8,
               edgecolors='white',
               linewidth=2,
               zorder=5)
    
    # 添加阈值标签
    plt.annotate(f'Thresh={thresh}', 
                xy=(recall_val, kappa_val),
                xytext=(10, 10), textcoords='offset points',
                fontsize=10,
                fontweight='bold',
                color='#d62728',
                ha='left',
                va='center',
                bbox=dict(boxstyle="round,pad=0.3", 
                         facecolor='white', 
                         edgecolor='#d62728',
                         alpha=0.8),
                arrowprops=dict(arrowstyle="->", 
                               color='#d62728', 
                               alpha=0.6,
                               linewidth=1.5))

# 添加Kappa解释区域
kappa_regions = [
    (-0.1, 0, 'Poor', '#ffcccc'),
    (0, 0.2, 'Slight', '#ccffcc'),
    (0.2, 0.4, 'Fair', '#ccccff'),
    (0.4, 0.6, 'Moderate', '#ffffcc'),
    (0.6, 0.8, 'Substantial', '#ffccff'),
    (0.8, 1.1, 'Almost Perfect', '#ffebcc')
]

for y_min, y_max, label, color in kappa_regions:
    plt.axhspan(y_min, y_max, alpha=0.1, color=color)
    plt.text(1.02, (y_min + y_max) / 2, label, 
             transform=plt.gca().get_yaxis_transform(), 
             fontsize=10, verticalalignment='center',
             bbox=dict(boxstyle="round,pad=0.2", facecolor=color, alpha=0.5))

# 添加装饰和标签
plt.xlabel('Average Recall', fontsize=14, fontweight='bold')
plt.ylabel("Fleiss' Kappa", fontsize=14, fontweight='bold')
plt.title('Trade-off: Average Recall vs. Fleiss\' Kappa', fontsize=16, fontweight='bold', pad=20)

# 添加图例
plt.legend(loc='best', fontsize=12, framealpha=0.9)

# 设置网格
plt.grid(True, alpha=0.3, linestyle='--')

# 设置坐标轴范围
plt.xlim([0, 1.05])
plt.ylim([-0.1, 1.05])

# 添加说明文本
# plt.figtext(0.02, 0.02, 
#            "Note: Each point corresponds to a different threshold\nArrows show threshold values at key points",
#            fontsize=10, 
#            style='italic',
#            bbox=dict(boxstyle="round,pad=0.5", facecolor='lightyellow', alpha=0.7))

plt.tight_layout()
plt.savefig('avg_recall_vs_kappa_tradeoff.png', dpi=300, bbox_inches='tight')
print("图像已保存为: 'avg_recall_vs_kappa_tradeoff.png'")
plt.show()

# 输出关键阈值点的详细数据
print("\n=== 关键阈值点详细数据 ===")
print("Threshold | Model 0 Recall | Model 1 Recall | Model 2 Recall | Avg Recall | Fleiss' Kappa | Kappa Level")
print("-" * 110)

def interpret_kappa(kappa):
    """根据Fleiss' Kappa值返回解释"""
    if kappa < 0:
        return "Poor"
    elif kappa <= 0.2:
        return "Slight"
    elif kappa <= 0.4:
        return "Fair"
    elif kappa <= 0.6:
        return "Moderate"
    elif kappa <= 0.8:
        return "Substantial"
    else:
        return "Almost Perfect"

for thresh in key_thresholds:
    thresh_idx = np.argmin(np.abs(thresholds - thresh))
    
    recall_vals = [model_recalls[i][thresh_idx] for i in range(3)]
    avg_recall_val = avg_recalls[thresh_idx]
    kappa_val = overall_kappas[thresh_idx]
    kappa_level = interpret_kappa(kappa_val)
    
    print(f"{thresh:8.1f} | {recall_vals[0]:14.4f} | {recall_vals[1]:14.4f} | {recall_vals[2]:14.4f} | {avg_recall_val:10.4f} | {kappa_val:14.4f} | {kappa_level}")

# 计算最佳权衡点
print("\n=== 最佳权衡点分析 ===")
# 计算调和平均数作为权衡指标
# 将Kappa从[-1, 1]映射到[0, 1]以便计算
normalized_kappas = (overall_kappas + 1) / 2
harmonic_means = 2 * avg_recalls * normalized_kappas / (avg_recalls + normalized_kappas + 1e-10)

best_idx = np.argmax(harmonic_means)
best_thresh = thresholds[best_idx]
best_avg_recall = avg_recalls[best_idx]
best_kappa = overall_kappas[best_idx]
best_hmean = harmonic_means[best_idx]

print(f"最佳阈值: {best_thresh:.4f}")
print(f"对应的平均Recall: {best_avg_recall:.4f}")
print(f"对应的Fleiss' Kappa: {best_kappa:.4f} ({interpret_kappa(best_kappa)})")
print(f"调和平均数: {best_hmean:.4f}")

# 找到Recall和Kappa都较高的点
good_points = []
for i in range(len(thresholds)):
    if avg_recalls[i] > 0.7 and overall_kappas[i] > 0.4:
        good_points.append((thresholds[i], avg_recalls[i], overall_kappas[i], i))

if good_points:
    print(f"\n发现 {len(good_points)} 个Recall>0.7且Kappa>0.4的较好权衡点:")
    print("Threshold | Avg Recall | Fleiss' Kappa | Kappa Level")
    print("-" * 70)
    for thresh, rec, kap, idx in sorted(good_points, key=lambda x: x[1] + x[2], reverse=True)[:5]:  # 显示前5个
        print(f"{thresh:8.4f} | {rec:10.4f} | {kap:13.4f} | {interpret_kappa(kap)}")

# 保存详细数据到CSV
print("\n保存详细数据到CSV...")
detailed_data = []
for thresh_idx, threshold in enumerate(thresholds):
    row = {
        'threshold': threshold,
        'model_0_recall': model_recalls[0][thresh_idx],
        'model_1_recall': model_recalls[1][thresh_idx],
        'model_2_recall': model_recalls[2][thresh_idx],
        'avg_recall': avg_recalls[thresh_idx],
        'fleiss_kappa': overall_kappas[thresh_idx],
        'kappa_level': interpret_kappa(overall_kappas[thresh_idx]),
        'harmonic_mean': harmonic_means[thresh_idx] if thresh_idx < len(harmonic_means) else np.nan
    }
    detailed_data.append(row)

detailed_df = pd.DataFrame(detailed_data)
detailed_df.to_csv('recall_kappa_analysis.csv', index=False)
print("详细数据已保存到 'recall_kappa_analysis.csv'")

# 创建综合报告
print("\n=== 综合报告 ===")
print("1. 三个模型的Recall随阈值变化:")
print("   - 阈值越低，Recall越高（模型更激进）")
print("   - 阈值越高，Recall越低（模型更保守）")

print("\n2. 平均Recall与Fleiss' Kappa分析:")
print("   - Fleiss' Kappa考虑了随机一致性的影响")
print(f"   - 最佳权衡阈值: {best_thresh:.4f} (Recall={best_avg_recall:.4f}, Kappa={best_kappa:.4f})")

print("\n3. 阈值选择建议:")
print("   - 如果重视高Recall: 选择较低阈值 (~0.1-0.3)")
print("   - 如果重视模型一致性: 选择较高阈值 (~0.7-0.9)")
print(f"   - 平衡点建议: 阈值 {best_thresh:.3f}")

print("\n分析完成!")