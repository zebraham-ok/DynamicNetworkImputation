import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, roc_auc_score
import seaborn as sns
import warnings
import os
warnings.filterwarnings('ignore')

# 输出路径设置
output_path = '7models_full'
os.makedirs(output_path, exist_ok=True)

# 超参数设置
show_kappa = False  # 是否显示Fleiss' Kappa统计量，默认为False

# Set plotting style
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300
sns.set_style("whitegrid")

# Define Fleiss' Kappa calculation function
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

# Define model names and colors
model_files = ['model_predictions_egcn.npy', 'model_predictions_gru.npy', 'model_predictions_lstm.npy', 'model_predictions_wgcn.npy', 'model_predictions_seal.npy', 'model_predictions_tgat.npy', 'model_predictions_tna.npy']
model_names = ['EGCN', 'GRU', 'LSTM', 'WGCN', 'SEAL', 'TGAT', 'TNA']

model_names_dict={
    "EGCN": "EvolveGCN",
    "GRU": "node-GRU",
    "LSTM": "node-LSTM",
    "WGCN": "Window-GCN",
    "SEAL": "Temp-SEAL",
    "TGAT": "GAT-GRU",
    "TNA": "TNA"
}

model_to_color = {
    "LSTM":  "#1f77b4",  # 柔和蓝色（Matplotlib 默认色1）
    "GRU":   "#ff7f0e",  # 橙色（默认色2）
    "EGCN":  "#2ca02c",  # 深绿色（默认色3）
    "WGCN":  "#d62728",  # 红色（默认色4）
    "SEAL":  "#9467bd",  # 紫色（默认色5）
    "TGAT":  "#bfd626",
    "TNA":  "#c33bca"
}

# Initialize dictionaries to store data for each model
all_model_data = {}
all_roc_data = {}
all_best_points = {}
all_fleiss_kappa = {}  # 存储每个模型的Fleiss' Kappa

print("Loading and processing model predictions...")

# Process each model file
for file_idx, file_name in enumerate(model_files):
    print(f"\nProcessing {file_name} ({model_names[file_idx]})...")
    
    # Load predictions
    predictions_dict = np.load(file_name, allow_pickle=True).item()
    
    thresholds = predictions_dict['thresholds']
    test_predictions = predictions_dict['test_predictions']
    neg_predictions = predictions_dict['neg_predictions']
    
    print(f"  Thresholds: {len(thresholds)}")
    print(f"  Test predictions: {[len(p) for p in test_predictions]}")
    print(f"  Negative predictions: {[len(p) for p in neg_predictions]}")
    
    # Store raw data
    all_model_data[model_names[file_idx]] = {
        'thresholds': thresholds,
        'test_predictions': test_predictions,
        'neg_predictions': neg_predictions
    }
    
    # Calculate ROC curves for each of the 3 training runs
    fpr_list = []
    tpr_list = []
    auc_list = []
    best_thresholds = []
    best_fpr_tpr = []
    
    for run_idx in range(3):
        pos_scores = test_predictions[run_idx]
        neg_scores = neg_predictions[run_idx]
        
        # Create true labels and prediction scores
        y_true = np.concatenate([
            np.ones_like(pos_scores),  # Positive labels
            np.zeros_like(neg_scores)  # Negative labels
        ])
        
        y_scores = np.concatenate([
            pos_scores,  # Positive prediction scores
            neg_scores   # Negative prediction scores
        ])
        
        # Calculate ROC curve
        fpr, tpr, roc_thresholds = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        
        # Find optimal threshold (Youden's J statistic: J = tpr - fpr)
        youden_j = tpr - fpr
        best_idx = np.argmax(youden_j)
        best_threshold = roc_thresholds[best_idx]
        best_fpr = fpr[best_idx]
        best_tpr = tpr[best_idx]
        
        fpr_list.append(fpr)
        tpr_list.append(tpr)
        auc_list.append(roc_auc)
        best_thresholds.append(best_threshold)
        best_fpr_tpr.append((best_fpr, best_tpr))
        
        print(f"    Run {run_idx+1}: AUC = {roc_auc:.4f}, "
              f"Best threshold = {best_threshold:.4f} (FPR={best_fpr:.4f}, TPR={best_tpr:.4f})")
    
    # Calculate average ROC curve (interpolated at common FPR points)
    # Find the range of FPR values across all runs
    all_fpr = np.unique(np.concatenate([fpr for fpr in fpr_list]))
    
    # Interpolate TPR values at common FPR points for each run
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(3):
        mean_tpr += np.interp(all_fpr, fpr_list[i], tpr_list[i])
    
    # Calculate mean TPR and AUC
    mean_tpr /= 3
    mean_auc = auc(all_fpr, mean_tpr)
    
    # Find optimal point on average curve
    youden_j_avg = mean_tpr - all_fpr
    best_idx_avg = np.argmax(youden_j_avg)
    best_fpr_avg = all_fpr[best_idx_avg]
    best_tpr_avg = mean_tpr[best_idx_avg]
    
    # Calculate Fleiss' Kappa for this model at the average best threshold
    # 我们需要在每个运行上使用平均最佳阈值进行二值化预测
    # 首先获取平均最佳阈值
    avg_best_threshold = np.mean(best_thresholds)
    
    # 准备二值化预测的数组
    n_samples = len(y_true)  # 总样本数 = 正样本 + 负样本
    binary_predictions = np.zeros((n_samples, 3))  # 3个评估者（运行）
    
    for run_idx in range(3):
        pos_scores = test_predictions[run_idx]
        neg_scores = neg_predictions[run_idx]
        y_scores = np.concatenate([pos_scores, neg_scores])
        
        # 使用平均最佳阈值进行二值化
        binary_predictions[:, run_idx] = (y_scores >= avg_best_threshold).astype(int)
    
    # 计算Fleiss' Kappa（可选）
    kappa = fleiss_kappa(binary_predictions) if show_kappa else 0.0
    all_fleiss_kappa[model_names[file_idx]] = kappa
    
    # Store ROC data
    all_roc_data[model_names[file_idx]] = {
        'fpr': all_fpr,
        'tpr': mean_tpr,
        'auc': mean_auc,
        'fpr_list': fpr_list,
        'tpr_list': tpr_list,
        'auc_list': auc_list,
        'best_fpr': best_fpr_avg,
        'best_tpr': best_tpr_avg,
        'best_threshold_avg': avg_best_threshold,
        'best_thresholds': best_thresholds,
        'fleiss_kappa': kappa  # 添加Fleiss' Kappa
    }
    
    # Store best points with additional information
    # 计算FPR/TPR比值（注意处理TPR为0的情况）
    if best_tpr_avg > 0:
        fpr_tpr_ratio = best_fpr_avg / best_tpr_avg
    else:
        fpr_tpr_ratio = float('inf')  # 如果TPR为0，比值为无穷大
    
    all_best_points[model_names[file_idx]] = {
        'fpr': best_fpr_avg,
        'tpr': best_tpr_avg,
        'threshold': avg_best_threshold,
        'fpr_tpr_ratio': fpr_tpr_ratio,
        'fleiss_kappa': kappa
    }
    
    print(f"  Average AUC: {mean_auc:.4f}")
    print(f"  Average best threshold: {avg_best_threshold:.4f} (±{np.std(best_thresholds):.4f})")
    if show_kappa:
        print(f"  Fleiss' Kappa: {kappa:.4f}")
    print(f"  FPR/TPR ratio: {fpr_tpr_ratio:.4f}")

# Load baseline results
print("\n" + "="*60)
print("Loading baseline results...")
print("="*60)

try:
    baseline_df = pd.read_csv('edgebank_baseline_results.csv')
    print(f"Loaded baseline results with {len(baseline_df)} configurations")
    
    # 计算基线测试的最佳AUC配置
    best_baseline_idx = baseline_df['auc'].idxmax()
    best_baseline = baseline_df.loc[best_baseline_idx]
    
    print(f"Best baseline configuration:")
    print(f"  Window={best_baseline['window']}, Threshold={best_baseline['threshold']}")
    print(f"  AUC={best_baseline['auc']:.4f}, FPR={best_baseline['fpr']:.4f}, TPR={best_baseline['tpr']:.4f}")
    
except FileNotFoundError:
    print("Warning: Baseline results file not found. Skipping baseline comparison.")
    baseline_df = pd.DataFrame()

# Plot ROC curves for all models with baseline points (single plot)
print("\n" + "="*60)
print("Plotting ROC curves for all models with baseline points...")
print("="*60)

plt.figure(figsize=(8, 8))

# Plot random guess line (diagonal)
plt.plot([0, 1], [0, 1], 'k--', linewidth=1.5, alpha=0.5, label='Random Guess (AUC=0.5)')

# Plot each model's average ROC curve
for model_idx, model_name in enumerate(model_names):
    roc_data = all_roc_data[model_name]
    
    # Plot the average ROC curve
    plt.plot(roc_data['fpr'], roc_data['tpr'], 
             color=model_to_color[model_name], linewidth=3, alpha=0.8,
             label=f'{model_names_dict[model_name]} (AUC={roc_data["auc"]:.3f})')

# 创建注解文本列表
texts = []

# Mark optimal points for each model and add annotations with new information
for model_idx, model_name in enumerate(model_names):
    best_point = all_best_points[model_name]
    
    # 绘制最佳点
    plt.scatter(best_point['fpr'], best_point['tpr'], s=150, 
                color=model_to_color[model_name], 
                edgecolors='white', linewidth=2.5, zorder=5,
                marker='o')
    
    # 创建注解文本
    if np.isfinite(best_point['fpr_tpr_ratio']):
        ratio_str = f"FPR/TPR={best_point['fpr_tpr_ratio']:.3f}"
    else:
        ratio_str = "FPR/TPR=∞"
    
    if show_kappa:
        annotation_text = (f"{model_names_dict[model_name]}\n"
                          f"{ratio_str}\n"
                          f"Thresh={best_point['threshold']:.3f}\n"
                          f"κ={best_point['fleiss_kappa']:.3f}")
    else:
        annotation_text = (f"{model_names_dict[model_name]}\n"
                          f"{ratio_str}\n"
                          f"Thresh={best_point['threshold']:.3f}")
    
    # 添加注解
    txt = plt.annotate(annotation_text,
                       xy=(best_point['fpr'], best_point['tpr']),
                    #    xytext=(10, 10),
                    #    textcoords='offset points',
                       fontsize=9, 
                       fontweight='bold',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor='white',
                                 edgecolor=model_to_color[model_name], alpha=0.9),
                    )
    texts.append(txt)


from adjustText import adjust_text
adjust_text(texts, arrowprops=dict(arrowstyle="->", color='gray', lw=0.5))

# Add baseline points if available
if not baseline_df.empty:
    # Define shapes for different window sizes
    window_shapes = {
        2: 'o',   # circle
        4: 's',   # square
        8: '^',   # triangle up
        16: 'D'   # diamond
    }
    
    # Define colors for different thresholds (using a colormap)
    threshold_values = sorted(baseline_df['threshold'].unique())
    threshold_cmap = plt.cm.plasma  # Different colormap for thresholds
    
    # Normalize threshold values for coloring
    norm = plt.Normalize(vmin=min(threshold_values), vmax=max(threshold_values))
    
    # Plot each baseline configuration
    for idx, row in baseline_df.iterrows():
        shape = window_shapes.get(row['window'], 'o')
        color = threshold_cmap(norm(row['threshold']))
        
        # Plot baseline point
        plt.scatter(row['fpr'], row['tpr'], 
                   s=80, color=color, marker=shape,
                   edgecolors='white', linewidth=1, zorder=4,
                   alpha=0.8)
    
    # Create custom legend for baseline points (inside the plot)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    
    # Create a combined legend for baseline inside the plot
    baseline_legend_elements = []
    
    # Add window size shapes
    for window, shape in window_shapes.items():
        baseline_legend_elements.append(Line2D([0], [0], 
                                             marker=shape, 
                                             color='w',
                                             markerfacecolor='gray',
                                             markersize=8,
                                             label=f'W={window}',
                                             markeredgecolor='k',
                                             markeredgewidth=0.5))
    
    # Add threshold colors
    for threshold in threshold_values:
        color = threshold_cmap(norm(threshold))
        baseline_legend_elements.append(Patch(facecolor=color, 
                                            edgecolor='k',
                                            alpha=0.8,
                                            label=f'T={threshold}'))
    
    # Mark best baseline point (star shape)
    plt.scatter(best_baseline['fpr'], best_baseline['tpr'], 
               s=200, color='red', marker='*',
               edgecolors='white', linewidth=2, zorder=6,
               label=f'Best EdgeBank (AUC={best_baseline["auc"]:.3f})')
    
    # Add baseline legend inside the plot (top right)
    baseline_legend = plt.legend(handles=baseline_legend_elements, 
                                title="EdgeBank\n(W=Window, T=Threshold)",
                                loc='upper left',
                                fontsize=9,
                                framealpha=0.9,
                                title_fontsize=9)
    
    # Add the baseline legend to the plot
    plt.gca().add_artist(baseline_legend)
    
    # Annotate best baseline point
    # 为基线点也计算FPR/TPR比值
    if best_baseline['tpr'] > 0:
        baseline_ratio = best_baseline['fpr'] / best_baseline['tpr']
        ratio_str = f"FPR/TPR={baseline_ratio:.3f}"
    else:
        ratio_str = "FPR/TPR=∞"
    
    baseline_annotation = (f'Best EdgeBank\n'
                          f'(W{int(best_baseline["window"])},T{int(best_baseline["threshold"])})\n'
                          f'{ratio_str}\n'
                          f"AUC={best_baseline['auc']:.3f}")
    
    plt.annotate(baseline_annotation,
                xy=(best_baseline['fpr'], best_baseline['tpr']),
                xytext=(15, 15),
                textcoords='offset points',
                fontsize=9, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', 
                         edgecolor='red', alpha=0.9),
                arrowprops=dict(arrowstyle="->", color='red', 
                              linewidth=1.5))

# Add main legend (for neural models and random guess)
plt.xlabel('False Positive Rate (FPR)', fontsize=14, fontweight='bold')
plt.ylabel('True Positive Rate (TPR)', fontsize=14, fontweight='bold')
plt.title('ROC Curves: Models vs EdgeBank Baseline', fontsize=16, fontweight='bold', pad=15)

# Position main legend in lower right
plt.legend(loc='lower right', fontsize=11, framealpha=0.9)

# Add grid
plt.grid(True, alpha=0.3, linestyle='--')
plt.xlim([-0.02, 1.02])
plt.ylim([-0.02, 1.02])

plt.tight_layout()
plt.savefig(os.path.join(output_path, 'model_comparison_with_baseline.png'), dpi=300, bbox_inches='tight')
print(f"\nImage saved as: '{output_path}/model_comparison_with_baseline.png'")
plt.show()

# Print comprehensive summary including baseline
print("\n" + "="*80)
print("MODEL PERFORMANCE SUMMARY (WITH BASELINE)")
print("="*80)

print(f"\n{'Model':<12} {'Avg AUC':<10} {'Std AUC':<10} {'Best Threshold':<15} {'FPR/TPR':<12}{'Fleiss κ':<12 if show_kappa else ''}")
header_line = "-" * (12 + 10 + 10 + 15 + 12 + (12 if show_kappa else 0))
print(header_line)

for model_name in model_names:
    roc_data = all_roc_data[model_name]
    best_point = all_best_points[model_name]
    
    # 格式化FPR/TPR比值
    if np.isfinite(best_point['fpr_tpr_ratio']):
        ratio_str = f"{best_point['fpr_tpr_ratio']:.4f}"
    else:
        ratio_str = "∞"
    
    if show_kappa:
        print(f"{model_names_dict[model_name]:<12} "
              f"{roc_data['auc']:<10.4f} "
              f"{np.std(roc_data['auc_list']):<10.4f} "
              f"{best_point['threshold']:<15.4f} "
              f"{ratio_str:<12} "
              f"{best_point['fleiss_kappa']:<12.4f}")
    else:
        print(f"{model_names_dict[model_name]:<12} "
              f"{roc_data['auc']:<10.4f} "
              f"{np.std(roc_data['auc_list']):<10.4f} "
              f"{best_point['threshold']:<15.4f} "
              f"{ratio_str}")

# Print baseline summary
if not baseline_df.empty:
    print("\n" + "-" * 85)
    print("EDGEBANK BASELINE SUMMARY")
    print("-" * 85)
    
    print(f"{'Config':<15} {'AUC':<10} {'FPR':<10} {'TPR':<10} {'FPR/TPR':<12} {'Precision':<12} {'Recall':<10}")
    print("-" * 85)
    
    # Sort by AUC
    baseline_df_sorted = baseline_df.sort_values('auc', ascending=False)
    
    for idx, row in baseline_df_sorted.iterrows():
        config_label = f"W{int(row['window'])}-T{int(row['threshold'])}"
        
        # 计算FPR/TPR比值
        if row['tpr'] > 0:
            fpr_tpr_ratio = row['fpr'] / row['tpr']
            ratio_str = f"{fpr_tpr_ratio:.4f}"
        else:
            ratio_str = "∞"
        
        print(f"{config_label:<15} "
              f"{row['auc']:<10.4f} "
              f"{row['fpr']:<10.4f} "
              f"{row['tpr']:<10.4f} "
              f"{ratio_str:<12} "
              f"{row['precision']:<12.4f} "
              f"{row['recall']:<10.4f}")

# Save combined performance summary
print("\n" + "="*60)
print("Saving Combined Performance Data")
print("="*60)

# Save model performance summary with baseline
summary_data = []
for model_name in model_names:
    roc_data = all_roc_data[model_name]
    best_point = all_best_points[model_name]
    
    record = {
        'model': model_names_dict[model_name],
        'model_type': 'neural',
        'avg_auc': roc_data['auc'],
        'run1_auc': roc_data['auc_list'][0],
        'run2_auc': roc_data['auc_list'][1],
        'run3_auc': roc_data['auc_list'][2],
        'auc_std': np.std(roc_data['auc_list']),
        'best_fpr': best_point['fpr'],
        'best_tpr': best_point['tpr'],
        'fpr_tpr_ratio': best_point['fpr_tpr_ratio'] if np.isfinite(best_point['fpr_tpr_ratio']) else float('inf'),
        'best_threshold': best_point['threshold'],
        'youden_index': best_point['tpr'] - best_point['fpr']
    }
    if show_kappa:
        record['fleiss_kappa'] = best_point['fleiss_kappa']
    summary_data.append(record)

# Add baseline configurations
if not baseline_df.empty:
    for idx, row in baseline_df.iterrows():
        # 计算FPR/TPR比值
        if row['tpr'] > 0:
            fpr_tpr_ratio = row['fpr'] / row['tpr']
        else:
            fpr_tpr_ratio = float('inf')
        
        record = {
            'model': f"EdgeBank-W{int(row['window'])}-T{int(row['threshold'])}",
            'model_type': 'baseline',
            'avg_auc': row['auc'],
            'run1_auc': row['auc'],
            'run2_auc': row['auc'],
            'run3_auc': row['auc'],
            'auc_std': 0,
            'best_fpr': row['fpr'],
            'best_tpr': row['tpr'],
            'fpr_tpr_ratio': fpr_tpr_ratio,
            'best_threshold': row['threshold'],
            'youden_index': row['tpr'] - row['fpr']
        }
        if show_kappa:
            record['fleiss_kappa'] = np.nan  # 基线没有Fleiss' Kappa
        summary_data.append(record)

summary_df = pd.DataFrame(summary_data)
summary_df.to_csv(os.path.join(output_path, 'all_models_performance_summary.csv'), index=False)
print(f"Combined performance summary saved to '{output_path}/all_models_performance_summary.csv'")

# Save detailed comparison data
comparison_data = []
target_fprs = [0.01, 0.05, 0.1, 0.2, 0.3]

for target_fpr in target_fprs:
    row = {'fpr_target': target_fpr}
    
    # Add neural models
    for model_name in model_names:
        roc_data = all_roc_data[model_name]
        idx = np.argmin(np.abs(roc_data['fpr'] - target_fpr))
        row[f'{model_name.lower()}_tpr'] = roc_data['tpr'][idx]
    
    # Add baseline (use the best baseline for comparison)
    if not baseline_df.empty:
        # Find baseline configuration closest to target FPR
        baseline_idx = np.argmin(np.abs(baseline_df['fpr'] - target_fpr))
        row['baseline_tpr'] = baseline_df.iloc[baseline_idx]['tpr']
        row['baseline_window'] = baseline_df.iloc[baseline_idx]['window']
        row['baseline_threshold'] = baseline_df.iloc[baseline_idx]['threshold']
    
    comparison_data.append(row)

comparison_df = pd.DataFrame(comparison_data)
comparison_df.to_csv(os.path.join(output_path, 'fpr_comparison_with_baseline.csv'), index=False)
print(f"FPR comparison data saved to '{output_path}/fpr_comparison_with_baseline.csv'")

print("\nAnalysis completed successfully!")