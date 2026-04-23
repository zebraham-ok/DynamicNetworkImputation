from Models.nodegru import *
from torch_geometric.data import Data, Batch
from Data.neo4j_SPLC import Neo4jClient
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
plt.rcParams['font.sans-serif'] = ['SimHei'] # 指定默认字体为黑体
plt.rcParams['axes.unicode_minus'] = False # 解决保存图像是负号'-'显示为方

import logging
logging.getLogger("neo4j").setLevel(logging.ERROR)
logging.getLogger("urllib3").setLevel(logging.ERROR)

neo4j_client=Neo4jClient()

def load_and_predict_multiple_social_temporal(
        company_pairs, 
        model:BiLstmImputation, 
        neo4j2pyg_mapping: dict, 
        year_list=list(range(2013, 2026)),
        mode="name"
    ):
    """
    加载训练好的SocialTemporalGCN模型并对多个公司对在不同年份的供应关系进行预测和比较
    
    Args:
        company_pairs: 公司对列表，格式为 [(source_company, target_company), ...]
        model: 训练好的SocialTemporalGCN模型
        graph_data: 时序图数据
        year_list: 要预测的年份列表
        plot: 是否进行绘图（默认会进行绘制）
        mode: 可以选择"name"或者"id"，即直接传入neo4j_id
    """
    
    # 确保模型在评估模式
    model.eval()
    
    # -------------------------------
    # 获取公司节点ID的函数
    # -------------------------------
    def get_company_node_id(company_name, neo4j2pyg_mapping:dict):
        """通过公司名称获取节点ID，需要传入id转换字典"""
        
        result=neo4j_client.execute_query("match (n:Company {name: $name}) return id(n) as id", parameters={"name": company_name})
        if result:
            neo4j_id=result[0]["id"]
        else:
            raise ValueError(f"公司 '{company_name}' 无法在Neo4j中查到")
        
        node_id=neo4j2pyg_mapping.get(neo4j_id)
        if node_id is not None:
            return node_id
        else:
            raise ValueError(f"公司 '{company_name}' 的节点ID不存在")
    
    # -------------------------------
    # 为每个公司对进行预测
    # -------------------------------
    all_predictions = {}
    
    for i, (source_company, target_company) in enumerate(tqdm(company_pairs, total=len(company_pairs))):
        # print(f"\n处理公司对 {i+1}/{len(company_pairs)}: {source_company} -> {target_company}")
        
        # try:
            if mode=="name":
                # 获取源公司和目标公司的节点ID
                source_node_id = get_company_node_id(source_company, neo4j2pyg_mapping)
                target_node_id = get_company_node_id(target_company, neo4j2pyg_mapping)
            elif mode=="id":  # 为什么这里不进行neo4j-pyg id的转换？
                source_node_id=source_company
                target_node_id=target_company
            else:
                raise ValueError(f"mode {mode} is not allowed, use 'name' or 'id'")
            
            with torch.no_grad():
                # 准备输入数据
                link_indices = torch.tensor([[source_node_id, target_node_id]]*len(year_list), device=model.device)
                current_times = torch.tensor([year_list], dtype=torch.long, device=model.device).reshape(-1,1)
                
                # print(link_indices.device, current_times.device)
                # 使用模型进行预测
                scores = model(link_indices, current_times)
                
                # 将分数转换为概率
                predictions = torch.sigmoid(scores)
            
            all_predictions[(source_company, target_company)] = predictions.cpu().tolist()
            # print(f"✓ 完成预测: {source_company} -> {target_company}")
            
        # except Exception as e:
        #     print(f"✗ 处理失败: {source_company} -> {target_company}, 错误: {e}")
        #     continue
    
    # -------------------------------
    # 可视化所有公司对的预测结果
    # -------------------------------
    if not all_predictions:
        print("没有成功预测的公司对")
        return {}
    
    # print(all_predictions)
    return all_predictions
    
def plot_predictions(all_predictions, year_list=list(range(2013, 2026)), 
                     top_n=1.0, mark_real:Neo4jClient|None=None, save_dir=""):
    """
    绘制预测结果，可选择仅展示平均得分前n比例的线，并突出显示实际存在的边
    
    Args:
        all_predictions: 预测结果字典，格式为 {(source, target): [prob1, prob2, ...]}
        year_list: 年份列表
        top_n: 展示前n个公司对，如果是小数则表示比例，整数表示具体数量
        mark_real: Neo4jClient实例，用于检查实际存在的边
    """
    plt.figure(figsize=(14, 8))
    
    # 查询实际存在的边
    existing_edges = set()
    if mark_real:
        check_existence = mark_real.execute_query("""
                match (n:Company)-[r:Supply]->(m:Company)
                where n.name in $suppliers and m.name in $customers
                return n.name as supplier, m.name as customer, r.year as year
                """, parameters={
                    "suppliers": [pair[0] for pair in all_predictions.keys()],
                    "customers": [pair[1] for pair in all_predictions.keys()]
                })
        
        for record in check_existence:
            supplier = record['supplier']
            customer = record['customer']
            year = record['year']
            existing_edges.add((supplier, customer, year))
        print(f"在数据库中找到了 {len(existing_edges)} 条实际存在的边")
    
    # 定义颜色循环
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h']
    
    # 计算每个公司对的平均得分
    company_scores = []
    for (source, target), predictions in all_predictions.items():
        avg_score = np.mean(predictions)
        company_scores.append(((source, target), predictions, avg_score))
    
    # 按平均得分降序排序
    company_scores.sort(key=lambda x: x[2], reverse=True)
    # print(company_scores)
    
    # 选择前n个公司对
    if top_n <= 1:
        n_to_show = max(1, int(len(company_scores) * top_n))
    else:
        n_to_show = min(top_n, len(company_scores))
    selected_companies = company_scores[:n_to_show]
    
    # 找出所有实际存在的公司对（无论是否在top_n中）
    existing_companies = set()
    for (source, target, year) in existing_edges:
        existing_companies.add((source, target))
    
    # 确保所有实际存在的公司对都被包含在绘图中
    all_companies_to_plot = set([(source, target) for (source, target), _, _ in selected_companies])
    for company_pair in existing_companies:
        if company_pair not in all_companies_to_plot:
            # 找到这个公司对的预测数据
            for (source, target), predictions, avg_score in company_scores:
                if (source, target) == company_pair:
                    selected_companies.append(((source, target), predictions, avg_score))
                    all_companies_to_plot.add(company_pair)
                    break
    
    print(f"总共有 {len(company_scores)} 个公司对，展示平均得分前 {n_to_show} 个，加上 {len(existing_companies)} 个实际存在的公司对")
    
    # 绘制选中的公司对的预测曲线
    for i, ((source, target), predictions, avg_score) in enumerate(selected_companies):
        color = colors[i % len(colors)]
        marker = markers[i % len(markers)]
        
        # 检查这个公司对是否实际存在
        has_existing_edges = any((source, target, year) in existing_edges for year in year_list)
        
        # 设置标签 - 实际存在的公司对添加特殊标记
        if has_existing_edges:
            label = f'{source} → {target} (avg: {avg_score:.3f}) ★'
            line_style = '-'  # 实线
            line_width = 2.5  # 更粗的线
            alpha = 1.0  # 不透明
        else:
            label = f'{source} → {target} (avg: {avg_score:.3f})'
            line_style = '--'  # 虚线
            line_width = 2  # 正常线宽
            alpha = 0.7  # 半透明
        
        # 绘制主要曲线
        plt.plot(year_list, predictions, color=color, marker=marker, 
                linewidth=line_width, markersize=6, label=label, alpha=alpha,
                linestyle=line_style)
        
        # 检查并突出显示实际存在的边
        if mark_real and has_existing_edges:
            existing_points_x = []
            existing_points_y = []
            for j, year in enumerate(year_list):
                if (source, target, year) in existing_edges:
                    existing_points_x.append(year)
                    existing_points_y.append(predictions[j])
            
            # 如果存在实际边，用更大的标记和黑色边框突出显示
            if existing_points_x:
                plt.scatter(existing_points_x, existing_points_y, 
                           color=color, marker=marker, s=150, 
                           edgecolors='black', linewidth=2, zorder=5)
        
        # 只标注极值点
        max_idx = np.argmax(predictions)
        min_idx = np.argmin(predictions)
        for idx in [max_idx, min_idx]:
            plt.annotate(f'{predictions[idx]:.3f}', 
                        (year_list[idx], predictions[idx]), 
                        textcoords="offset points", xytext=(0,8), 
                        ha='center', fontsize=8, alpha=0.7)
    
    # 图表美化
    plt.xlabel('年份', fontsize=12)
    plt.ylabel('供应关系概率', fontsize=12)
    
    # 标题
    if top_n <= 1:
        ratio_percent = top_n * 100
        title = f'平均得分前{ratio_percent:.0f}%公司对的供应关系预测 (SocialTemporalGCN模型)'
    else:
        title = f'平均得分前{top_n}个公司对的供应关系预测 (SocialTemporalGCN模型)'
    
    if mark_real:
        title += ' - ★标记的为实际存在的边'
    
    plt.title(title, fontsize=14, fontweight='bold')
    
    plt.grid(True, alpha=0.3)
    
    # 调整图例位置和大小
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', 
               borderaxespad=0., fontsize=8, ncol=1)
    
    # 调整布局以适应图例
    plt.tight_layout()
    
    if save_dir:
        plt.savefig(save_dir)
    else:
        plt.show()
    
    # 返回实际存在的边信息，便于进一步分析
    edge_info = {
        'all_predictions': all_predictions,
        'existing_edges': existing_edges,
        'selected_companies': selected_companies
    }
    
    return edge_info

if __name__=="__main__":
    from Data.neo4j_SPLC import Neo4jClient
    # from Neo4jHost import get_remote_driver
    neo4j_host=Neo4jClient()
    import os
    # from DualSeal import SEALWithTemporalWeighting
    import torch
    from Data.company_dataset import CompanySupplyDataset, build_static_graph
    
    company_supply_dataset = CompanySupplyDataset(negative_ratio=0)  # 在推理时，我们仅使用正例，因此可以跳过负例生成
    dynamic_data=build_static_graph(full_set=company_supply_dataset, edge_info_dataset=company_supply_dataset)
    dynamic_data.to('cuda' if torch.cuda.is_available() else 'cpu')
    
    num_features = dynamic_data.x.shape[1]  # 节点特征维度
    static_hidden_dim = 128
    dynamic_hidden_dim = 64
    k_hop = 2
    batch_size=8
    
    model = BiGRUImputation(
        dynamic_data=dynamic_data,
        static_hidden_dim=static_hidden_dim,
        dynamic_hidden_dim=dynamic_hidden_dim,
        num_gcn_layers=2,
        num_rnn_layers=3,  # 目前只设置了一层LSTM
        dropout=0.3,
        # device='cpu'
    )

    # model.load_state_dict(torch.load(r'model_doc\best_social_temporal_model_5ep_2nd_trail.pth'))
    # model.load_state_dict(torch.load(r'model_doc\best_social_temporal_model_5ep_fix_train.pth'))
    training_doc=torch.load(r'model_doc\best_dynamic_graph_model_0.pth')
    model_state_dict=training_doc.get("model_state_dict")
    epoch=training_doc.get("epoch")
    train_precision=training_doc.get("train_precision")
    train_recall=training_doc.get("train_recall")
    print(f"原模型训练了{epoch}个epoch，Precision：{train_precision}，Recall：{train_recall}")
    
    model.load_state_dict(model_state_dict)
    model.eval()
    
    # 先来尝试一下，发掘主要人工智能企业的显卡来源

    # software_records=neo4j_host.execute_query("match (n:Company)<-[r:Supply]-(m:Company) where n.industry_1st='服务业应用' and (n.industry_2nd='人工智能' or n.industry_2nd='互联网') return n.name as name, count(m) as num_corp, n.company_embedding as embedding order by num_corp desc")

    # gpu_records=neo4j_host.execute_query("match (n:Company)-[r:Supply]->(m:Company) where n.category_3rd='中央处理器' return n.name as name, count(m) as num_corp, n.company_embedding as embedding order by num_corp desc")
    
    euv_records=neo4j_host.execute_query("match (n:Company)-[r:Supply]->(m:Company) where n.industry_2nd='涂胶显影设备' return n.name as name, count(m) as num_corp, n.company_embedding as embedding order by num_corp desc")

    fab_records=neo4j_host.execute_query("match (n:Company)-[r:Supply]->(m:Company) where m.industry_1st='芯片制造' return m.name as name, count(m) as num_corp, m.company_embedding as embedding order by num_corp desc")

    print('Record Counts: ', len(euv_records), len(fab_records))
    
    for c_record in fab_records[:10]:
        name=c_record["name"]
        embedding=c_record["embedding"]
        num_supplier=c_record["num_corp"]
        
        if num_supplier<10:
            break
        
        company_pairs=[(s_record["name"], name) for s_record in euv_records[:20]]
        
        prediction=load_and_predict_multiple_social_temporal(company_pairs, model, neo4j2pyg_mapping=company_supply_dataset.node_mapping)
        
        plot_predictions(prediction, top_n=7,mark_real=neo4j_host, save_dir=os.path.join("predict_fig", name))
        # break