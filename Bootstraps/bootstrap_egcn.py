from Data.company_dataset import create_datasets, build_static_graph, CompanySupplyDataset
from Training.train_egcn import *
from Models.egcn import EGCN_PyG, EGCN_PyG_Vectorized
from Data.company_dataset import *
import os
import pandas as pd
num_of_model=3

save_dir="bootstrap"

def extract_positve_data(data_loader:CompanySupplyDataset):
    positive_data=[]
    for link_indices, current_time, label in tqdm(data_loader, total=len(data_loader)):
        if label.item():
            link_indices_list=link_indices.cpu().tolist()
            link_indices_list.append(current_time.item())
            positive_data.append(link_indices_list)
        # else:
        #     print(label.item())
    return positive_data

for i in range(num_of_model):
    torch.manual_seed(i)
    np.random.seed(i)
    
    # 参数设置
    static_hidden_dim = 128
    dynamic_hidden_dim = 64
    batch_size = 128
    
    # 创建数据加载器
    full_dataset, train_dataset, test_dataset = create_datasets(
        negative_ratio=1,
        train_ratio=0.8,
        toy_mode=False,
        random_state=i  # 使用序号作为随机种子
    )

    train_positive=extract_positve_data(train_dataset)
    pd.DataFrame(train_positive, columns=["source", "target", "year"]).to_csv(os.path.join(save_dir, f"train_loader_{i}.csv"))
    test_positive=extract_positve_data(test_dataset)
    pd.DataFrame(test_positive, columns=["source", "target", "year"]).to_csv(os.path.join(save_dir, f"test_loader_{i}.csv"))
    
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
    
    # 获取静态图数据
    dynamic_data = build_static_graph(full_set=full_dataset, edge_info_dataset=train_dataset)
    torch.save(dynamic_data, os.path.join(save_dir, f"dynamic_data_{i}.pyg"))
    node_feat_dim = dynamic_data.x.size(1)
    # 获取时间步列表（从数据中提取）
    time_steps = sorted(dynamic_data.edge_time.unique().tolist())
    
    # 创建模型 - 现在将static_data传入模型
    model = EGCN_PyG_Vectorized(
        dynamic_data=dynamic_data,
        hidden_dims=[node_feat_dim, 128, 64],  # 输入层、隐藏层、输出层
        activation=nn.ReLU(),
        num_gru_layers=2,  # 对应 GRCU 层数
        dropout=0.3,
        time_steps=time_steps,  # 明确传入时间步
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    
    # 创建训练器
    trainer = EGCN_Trainer(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        use_tensorboard=True,
        log_dir=f'runs/egcn_bootstrap_{i}'  # 不同的日志目录
    )
    
    # 开始训练
    trainer.train(
        num_epochs=60,
        save_path=f'best_egcn_model_{i}.pth',  # 不同的保存路径
        patience=10
    )