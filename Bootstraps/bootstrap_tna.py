from Data.company_dataset import create_datasets, build_static_graph, CompanySupplyDataset
from Training.train_tna import *
import os
import pandas as pd
num_of_model=3

# torch.backends.cudnn.benchmark = True
# # 禁用 TF32（恢复到严格 FP32 行为）
# torch.backends.cuda.matmul.allow_tf32 = False
# torch.backends.cudnn.allow_tf32 = False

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
    # static_hidden_dim = 128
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
    
    # 创建模型 - 现在将static_data传入模型
    # model = BiGRUImputation(
    #     dynamic_data=dynamic_data,
    #     static_hidden_dim=static_hidden_dim,
    #     dynamic_hidden_dim=dynamic_hidden_dim,
    #     num_gcn_layers=2,
    #     num_rnn_layers=3,  # 增加了一层GRU（为了与EvolveGCN形成有效的对比）
    #     dropout=0.3
    # )

    model = TNAImputation(dynamic_data, 
                 block_hidden_dims=[32, 16],  # 每个TNA块的输出维度
                 num_tna_blocks=2,           # TNA块的数量
                 # gru_bidirectional=True,      # 双向GRU
                 # dynamic_hidden_dim=dynamic_hidden_dim, # 双向GRU的隐藏层维度
                 mlp_hidden_dims=[256, 128],  # MLP预测头的隐藏层维度
                 dropout=0.3,
                 time_steps=list(range(2013, 2026)),
                 use_layer_norm=True,         # 是否使用层归一化
                 use_skip_connections=True,   # 是否使用跳跃连接
            )
    
    # 创建训练器
    trainer = DynamicGraphTrainer(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        # device='cpu',
        use_tensorboard=True
    )
    
    # 开始训练
    trainer.train(
        num_epochs=60,
        save_path=os.path.join(save_dir, f'best_dynamic_graph_model_{i}.pth'),
        patience=5
    )