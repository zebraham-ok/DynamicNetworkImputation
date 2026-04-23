from Data.company_dataset_wgcn import *
from Training.train_wgcn import *
import os
import pandas as pd
num_of_model=3

save_dir="bootstrap"

def extract_positve_data(data_loader:CompanySupplyDataset):
    positive_data=[]
    for features, label, source_id, target_id, year in tqdm(data_loader, total=len(data_loader)):
        if label.item():
            positive_data.append([source_id, target_id, year])
        # else:
        #     print(label.item())
    return positive_data

for i in range(num_of_model):
    torch.manual_seed(i)
    np.random.seed(i)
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
        val_subset=test_dataset,                 # 直接使用验证集
        num_epochs=5,
        batch_size=128,
        ssl_weight=0.3,
        save_dir=os.path.join(save_dir, f'best_dynamic_graph_model_{i}.pth')
    )