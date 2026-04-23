import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import precision_score, recall_score
import numpy as np
from tqdm import tqdm
from Models.tempseal import SEALWithTemporalWeighting
from Data.company_dataset import create_dataloaders
from torch.utils.tensorboard import SummaryWriter  # 新增导入

class SEALTrainer:
    def __init__(self, model:SEALWithTemporalWeighting, static_data, train_loader, test_loader, 
                 device='cuda' if torch.cuda.is_available() else 'cpu', log_dir='runs/seal_experiment', use_tensorboard=True):
        self.model = model.to(device)
        self.static_data = static_data.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        
        # 优化器和损失函数
        self.optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        self.criterion = nn.BCELoss()
        
        # TensorBoard 日志
        self.use_tensorboard=use_tensorboard
        if use_tensorboard:
            self.writer = SummaryWriter(log_dir=log_dir)
        self.global_train_step = 0
        self.global_test_step = 0
    
    def compute_metrics(self, predictions, labels, threshold=0.5):
        """计算精确率和召回率"""
        binary_predictions = (predictions > threshold).float()
        labels_np = labels.cpu().numpy()
        predictions_np = binary_predictions.cpu().numpy()
        
        if len(np.unique(predictions_np)) == 1 or len(np.unique(labels_np)) == 1:
            precision = precision_score(labels_np, predictions_np, zero_division=0)
            recall = recall_score(labels_np, predictions_np, zero_division=0)
        else:
            precision = precision_score(labels_np, predictions_np)
            recall = recall_score(labels_np, predictions_np)
        
        return precision, recall

    def train_epoch(self, epoch, save_path):
        self.model.train()
        total_loss = 0
        all_predictions = []
        all_labels = []
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1} Training')
        
        for batch_idx, (link_indices, current_times, labels) in enumerate(pbar):
            link_indices = link_indices.to(self.device)
            current_times = current_times.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            predictions = self.model(self.static_data, link_indices, current_times)
            if len(predictions)<=1:
                print("返回结果长度不足1，训练终止")
                break
            loss = self.criterion(predictions, labels)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            all_predictions.append(predictions.detach())
            all_labels.append(labels.detach())
            
            # 每10个batch记录到TensorBoard并打印
            if (batch_idx + 1) % 10 == 0:
                batch_predictions = torch.cat(all_predictions[-10:])
                batch_labels = torch.cat(all_labels[-10:])
                precision, recall = self.compute_metrics(batch_predictions, batch_labels)
                
                print(f'Epoch {epoch+1}, Batch {batch_idx+1}: '
                      f'Loss: {loss.item():.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}')
                
                # === TensorBoard 记录 ===
                if self.use_tensorboard:
                    self.writer.add_scalar('Train/Batch_Loss', loss.item(), self.global_train_step)
                    self.writer.add_scalar('Train/Batch_Precision', precision, self.global_train_step)
                    self.writer.add_scalar('Train/Batch_Recall', recall, self.global_train_step)
                    self.global_train_step += 1
            
            if (batch_idx + 1) % 100 == 0:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'train_loss': loss.item(),
                    'train_precision': precision,
                    'train_recall': recall
                }, save_path.split(".")[0]+f"_ep_{epoch}.pth")
                print(f"保存检查点模型，测试集精确率: {precision:.4f}")
        
        all_predictions = torch.cat(all_predictions)
        all_labels = torch.cat(all_labels)
        avg_loss = total_loss / len(self.train_loader)
        precision, recall = self.compute_metrics(all_predictions, all_labels)
        
        # === 记录 epoch 级别指标 ===
        if self.use_tensorboard:
            self.writer.add_scalar('Train/Epoch_Loss', avg_loss, epoch)
            self.writer.add_scalar('Train/Epoch_Precision', precision, epoch)
            self.writer.add_scalar('Train/Epoch_Recall', recall, epoch)
        
        return avg_loss, precision, recall

    def evaluate(self, epoch):
        self.model.eval()
        total_loss = 0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            pbar = tqdm(self.test_loader, desc=f'Epoch {epoch+1} Testing')
            
            for batch_idx, (link_indices, current_times, labels) in enumerate(pbar):
                link_indices = link_indices.to(self.device)
                current_times = current_times.to(self.device)
                labels = labels.to(self.device)
                
                predictions = self.model(self.static_data, link_indices, current_times)
                loss = self.criterion(predictions, labels)
                total_loss += loss.item()
                
                all_predictions.append(predictions)
                all_labels.append(labels)
                
                if (batch_idx + 1) % 10 == 0:
                    batch_predictions = torch.cat(all_predictions[-10:])
                    batch_labels = torch.cat(all_labels[-10:])
                    precision, recall = self.compute_metrics(batch_predictions, batch_labels)
                    
                    # === TensorBoard 记录测试 batch 指标（可选）===
                    if self.use_tensorboard:
                        self.writer.add_scalar('Test/Batch_Loss', loss.item(), self.global_test_step)
                        self.writer.add_scalar('Test/Batch_Precision', precision, self.global_test_step)
                        self.writer.add_scalar('Test/Batch_Recall', recall, self.global_test_step)
                        self.global_test_step += 1
        
        all_predictions = torch.cat(all_predictions)
        all_labels = torch.cat(all_labels)
        avg_loss = total_loss / len(self.test_loader)
        precision, recall = self.compute_metrics(all_predictions, all_labels)
        
        # === 记录 epoch 级别测试指标 ===
        if self.use_tensorboard:
            self.writer.add_scalar('Test/Epoch_Loss', avg_loss, epoch)
            self.writer.add_scalar('Test/Epoch_Precision', precision, epoch)
            self.writer.add_scalar('Test/Epoch_Recall', recall, epoch)
        
        return avg_loss, precision, recall

    def train(self, num_epochs, save_path='best_model.pth'):
        best_precision = 0
        
        print("开始训练...")
        print(f"设备: {self.device}")
        print(f"训练样本数: {len(self.train_loader.dataset)}")
        print(f"测试样本数: {len(self.test_loader.dataset)}")
        print("-" * 60)
        
        try:
            for epoch in range(num_epochs):
                train_loss, train_precision, train_recall = self.train_epoch(epoch, save_path=save_path)
                test_loss, test_precision, test_recall = self.evaluate(epoch)
                
                print(f"\nEpoch {epoch+1} 总结:")
                print(f"训练 - Loss: {train_loss:.4f}, Precision: {train_precision:.4f}, Recall: {train_recall:.4f}")
                print(f"测试 - Loss: {test_loss:.4f}, Precision: {test_precision:.4f}, Recall: {test_recall:.4f}")
                print("-" * 60)
                
                if test_precision > best_precision:
                    best_precision = test_precision
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'train_loss': train_loss,
                        'test_precision': test_precision,
                        'test_recall': test_recall
                    }, save_path)
                    print(f"保存最佳模型，测试集精确率: {test_precision:.4f}")
        finally:
            if self.use_tensorboard:
                self.writer.close()  # 确保关闭 writer
        
        print("\n训练完成!")
        print(f"最佳测试集精确率: {best_precision:.4f}")

# 使用示例
if __name__=="__main__":
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    batch_size = 8
    
    static_data, train_loader, test_loader = create_dataloaders(
        negative_ratio=1,
        embedding_name="company_embedding",
        batch_size=batch_size,
        train_ratio=0.8,
        toy_mode=True
    )
    
    # 创建模型
    num_features = static_data.x.shape[1]  # 节点特征维度
    hidden_dim = 128
    k_hop = 2
    
    model = SEALWithTemporalWeighting(
        num_features=num_features,
        hidden_dim=hidden_dim,
        k_hop=k_hop,
        batch_size=batch_size
    )
    
    # 创建训练器
    trainer = SEALTrainer(
        model=model,
        static_data=static_data,
        train_loader=train_loader,
        test_loader=test_loader,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        use_tensorboard=True
    )
    
    # 开始训练
    history = trainer.train(
        num_epochs=2,
        save_path='best_seal_model.pth'
    )
