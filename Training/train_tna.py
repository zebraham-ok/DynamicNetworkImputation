import torch
import torch.nn as nn
import torch.optim as optim
from Models.grutna import BiTNAImputation
from sklearn.metrics import precision_score, recall_score, f1_score
import numpy as np
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

from torch_geometric.loader import DataLoader
import warnings
warnings.filterwarnings('ignore')


class DynamicGraphTrainer:
    def __init__(self, model, train_loader, test_loader, val_loader=None, 
                 device='cuda' if torch.cuda.is_available() else 'cpu', 
                 log_dir='runs/dynamic_graph_experiment', use_tensorboard=True):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        
        # 优化器和损失函数
        self.optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        self.criterion = nn.BCELoss()
        
        # TensorBoard 日志
        self.use_tensorboard = use_tensorboard
        if use_tensorboard:
            self.writer = SummaryWriter(log_dir=log_dir)
        self.global_train_step = 0
        self.global_val_step = 0
        self.global_test_step = 0
    
    def compute_metrics(self, predictions, labels, threshold=0.5):
        """计算精确率、召回率和F1分数"""
        if len(predictions) == 0:
            return 0.0, 0.0, 0.0
            
        binary_predictions = (predictions > threshold).float()
        labels_np = labels.cpu().numpy()
        predictions_np = binary_predictions.cpu().numpy()
        
        try:
            precision = precision_score(labels_np, predictions_np, zero_division=0)
            recall = recall_score(labels_np, predictions_np, zero_division=0)
            f1 = f1_score(labels_np, predictions_np, zero_division=0)
        except:
            precision, recall, f1 = 0.0, 0.0, 0.0
        
        return precision, recall, f1

    def train_epoch(self, epoch, save_path):
        self.model.train()
        total_loss = 0
        all_predictions = []
        all_labels = []
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1} Training')
        
        for batch_idx, (link_indices, current_times, labels) in enumerate(pbar):
            link_indices = link_indices.to(self.device)
            current_times = current_times.to(self.device)
            labels = labels.to(self.device).float()
            
            self.optimizer.zero_grad()
            
            # 关键修改：现在只传入节点对和时间索引
            predictions = self.model(link_indices, current_times)
            
            if len(predictions) <= 1:
                print("返回结果长度不足，跳过该batch")
                continue
                
            loss = self.criterion(predictions, labels)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            all_predictions.append(predictions.detach())
            all_labels.append(labels.detach())
            
            # 每10个batch记录到TensorBoard并打印（测试还要分batch打印？其实不是特别有必要，但还真因为这个发现了一些奇怪的事情！）
            if (batch_idx + 1) % 10 == 0 and len(all_predictions) >= 10:
                batch_predictions = torch.cat(all_predictions[-10:])
                batch_labels = torch.cat(all_labels[-10:])
                precision, recall, f1 = self.compute_metrics(batch_predictions, batch_labels)
                
                print(f'Epoch {epoch+1}, Batch {batch_idx+1}: '
                      f'Loss: {loss.item():.4f}, Precision: {precision:.4f}, '
                      f'Recall: {recall:.4f}, F1: {f1:.4f}')
                
                # TensorBoard 记录
                if self.use_tensorboard:
                    self.writer.add_scalar('Train/Batch_Loss', loss.item(), self.global_train_step)
                    self.writer.add_scalar('Train/Batch_Precision', precision, self.global_train_step)
                    self.writer.add_scalar('Train/Batch_Recall', recall, self.global_train_step)
                    self.writer.add_scalar('Train/Batch_F1', f1, self.global_train_step)
                    self.global_train_step += 1
            
            # 每100个batch保存检查点
            # if (batch_idx + 1) % 100 == 0:
            #     if len(all_predictions) > 0:
            #         all_epoch_predictions = torch.cat(all_predictions)
            #         all_epoch_labels = torch.cat(all_labels)
            #         precision, recall, f1 = self.compute_metrics(all_epoch_predictions, all_epoch_labels)
                    
            #         torch.save({
            #             'epoch': epoch,
            #             'model_state_dict': self.model.state_dict(),
            #             'optimizer_state_dict': self.optimizer.state_dict(),
            #             'train_loss': loss.item(),
            #             'train_precision': precision,
            #             'train_recall': recall,
            #             'train_f1': f1
            #         }, save_path.split(".")[0]+f"_ep_{epoch}_batch_{batch_idx}.pth")
            #         print(f"保存检查点模型，训练集F1: {f1:.4f}")
        
        if len(all_predictions) == 0:
            return 0.0, 0.0, 0.0, 0.0
            
        all_predictions = torch.cat(all_predictions)
        all_labels = torch.cat(all_labels)
        avg_loss = total_loss / len(self.train_loader)
        precision, recall, f1 = self.compute_metrics(all_predictions, all_labels)
        
        # 记录 epoch 级别指标
        if self.use_tensorboard:
            self.writer.add_scalar('Train/Epoch_Loss', avg_loss, epoch)
            self.writer.add_scalar('Train/Epoch_Precision', precision, epoch)
            self.writer.add_scalar('Train/Epoch_Recall', recall, epoch)
            self.writer.add_scalar('Train/Epoch_F1', f1, epoch)
        
        return avg_loss, precision, recall, f1

    def evaluate(self, data_loader, epoch, mode='val'):
        self.model.eval()
        total_loss = 0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            pbar = tqdm(data_loader, desc=f'Epoch {epoch+1} {mode.capitalize()} Evaluation')
            
            for batch_idx, (link_indices, current_times, labels) in enumerate(pbar):
                link_indices = link_indices.to(self.device)
                current_times = current_times.to(self.device)
                labels = labels.to(self.device).float()
                
                predictions = self.model(link_indices, current_times)
                
                if len(predictions) <= 1:
                    continue
                    
                loss = self.criterion(predictions, labels)
                total_loss += loss.item()
                
                all_predictions.append(predictions)
                all_labels.append(labels)
                
                if (batch_idx + 1) % 10 == 0 and len(all_predictions) >= 10:
                    batch_predictions = torch.cat(all_predictions[-10:])
                    batch_labels = torch.cat(all_labels[-10:])
                    precision, recall, f1 = self.compute_metrics(batch_predictions, batch_labels)
                    
                    # TensorBoard 记录
                    if self.use_tensorboard:
                        step_attr = f'global_{mode}_step'
                        global_step = getattr(self, step_attr)
                        self.writer.add_scalar(f'{mode.capitalize()}/Batch_Loss', loss.item(), global_step)
                        self.writer.add_scalar(f'{mode.capitalize()}/Batch_Precision', precision, global_step)
                        self.writer.add_scalar(f'{mode.capitalize()}/Batch_Recall', recall, global_step)
                        self.writer.add_scalar(f'{mode.capitalize()}/Batch_F1', f1, global_step)
                        setattr(self, step_attr, global_step + 1)
        
        if len(all_predictions) == 0:
            return 0.0, 0.0, 0.0, 0.0
            
        all_predictions = torch.cat(all_predictions)
        all_labels = torch.cat(all_labels)
        avg_loss = total_loss / len(data_loader)
        precision, recall, f1 = self.compute_metrics(all_predictions, all_labels)
        
        # 记录 epoch 级别指标
        if self.use_tensorboard:
            self.writer.add_scalar(f'{mode.capitalize()}/Epoch_Loss', avg_loss, epoch)
            self.writer.add_scalar(f'{mode.capitalize()}/Epoch_Precision', precision, epoch)
            self.writer.add_scalar(f'{mode.capitalize()}/Epoch_Recall', recall, epoch)
            self.writer.add_scalar(f'{mode.capitalize()}/Epoch_F1', f1, epoch)
        
        return avg_loss, precision, recall, f1

    def train(self, num_epochs, save_path='best_dynamic_graph_model.pth', patience=10):
        best_f1 = 0
        patience_counter = 0
        
        print("开始训练动态图插补模型...")
        print(f"设备: {self.device}")
        print(f"训练样本数: {len(self.train_loader.dataset)}")
        print(f"验证样本数: {len(self.val_loader.dataset) if self.val_loader else 0}")
        print(f"测试样本数: {len(self.test_loader.dataset)}")
        print("-" * 60)
        
        try:
            for epoch in range(num_epochs):
                # 训练
                train_loss, train_precision, train_recall, train_f1 = self.train_epoch(epoch, save_path=save_path)
                
                # 验证（如果有）
                val_loss, val_precision, val_recall, val_f1 = 0.0, 0.0, 0.0, 0.0
                if self.val_loader:
                    val_loss, val_precision, val_recall, val_f1 = self.evaluate(self.val_loader, epoch, 'val')
                
                # 测试
                test_loss, test_precision, test_recall, test_f1 = self.evaluate(self.test_loader, epoch, 'test')
                
                print(f"\nEpoch {epoch+1} 总结:")
                print(f"训练 - Loss: {train_loss:.4f}, Precision: {train_precision:.4f}, "
                      f"Recall: {train_recall:.4f}, F1: {train_f1:.4f}")
                if self.val_loader:
                    print(f"验证 - Loss: {val_loss:.4f}, Precision: {val_precision:.4f}, "
                          f"Recall: {val_recall:.4f}, F1: {val_f1:.4f}")
                print(f"测试 - Loss: {test_loss:.4f}, Precision: {test_precision:.4f}, "
                      f"Recall: {test_recall:.4f}, F1: {test_f1:.4f}")
                print("-" * 60)
                
                # 早停机制
                current_f1 = val_f1 if self.val_loader else test_f1
                if current_f1 > best_f1:
                    best_f1 = current_f1
                    patience_counter = 0
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'train_loss': train_loss,
                        'val_f1': val_f1 if self.val_loader else 0,
                        'test_f1': test_f1
                    }, save_path)
                    print(f"保存最佳模型，{'验证' if self.val_loader else '测试'}集F1: {current_f1:.4f}")
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"早停触发！在 epoch {epoch+1} 停止训练")
                        break
                        
        finally:
            if self.use_tensorboard:
                self.writer.close()
        
        print("\n训练完成!")
        print(f"最佳{'验证' if self.val_loader else '测试'}集F1: {best_f1:.4f}")


# 使用示例
if __name__ == "__main__":
    from Data.company_dataset import create_dataloaders
    
    # 设置随机种子
    random_seed=42
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)
    
    # 参数设置
    static_hidden_dim = 128
    dynamic_hidden_dim = 64
    batch_size = 128
    
    # 创建数据加载器
    dynamic_data, train_loader, test_loader = create_dataloaders(
        negative_ratio=1,
        batch_size=batch_size,
        train_ratio=0.8,
        toy_mode=True,
        random_state=random_seed
    )
    
    # 创建模型 - 现在将static_data传入模型
    model = BiLstmImputation(
        dynamic_data=dynamic_data,
        static_hidden_dim=static_hidden_dim,
        dynamic_hidden_dim=dynamic_hidden_dim,
        num_gcn_layers=2,
        num_lstm_layers=1,  # 目前只设置了一层LSTM
        dropout=0.3
    )
    
    # 创建训练器
    trainer = DynamicGraphTrainer(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        use_tensorboard=True
    )
    
    # 开始训练
    trainer.train(
        num_epochs=50,
        save_path='best_dynamic_graph_model.pth',
        patience=10
    )