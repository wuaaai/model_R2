import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import time

def test_gpu_performance():
    # 检查GPU是否可用
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    if device.type == 'cuda':
        print(f"GPU名称: {torch.cuda.get_device_name(0)}")
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"可用GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    
    # 创建测试数据
    batch_size = 128
    input_size = 1000
    hidden_size = 100
    output_size = 10
    num_samples = 10000
    
    # 生成随机数据
    x = torch.randn(num_samples, input_size)
    y = torch.randint(0, output_size, (num_samples,))
    
    # 创建数据加载器
    dataset = TensorDataset(x, y)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # 定义简单神经网络
    class SimpleNet(nn.Module):
        def __init__(self, input_size, hidden_size, output_size):
            super(SimpleNet, self).__init__()
            self.fc1 = nn.Linear(input_size, hidden_size)
            self.relu = nn.ReLU()
            self.fc2 = nn.Linear(hidden_size, output_size)
            
        def forward(self, x):
            x = self.fc1(x)
            x = self.relu(x)
            x = self.fc2(x)
            return x
    
    model = SimpleNet(input_size, hidden_size, output_size).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 训练测试
    num_epochs = 5
    start_time = time.time()
    
    for epoch in range(num_epochs):
        epoch_start = time.time()
        for i, (inputs, labels) in enumerate(dataloader):
            inputs, labels = inputs.to(device), labels.to(device)
            
            # 前向传播
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            if i % 10 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], Step [{i}/{len(dataloader)}], Loss: {loss.item():.4f}')
        
        epoch_time = time.time() - epoch_start
        print(f'Epoch {epoch+1} 完成时间: {epoch_time:.2f}秒')
    
    total_time = time.time() - start_time
    print(f'总训练时间: {total_time:.2f}秒')
    print(f'平均每epoch时间: {total_time/num_epochs:.2f}秒')
    
    # 推理性能测试
    print("\n开始推理性能测试...")
    model.eval()
    test_batch_size = 256
    test_inputs = torch.randn(test_batch_size, input_size).to(device)
    
    # Warm-up
    for _ in range(10):
        _ = model(test_inputs)
    
    # 正式测试
    start_time = time.time()
    with torch.no_grad():
        for _ in range(100):
            _ = model(test_inputs)
    
    inference_time = time.time() - start_time
    print(f'推理100个批次(每批{test_batch_size}样本)耗时: {inference_time:.3f}秒')
    print(f'平均每批次推理时间: {inference_time/100 * 1000:.3f}毫秒')
    
    if device.type == 'cuda':
        print(f"GPU内存使用情况: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
        torch.cuda.empty_cache()

if __name__ == "__main__":
    test_gpu_performance()