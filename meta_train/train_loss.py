import matplotlib.pyplot as plt

# 定义一个函数来从日志文件中读取损失数据
def read_loss_from_log(file_path):
    losses = []
    with open(file_path, 'r') as file:
        for line in file:
            if 'Loss:' in line:
                # 提取损失值，假设格式为 "Epoch X, Loss: Y"
                loss = float(line.strip().split('Loss: ')[-1])
                losses.append(loss)
    return losses

# 从两个日志文件中读取损失数据
train_loss_1 = read_loss_from_log('./RNN/logs/loss_log.txt')
train_loss_2 = read_loss_from_log('./PatchTST/logs/loss_log.txt')

# 创建 epoch 数列表
epochs = range(1, len(train_loss_1) + 1)

# 绘制两个损失曲线
plt.figure(figsize=(10, 6))
plt.plot(epochs[20:], train_loss_1[20:], label='RNN', marker='o')
plt.plot(epochs[20:], train_loss_2[20:], label='PatchTST', marker='s')

# 添加图表标题和轴标签
plt.title("Training Loss Comparison")
plt.xlabel("Epoch")
plt.ylabel("Loss")

# 添加图例
plt.legend()

# 显示图表
plt.show()
