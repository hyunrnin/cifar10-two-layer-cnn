import numpy as np
import pickle
from common.optimizer import Adam
from model import TwoLayerCNN


# Load dataset
file_path = 'cifar10_dataset.pkl'
with open(file_path, 'rb') as f:
    dataset = pickle.load(f)


# Assign datasets
x_train = dataset['x_train']
x_test = dataset['x_test']
t_train = dataset['t_train']
t_test = dataset['t_test']


# network
network = TwoLayerCNN(
    conv_param={
        'filter_nums': (10, 15),
        'filter_size': 3,
        'pad': 0,
        'stride': 1
    },
    hidden_size=100,
    output_size=10
)


# optimizer Adam 사용
optimizer = Adam(lr=0.001)


# 결과 저장용 list
train_loss_list = []
train_acc_list = []
test_acc_list = []


# 학습중 횟수와 epoch을 세기 위한 변수 세팅
current_iter = 0
current_epoch = 0


# iterations
epochs = 20
batch_size = 100
train_size = x_train.shape[0]
iter_per_epoch = train_size // batch_size
max_iters = epochs * iter_per_epoch


for i in range(max_iters):
    current_iter += 1

    batch_mask = np.random.choice(train_size, batch_size)
    x_batch = x_train[batch_mask]
    t_batch = t_train[batch_mask]

    grads = network.backward(x_batch, t_batch)
    optimizer.update(network.params, grads)

    loss = network.loss(x_batch, t_batch)
    train_loss_list.append(loss)

    if current_iter % iter_per_epoch == 0:
        current_epoch += 1

        train_acc = network.accuracy(x_train[:1000], t_train[:1000])
        test_acc = network.accuracy(x_test[:1000], t_test[:1000])

        train_acc_list.append(train_acc)
        test_acc_list.append(test_acc)

        print(
            "epoch:",
            current_epoch,
            "train acc:",
            train_acc,
            "test acc:",
            test_acc
        )


network.save_params('trained_TLC.pkl')