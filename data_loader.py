import mindspore as ms
import mindspore.dataset as ds
import mindspore.dataset.transforms as transforms
import mindspore.dataset.vision as vision
import numpy as np


def create_dataset(data_dir, batch_size=32):
    data = ds.GeneratorDataset(
        source=RandomDataGenerator(data_dir),
        column_names=["p", "q", "o", "target"],
        shuffle=True
    )

    data = data.map(operations=transforms.TypeCast(ms.float32), input_columns=["p"])
    data = data.map(operations=transforms.TypeCast(ms.float32), input_columns=["q"])
    data = data.map(operations=transforms.TypeCast(ms.float32), input_columns=["o"])
    data = data.map(operations=transforms.TypeCast(ms.float32), input_columns=["target"])

    data = data.batch(batch_size, drop_remainder=True)
    return data


class RandomDataGenerator:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.d_model = 256
        self.seq_len = 50
        self.output_dim = 64
        self.length = 1000

    def __getitem__(self, index):
        p = np.random.randn(self.seq_len, self.d_model).astype(np.float32)
        q = np.random.randn(self.seq_len, self.d_model).astype(np.float32)
        o = np.random.randn(self.seq_len, self.d_model).astype(np.float32)
        target = np.random.randn(self.output_dim).astype(np.float32)
        return p, q, o, target

    def __len__(self):
        return self.length


def main():
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")

    d_model = 256
    nhead = 8
    dim_feedforward = 512
    num_layers = 3
    contrastive_dim = 128
    output_dim = 64
    batch_size = 32
    epochs = 10

    dataset = create_dataset("fake_path", batch_size)
    steps_per_epoch = dataset.get_dataset_size()

    net = FullModel(d_model, nhead, dim_feedforward, num_layers, contrastive_dim, output_dim)
    loss_net = CustomWithLossCell(net, contrastive_dim)
    optimizer = nn.Adam(loss_net.trainable_params(), learning_rate=0.001)
    train_net = nn.TrainOneStepCell(loss_net, optimizer)

    for epoch in range(epochs):
        step = 0
        for data in dataset.create_dict_iterator():
            p = data["p"]
            q = data["q"]
            o = data["o"]
            targets = data["target"]

            loss = train_net(p, q, o, targets)

            if step % 10 == 0:
                print(f"Epoch {epoch}, Step {step}, Loss: {loss}")
            step += 1


