import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import context, Tensor
from mindspore.common.initializer import XavierUniform

context.set_context(mode=context.GRAPH_MODE, device_target="GPU")

class TransformerEncoder(nn.Cell):
    def __init__(self, d_model, nhead, dim_feedforward, num_layers):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)

    def construct(self, x):
        return self.encoder(x)

class HierarchicalAttention(nn.Cell):
    def __init__(self, d_model):
        super().__init__()
        self.query = nn.Dense(d_model, d_model)
        self.key = nn.Dense(d_model, d_model)
        self.value = nn.Dense(d_model, d_model)
        self.softmax = nn.Softmax(axis=-1)

    def construct(self, inputs):
        q = self.query(inputs)
        k = self.key(inputs)
        v = self.value(inputs)
        attn_weights = ops.matmul(q, k.swapaxes(-1, -2)) / ops.sqrt(Tensor(k.shape[-1], ms.float32))
        attn_weights = self.softmax(attn_weights)
        output = ops.matmul(attn_weights, v)
        return output

class ContrastiveProjection(nn.Cell):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.proj = nn.Dense(in_dim, out_dim)

    def construct(self, x):
        return self.proj(x)

class FusionLayer(nn.Cell):
    def __init__(self, d_model):
        super().__init__()
        self.fc = nn.SequentialCell(
            nn.Dense(d_model * 2, d_model),
            nn.ReLU(),
            nn.Dense(d_model, d_model)
        )

    def construct(self, x):
        return self.fc(ops.concat((x, x), axis=-1))

class Decoder(nn.Cell):
    def __init__(self, d_model, output_dim):
        super().__init__()
        self.fc = nn.Dense(d_model, output_dim)

    def construct(self, x):
        return self.fc(x)

class FullModel(nn.Cell):
    def __init__(self, d_model, nhead, dim_feedforward, num_layers, contrastive_dim, output_dim):
        super().__init__()
        self.encoder_p = TransformerEncoder(d_model, nhead, dim_feedforward, num_layers)
        self.encoder_q = TransformerEncoder(d_model, nhead, dim_feedforward, num_layers)
        self.encoder_o = TransformerEncoder(d_model, nhead, dim_feedforward, num_layers)
        self.hier_attn = HierarchicalAttention(d_model)
        self.contrastive_proj = ContrastiveProjection(d_model, contrastive_dim)
        self.fusion = FusionLayer(d_model)
        self.decoder = Decoder(d_model, output_dim)

    def construct(self, p, q, o):
        p_enc = self.encoder_p(p)
        q_enc = self.encoder_q(q)
        o_enc = self.encoder_o(o)
        combined = ops.concat((p_enc, q_enc, o_enc), axis=1)
        hier_out = self.hier_attn(combined)
        contrastive_out = self.contrastive_proj(hier_out)
        fused = self.fusion(contrastive_out)
        return self.decoder(fused)

def contrastive_loss(z1, z2, temperature=0.5):
    z1 = ops.L2Normalize(axis=-1)(z1)
    z2 = ops.L2Normalize(axis=-1)(z2)
    logits = ops.matmul(z1, z2.swapaxes(0, 1)) / temperature
    labels = ops.arange(z1.shape[0])
    loss_fn = nn.CrossEntropyLoss()
    loss = loss_fn(logits, labels)
    return loss

class CustomWithLossCell(nn.Cell):
    def __init__(self, network, contrastive_dim):
        super().__init__()
        self.network = network
        self.contrastive_proj = ContrastiveProjection(contrastive_dim, contrastive_dim)
        self.loss_fn = nn.MSELoss()

    def construct(self, p, q, o, targets):
        output = self.network(p, q, o)
        z1 = self.network.contrastive_proj(output)
        z2 = self.contrastive_proj(output)
        con_loss = contrastive_loss(z1, z2)
        main_loss = self.loss_fn(output, targets)
        return main_loss + con_loss * 0.5

def train_step(model, optimizer, p, q, o, targets):
    loss = model(p, q, o, targets)
    optimizer(loss)
    return loss

def main():
    d_model = 256
    nhead = 8
    dim_feedforward = 512
    num_layers = 3
    contrastive_dim = 128
    output_dim = 64
    batch_size = 32
    seq_len = 50
    epochs = 10

    net = FullModel(d_model, nhead, dim_feedforward, num_layers, contrastive_dim, output_dim)
    loss_net = CustomWithLossCell(net, contrastive_dim)
    optimizer = nn.Adam(loss_net.trainable_params(), learning_rate=0.001)
    train_net = nn.TrainOneStepCell(loss_net, optimizer)

    for epoch in range(epochs):
        p_data = Tensor(shape=(batch_size, seq_len, d_model), dtype=ms.float32, init=XavierUniform())
        q_data = Tensor(shape=(batch_size, seq_len, d_model), dtype=ms.float32, init=XavierUniform())
        o_data = Tensor(shape=(batch_size, seq_len, d_model), dtype=ms.float32, init=XavierUniform())
        targets = Tensor(shape=(batch_size, output_dim), dtype=ms.float32, init=XavierUniform())

        loss = train_step(train_net, optimizer, p_data, q_data, o_data, targets)
        print(f"Epoch {epoch}, Loss: {loss}")

