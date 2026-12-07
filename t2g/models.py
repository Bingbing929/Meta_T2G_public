"""T-GCN and the MLP / GRU / LSTM baselines."""
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv


# ---------------- T-GCN: input (B, Q, P, F), output (B, Q) ----------------
class TGCNGraphConvolution(nn.Module):
    def __init__(self, input_dim, num_gru_units, output_dim):
        super().__init__()
        self.conv = GCNConv(input_dim + num_gru_units, output_dim)

    def forward(self, inputs, hidden_state, adj):
        return self.conv(torch.cat((inputs, hidden_state), dim=2), adj)


class TGCNCell(nn.Module):
    """GRU cell whose gates are graph convolutions."""
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.graph_conv1 = TGCNGraphConvolution(input_dim, hidden_dim, hidden_dim * 2)
        self.graph_conv2 = TGCNGraphConvolution(input_dim, hidden_dim, hidden_dim)

    def forward(self, inputs, hidden_state, adj):
        r, u = torch.chunk(torch.sigmoid(self.graph_conv1(inputs, hidden_state, adj)), chunks=2, dim=2)
        c = torch.tanh(self.graph_conv2(inputs, r * hidden_state, adj))
        new_hidden_state = u * hidden_state + (1.0 - u) * c
        return new_hidden_state, new_hidden_state


class TGCN(nn.Module):
    """The number of parameters does not depend on Q, so one model can be shared across intersections."""
    def __init__(self, input_dim, hidden_gcn, hidden_mlp):
        super().__init__()
        self._input_dim = input_dim
        self._hidden_gcn = hidden_gcn
        self.tgcn_cell = TGCNCell(input_dim, hidden_gcn)
        self.fc1 = nn.Linear(hidden_gcn, hidden_mlp)
        self.fc2 = nn.Linear(hidden_mlp, 1)

    def forward(self, inputs, adj):
        batch_size, num_nodes, seq_len, num_feature = inputs.shape
        assert self._input_dim == num_feature
        hidden_state = torch.zeros(batch_size, num_nodes, self._hidden_gcn).type_as(inputs)
        output = None
        for i in range(seq_len):
            output, hidden_state = self.tgcn_cell(inputs[:, :, i, :], hidden_state, adj)
        output = F.relu(self.fc1(output))
        output = F.relu(self.fc2(output))
        return output.reshape((batch_size, num_nodes))


# ---------------- baselines: input (B, P, Q*F), output (B, Q) ----------------
class LSTM(nn.Module):
    def __init__(self, num_classes, input_size, hidden_size, num_layers):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                            num_layers=num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        h_0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c_0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        _, (h_out, _) = self.lstm(x, (h_0, c_0))
        return self.fc(h_out[-1])


class GRU(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, seq_l, num_layers):
        super().__init__()
        self.rnn = nn.GRU(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.linear = nn.Linear(hidden_size * seq_l, output_size)
        self.flatten = nn.Flatten()

    def forward(self, x):
        x, _ = self.rnn(x)
        return self.linear(self.flatten(x))


class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, seq, dropout):
        super().__init__()
        self.l1 = nn.Linear(input_size * seq, hidden_size)
        self.l2 = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.ReLU()
        self.flatten = nn.Flatten()

    def forward(self, x):
        x = self.dropout(self.l1(self.flatten(x)))
        return self.l2(self.act(x))


def build_model(name, n_signals, p, n_features=8, hid_gcn=64, hid_mlp=32, hid_rnn=64, out_bias=0.1):
    """out_bias: initial bias of the T-GCN output layer. The output passes through a ReLU; a small positive
    bias avoids an all-zero output (and zero gradient) at initialisation."""
    if name == 'tgcn':
        model = TGCN(n_features, hid_gcn, hid_mlp)
        nn.init.constant_(model.fc2.bias, out_bias)
        return model
    q_f = n_signals * n_features
    if name == 'lstm':
        return LSTM(n_signals, q_f, hid_rnn, 2)
    if name == 'gru':
        return GRU(q_f, hid_rnn, n_signals, p, 2)
    if name == 'mlp':
        return MLP(q_f, hid_rnn, n_signals, p, dropout=0)
    raise ValueError(f'unknown model: {name}')


def is_graph(name):
    return name == 'tgcn'


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
