"""The DF CNN (paper Appendix A, Figure 8 and Table 1), 1-D, PyTorch."""
import torch
import torch.nn as nn
import torch.nn.functional as F

KERNEL, POOL, POOL_STRIDE = 8, 8, 4   # Table 1: [filter, pool, stride] = [8, 8, 4]
FILTERS = (32, 64, 128, 256)          # Table 1: two convs per block
FC_UNITS = 512
DROP_BLOCK, DROP_FC1, DROP_FC2 = 0.1, 0.7, 0.5


class MaxPoolSame(nn.Module):
    """Max pooling with Keras padding='same' (output length = ceil(L / stride))."""

    def forward(self, x):
        length = x.shape[-1]
        out = -(-length // POOL_STRIDE)
        total = max((out - 1) * POOL_STRIDE + POOL - length, 0)
        x = F.pad(x, (total // 2, total - total // 2), value=float("-inf"))
        return F.max_pool1d(x, POOL, POOL_STRIDE)


def _conv_bn_act(cin, cout, act):
    # padding="same" with an even kernel pads (3 left, 4 right), like Keras
    return [nn.Conv1d(cin, cout, KERNEL, padding="same"),
            nn.BatchNorm1d(cout, eps=1e-3, momentum=0.01),  # Keras defaults
            act()]


class DF(nn.Module):
    def __init__(self, n_classes=95, input_len=5000):
        super().__init__()
        layers, cin = [], 1
        for b, cout in enumerate(FILTERS):
            # ELU in the first block (keeps the sign of the input), ReLU after
            act = nn.ELU if b == 0 else nn.ReLU
            layers += _conv_bn_act(cin, cout, act) + _conv_bn_act(cout, cout, act)
            layers += [MaxPoolSame(), nn.Dropout(DROP_BLOCK)]
            cin = cout
        self.features = nn.Sequential(*layers)
        with torch.no_grad():
            n_flat = self.features(torch.zeros(1, 1, input_len)).numel()
        self.n_flat = n_flat  # 256 * 20 = 5120 for 5000-cell input
        self.classifier = nn.Sequential(
            nn.Linear(n_flat, FC_UNITS), nn.BatchNorm1d(FC_UNITS, eps=1e-3, momentum=0.01),
            nn.ReLU(), nn.Dropout(DROP_FC1),
            nn.Linear(FC_UNITS, FC_UNITS), nn.BatchNorm1d(FC_UNITS, eps=1e-3, momentum=0.01),
            nn.ReLU(), nn.Dropout(DROP_FC2),
            nn.Linear(FC_UNITS, n_classes),  # logits; softmax lives in the loss
        )
        for m in self.modules():  # Keras default init: Glorot uniform, zero bias
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):  # x: [batch, 1, input_len] float
        return self.classifier(self.features(x).flatten(1))
