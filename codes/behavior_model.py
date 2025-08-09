from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn as nn
import numpy as np
import random

# seed everything
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class ClassifyBehavior(nn.Module):
    def __init__(self, in_channels=2, out_channels=64, seq_length=2, n_classes=4, dropout=0.2):
        super(ClassifyBehavior, self).__init__()
        self.dropout = nn.Dropout(dropout)
        
        self.conv1 = nn.Conv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU()
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(in_channels=out_channels, out_channels=out_channels*2, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm1d(out_channels*2)
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(out_channels * 2 * seq_length, 128)
        self.classifier = nn.Linear(128, n_classes)

    def forward(self, x):
        """
        x.shape = (batch_size, in_channels, seq_len)
        """
        x = self.conv1(x)
        x = self.relu(x)
        x = self.bn1(x)
        # x = self.dropout(x)

        x = self.conv2(x)
        x = self.relu(x)
        x = self.bn2(x)
        # x = self.dropout(x)

        x = self.flatten(x)
        x = self.linear(x)
        x = self.classifier(x)  #(batch_size, n_classes)
        return x

