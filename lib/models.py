import os
import torch
from torch import nn
from .base import *

# Basic Multi-layer Perceptron

class BaseMLP(nn.Module):
    '''
    BaseMLP is the basic model for an MLP (Multi-Layer Perceptron).
    '''
    def __init__(self, layers : list[int]):
        super().__init__()
        self.seq = nn.Sequential(
            nn.Flatten()
        )
        assert len(layers) >= 2
        for i in range(len(layers) - 1):
            inp = layers[i]
            out = layers[i + 1]
            self.seq.append(
                nn.Linear(inp, out)
            )
            if (i + 1) < (len(layers) - 1):
                self.seq.append(
                    nn.ReLU()
                )
            
    def forward(self, x):
        return self.seq(x)

class BaseSoftmaxMLP(BaseMLP):
    '''
    BaseSoftmaxMLP is the basic MLP alongwith a Softmax Layer.
    '''
    def __init__(self, layers : list[int]):
        super().__init__(layers)
        self.seq.append(
            nn.Softmax(dim = 1)
        )
        

# Basic Convolutional Neural Network

class BaseConvNN(nn.Module):
    '''
    BaseConvNN is the basic Convolutional Neural Network for 2D images.
    '''
    def __init__(self, conv_layers : list[int], layers : list[int], kernel : int = 3, stride : int = 1, padding : int = 0):
        super().__init__()
        self.conv = nn.Sequential()
        assert len(conv_layers) >= 2
        assert kernel >= 2

        for i in range(len(conv_layers) - 1):
            inp = conv_layers[i]
            out = conv_layers[i + 1]
            
            self.conv.append(nn.Sequential(
                nn.Conv2d(inp, out, kernel, stride, padding),
                nn.ReLU(),
                nn.BatchNorm2d(out),
                nn.MaxPool2d(kernel),
            ))
        
        self.mlp = BaseMLP(layers)
    
    def forward(self, x):
        conved = self.conv(x)
        return self.mlp(conved)

class BaseSoftmaxConvNN(BaseConvNN):
    '''
    BaseSoftmaxConvNN is the basic Convolutional Neural Network for 2D images, implemented with an additional Softmax layer.
    '''
    def __init__(self, conv_layers : list[int], layers : list[int], kernel : int = 3, stride : int = 1, padding : int = 0):
        super().__init__(conv_layers, layers, kernel, stride, padding)
        self.mlp = BaseSoftmaxMLP(layers)
        