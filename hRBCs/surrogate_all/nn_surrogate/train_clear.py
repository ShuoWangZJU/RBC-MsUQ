# -*- coding: utf-8 -*-
"""
Created on Sat Jun 15 09:49:38 2024

@author: lenovo
"""

import numpy as np
import os
import pandas as pd
import pathlib
import sys
from torch.utils.data import TensorDataset, DataLoader
from torch.autograd import Variable
import torch
import scipy.io 
import torch.optim as optim
from collections import OrderedDict
import torch.nn as nn
import matplotlib.pyplot as plt

from utils import TemporaryNumpySeed
from learning import (MLP,
                      init_weights,
                      train_model,
                      save_model_states)
 

device = "cpu"   

df = pd.read_csv('results.csv')
input_var=["D_init", "v", "mu", "kb", "etam"]
output_var=["re_tc"]
hidden_layers = 4 * [512]

nsamples, _ = df.shape
x = np.zeros((nsamples, len(input_var)))
y = np.zeros((nsamples, len(output_var)))
y_norm = np.zeros((nsamples, len(output_var)))

for i, name in enumerate(input_var):
    data = df[name].to_numpy()
    x[:,i] = data

for i, name in enumerate(output_var):
    data = df[name].to_numpy()
    y[:,i] = data 
    shift = np.mean(data)
    scale = np.std(data)
    data = (data - shift) / scale
    y_norm[:,i] = data    
    yshift = shift
    yscale = scale

n = x.shape[0]
train_ratio = 0.5
train_size = int(train_ratio * n)
val_size = n - train_size

input_dims = 5
output_dims = 1

# indices = np.random.permutation(x.shape[0])
# x_shuffled = x[indices, :]
# y_shuffled = y[indices, :]
# y_norm_shuffled = y_norm[indices, :]

# x_train = x_shuffled[:train_size, :]
# y_train = y_shuffled[:train_size, :]
# y_norm_train = y_norm_shuffled[:train_size, :]

# data_shock= './trained/train_data_train_ratio05.mat'                                       
# scipy.io.savemat(data_shock, {'x_train':x_train, 'y_train':y_train, 'y_norm_train':y_norm_train,
#                               'mean':yshift, 'std':yscale}) 

# x_valid = x_shuffled[train_size:, :]
# y_valid = y_shuffled[train_size:, :]
# y_norm_valid = y_norm_shuffled[train_size:, :]

# data_shock= './trained/valid_data_train_ratio05.mat'                                       
# scipy.io.savemat(data_shock, {'x_valid':x_valid, 'y_valid':y_valid, 'y_norm_valid':y_norm_valid,
#                               'mean':yshift, 'std':yscale}) 



# indices = np.random.permutation(x.shape[0])
# x_shuffled = x[indices, :]
# y_shuffled = y[indices, :]

# x_train = x_shuffled[:train_size, :]
# y_train = y_shuffled[:train_size, :]

# data_shock= './trained/train_meanstd_data.mat'                                       
# scipy.io.savemat(data_shock, {'x_train':x_train, 'y_train':y_train}) 

# x_valid = x_shuffled[train_size:, :]
# y_valid = y_shuffled[train_size:, :]

# data_shock= './trained/valid_meanstd_data.mat'                                       
# scipy.io.savemat(data_shock, {'x_valid':x_valid, 'y_valid':y_valid}) 


# data = scipy.io.loadmat('./trained/train_data.mat')
data = scipy.io.loadmat('./trained/train_data_train_ratio05.mat')
x_train = data['x_train']
# y_train = data['y_train']
y_train = data['y_norm_train']
y_train_plot = data['y_train']
mean =  data['mean']
std =  data['std']

# data = scipy.io.loadmat('./trained/valid_data.mat')
data = scipy.io.loadmat('./trained/valid_data_train_ratio05.mat')
x_valid = data['x_valid']
# y_valid = data['y_valid']
y_valid = data['y_norm_valid']
y_valid_plot = data['y_valid']

def multi_scale(x, input_dim, feature_dim = 50, feature_std = 3.0):
    B = nn.Parameter(torch.randn(input_dim, feature_dim)*feature_std, requires_grad=False).to(device) 
    Bx = torch.matmul(x, B).to(device) 
    feature = torch.cat([x, torch.cos(Bx), torch.sin(Bx)], -1).to(device) 
    return feature 

x_train_tensor = Variable(torch.tensor(x_train, dtype=torch.float32), requires_grad=True).to(device) 
y_train_tensor = Variable(torch.tensor(y_train, dtype=torch.float32), requires_grad=True).to(device)

x_valid_tensor = Variable(torch.tensor(x_valid, dtype=torch.float32), requires_grad=True).to(device) 
y_valid_tensor = Variable(torch.tensor(y_valid, dtype=torch.float32), requires_grad=True).to(device)

feature_dim = 50
feature_std = 100
input_dim = feature_dim * 2 + input_dims
model = MLP(input_dim, output_dims, hidden_layers).to(device) 
model.apply(init_weights).to(device) 

lr = 1e-3
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
criterion = torch.nn.MSELoss().to(device)

train_losses = []
valid_losses = []

info_every = 10
max_epoch = 10000
for epoch in range(max_epoch):
    optimizer.zero_grad()
    
    x_valid_feature = multi_scale(x_valid_tensor, input_dims, feature_dim = feature_dim, feature_std = feature_std).to(device) 
    y_pred_valid = model(x_valid_feature).to(device)
    valid_loss = criterion(y_pred_valid, y_valid_tensor).to(device)

    x_train_feature = multi_scale(x_train_tensor, input_dims, feature_dim = feature_dim, feature_std = feature_std).to(device) 
    y_pred = model(x_train_feature).to(device)
    train_loss = criterion(y_pred, y_train_tensor).to(device)
    train_loss.backward()
    optimizer.step()
    
    if epoch % info_every == 0:
        print(f"epoch {epoch:05d}: training loss {train_loss.item():e}, valid loss {valid_loss.item():e}")
        train_losses.append(train_loss.item())
        valid_losses.append(valid_loss.item())
    
    
y_pred_valid_numpy = y_pred_valid.detach().numpy()
y_pred_numpy = y_pred.detach().numpy()   
    
y_pred_valid_numpy = y_pred_valid_numpy * std + mean
y_pred_numpy = y_pred_numpy * std + mean 
    
    
fig = plt.figure(figsize=(6, 5)) 
k = 3
train_idx = np.argsort(x_train[:, k])
x_train_plot = x_train[:, k][train_idx]
y_train_plot = y_train_plot[train_idx]
y_train_pred_plot = y_pred_numpy[train_idx]

plt.plot(x_train_plot, y_train_plot, color='k', label='Train data')
plt.plot(x_train_plot, y_train_pred_plot, color='r', linestyle='--', label='Train pred data')

# plt.xticks(np.linspace(-1, 1, 5))
plt.xlabel(r'$x$')
plt.ylabel(r'$y$')
plt.legend(loc=2)
plt.tight_layout()   
plt.show() 

fig = plt.figure(figsize=(6, 5)) 
k = 3

valid_idx = np.argsort(x_valid[:, k])
x_valid_plot = x_valid[:, k][valid_idx]
y_valid_plot = y_valid_plot[valid_idx]
y_valid_pred_plot = y_pred_valid_numpy[valid_idx]

plt.plot(x_valid_plot, y_valid_plot, color='b', label='Validation data')
plt.plot(x_valid_plot, y_valid_pred_plot, color='g', linestyle='--', label='Validation pred data')

# plt.xticks(np.linspace(-1, 1, 5))
plt.xlabel(r'$x$')
plt.ylabel(r'$y$')
plt.legend(loc=2)
plt.tight_layout()   
plt.show() 