#!/usr/bin/env python

import numpy as np
import os
import pandas as pd
import pathlib
import sys
from torch.utils.data import TensorDataset, DataLoader
import torch

from utils import TemporaryNumpySeed
from learning import (MLP,
                      init_weights,
                      train_model,
                      save_model_states)

def random_split(x: np.ndarray,
                 split_sizes: list,
                 seed: int):
    n = len(x)
    assert np.sum(split_sizes) == n

    order = np.arange(n)

    with TemporaryNumpySeed(seed):
        np.random.shuffle(order)

    x = x[order,:]

    split_data = list()
    start = 0
    for s in split_sizes:
        split_data.append(x[start:start+s,:])
        start += s
    return split_data


def train(df: pd.DataFrame,
          input_var: list,
          output_var: list,
          output_path: str,
          hidden_layers: list,
          train_ratio: float=0.8,
          batch_size: int=128,
          plot_errors: bool=False,
          seed: int = None,
          max_epoch: int = 10000,
          patience: int = 1000,
          max_number_of_rounds: int = 5,
          stable_epochs: int = 500):  # 新增 seed 参数

    nsamples, _ = df.shape

    x = torch.zeros((nsamples, len(input_var )))
    y = torch.zeros((nsamples, len(output_var)))

    xshift = []
    xscale = []

    for i, name in enumerate(input_var):
        data = df[name].to_numpy()
        shift = np.mean(data)
        scale = np.std(data)
        data = (data - shift) / scale
        x[:,i] = torch.from_numpy(data)
        xshift.append(shift)
        xscale.append(scale)

    yshift = []
    yscale = []

    for i, name in enumerate(output_var):
        data = df[name].to_numpy()
        shift = np.mean(data)
        scale = np.std(data)
        data = (data - shift) / scale
        y[:,i] = torch.from_numpy(data)
        yshift.append(shift)
        yscale.append(scale)

    nx, input_dims  = np.shape(x)
    ny, output_dims = np.shape(y)

    if nx != ny:
        raise ValueError(f"mismatch in number of samples between x and y: {nx} != {ny}")
    n = nx

    train_size = int(train_ratio * n)
    nbatches = (train_size + batch_size - 1) // batch_size
    train_size = nbatches * batch_size

    val_size = n - train_size

    # 如果没有指定 seed，则使用默认
    if seed is None:
        seed = 98765
    x_train, x_valid = random_split(x, [train_size, val_size], seed)
    y_train, y_valid = random_split(y, [train_size, val_size], seed)


    print(f"input dimensions {input_dims}, output dimensions {output_dims}")
    print(f"training set size: {len(x_train)} ({nbatches} batches)")
    print(f"validation set size: {len(x_valid)}")

    data_set = TensorDataset(x_train, y_train)
    data_loader = DataLoader(data_set,
                             batch_size=batch_size,
                             shuffle=True)

    model = MLP(input_dims, output_dims, hidden_layers)
    model.apply(init_weights)
    
    if torch.cuda.is_available():
        print (f"cuda is available")
    else:
        print (f"cuda is unavailable")

    model, train_losses, valid_losses = train_model(model,
                                                    data_loader,
                                                    x_valid,
                                                    y_valid,
                                                    lr=0.1,
                                                    max_epoch=max_epoch,
                                                    patience=patience,
                                                    max_number_of_rounds=max_number_of_rounds,
                                                    #device=torch.device('cuda'),
                                                    info_every=100)

    # 取最后 stable_epochs 个 epoch
    n_stable = min(stable_epochs, len(valid_losses))
    stable_train_losses = train_losses[-n_stable:]
    stable_valid_losses = valid_losses[-n_stable:]
    mean_stable_train_loss = np.mean(stable_train_losses)
    mean_stable_valid_loss = np.mean(stable_valid_losses)

    if plot_errors:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        epochs = np.arange(len(train_losses))
        ax.plot(epochs, train_losses, '-', label='training loss')
        ax.plot(epochs, valid_losses, '-', label='validation loss')
        ax.axhline(mean_stable_train_loss, color='b', linestyle='--', label='stable train mean')
        ax.axhline(mean_stable_valid_loss, color='r', linestyle='--', label='stable valid mean')
        ax.set_xlabel('epoch')
        ax.set_ylabel('loss')
        ax.set_yscale('log')
        ax.legend()
        # plt.show()

    if output_path is not None:
        save_model_states(model,
                          xshift=xshift,
                          xscale=xscale,
                          yshift=yshift,
                          yscale=yscale,
                          path=output_path)
    
    ninput = len(input_var)
    noutput = len(output_var)
    import matplotlib.pyplot as plt2
    fig, axes = plt2.subplots(nrows=2*noutput,
                             ncols=ninput,
                             figsize=(30, 12),
                             sharey='col',
                             gridspec_kw = {'wspace':0, 'hspace':0})
    
    axe = axes.ravel()
    
    y_train_pred = model(x_train)
    y_valid_pred = model(x_valid)
    for i, name in enumerate(input_var):
        x_train[:,i] = x_train[:,i]*xscale[i]+xshift[i]
        x_valid[:,i] = x_valid[:,i]*xscale[i]+xshift[i]
        
    for i, name in enumerate(output_var):
        y_train[:,i] = y_train[:,i]*yscale[i]+yshift[i]
        y_valid[:,i] = y_valid[:,i]*yscale[i]+yshift[i]
        y_train_pred[:,i] = y_train_pred[:,i]*yscale[i]+yshift[i]
        y_valid_pred[:,i] = y_valid_pred[:,i]*yscale[i]+yshift[i]
    
    y_train_pred = y_train_pred.detach().numpy()
    y_valid_pred = y_valid_pred.detach().numpy()
    for i, ax in enumerate(axe):
        if i%ninput == 0:
            ax.set_ylabel(output_var[i//(2*ninput)])
        ax.set_xlabel(input_var[i%ninput])
        if i%(2*ninput) < ninput:
            train_idx = np.argsort(x_train[:, i%(2*ninput)])
            x_train_plot = x_train[:, i%(2*ninput)][train_idx]
            y_train_plot = y_train[:, i//(2*ninput)][train_idx]
            y_train_pred_plot = y_train_pred[:, i//(2*ninput)][train_idx]
            ax.plot(x_train_plot, y_train_plot, color='k', label='Train data')
            ax.plot(x_train_plot, y_train_pred_plot, color='r', linestyle='--', label='Train pred data')
        else:
            valid_idx = np.argsort(x_valid[:, i%(2*ninput)-ninput])
            x_valid_plot = x_valid[:, i%(2*ninput)-ninput][valid_idx]
            y_valid_plot = y_valid[:, i//(2*ninput)][valid_idx]
            y_valid_pred_plot = y_valid_pred[:, i//(2*ninput)][valid_idx]
            ax.plot(x_valid_plot, y_valid_plot, color='k', label='Validation data')
            ax.plot(x_valid_plot, y_valid_pred_plot, color='r', linestyle='--', label='Validation pred data')
        ax.legend()
    # plt2.show()
    
    for i in range(y_valid.shape[0]):
        for j in range(y_valid.shape[1]):
            d = abs(y_valid[i,j]-y_valid_pred[i,j])/abs(y_valid[i,j])
            if d>0.05:
                print(x_valid[i,:],y_valid[i,j],y_valid_pred[i,j])
    
    
    return mean_stable_train_loss, mean_stable_valid_loss



def main(argv):
    import argparse
    parser = argparse.ArgumentParser(description='Train neural network to build a surrogate.')
    parser.add_argument('csv', type=str, help="The data to train on.")
    parser.add_argument('--output-dir', type=str, required=True, help="Where to save the trained surrogate states.")
    args = parser.parse_args(argv)

    output_dir = args.output_dir
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    
    # change
    # eq, max_epoch=5000, patience = 1000, max_number_of_rounds = 4, seed = 12345
    n_runs = 10
    train_losses_stable = []
    val_losses_stable = []
    for i in range(n_runs):
        print(f"=== Training run {i+1}/{n_runs} ===")
        seed = np.random.randint(0, 1_000_000)
        train_losses, val_losses = train(df=df,
                                         input_var=["A0", "v"],
                                         output_var=["eq_D", "eq_hmin", "eq_hmax"],
                                         output_path=os.path.join(output_dir, "eq.pkl"),
                                         hidden_layers = 3 * [32],
                                         batch_size=20,
                                         plot_errors=True,
                                         seed=seed,
                                         max_epoch=5000,
                                         patience=1000,
                                         max_number_of_rounds=4)
        train_losses_stable.append(train_losses)
        val_losses_stable.append(val_losses)

    train_losses_stable = np.array(train_losses_stable)
    val_losses_stable = np.array(val_losses_stable)
    mean_train_loss_stable = np.mean(train_losses_stable)
    mean_val_loss_stable = np.mean(val_losses_stable)
    
    print(f"Mean stable training loss over {n_runs} runs: {mean_train_loss_stable:.6f}")
    print(f"Mean stable validation loss over {n_runs} runs: {mean_val_loss_stable:.6f}")
    
    # 保存结果到 CSV
    result_file = os.path.join(output_dir, "loss_eq.csv")
    pd.DataFrame({
        "run": np.arange(1, n_runs+1),
        "stable_train_loss": train_losses_stable,
        "stable_val_loss": val_losses_stable
    }).to_csv(result_file, index=False)
    print(f"Stable training and validation losses saved to {result_file}")
#    
#    # st, max_epoch=10000, patience = 1000, max_number_of_rounds = 5, seed = 12345
#    train(df=df,
#          input_var=["A0", "v", "mu", "Fext"],
#          output_var=["stretch_D0", "stretch_D1"],
#          output_path=os.path.join(output_dir, "st.pkl"),
#          hidden_layers = 3 * [32],
#          batch_size=64,
#          plot_errors=True)
#    
#    # re, max_epoch=10000, patience = 1000, max_number_of_rounds = 5, seed = 12345
#    train(df=df,
#          input_var=["A0", "v", "mu", "kb", "etam"],
#          output_var=["re_tc"],
#          output_path=os.path.join(output_dir, "re.pkl"),
#          hidden_layers = 3 * [32],
#          batch_size=20,
#          plot_errors=True)
#    
#    # fl, max_epoch=10000, patience = 1500, max_number_of_rounds = 6, seed = 98765
#    train(df=df,
#          input_var=["A0", "v", "mu", "kb", "etam"],
#          output_var=["FWHM"],
#          output_path=os.path.join(output_dir, "fl.pkl"),
#          hidden_layers = 3 * [32],
#          batch_size=64,
#          plot_errors=True)
    

if __name__ == "__main__":
    main(sys.argv[1:])
