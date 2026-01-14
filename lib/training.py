from .dataset_loader import CustomDataset
from torch.utils.data import random_split, Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
from torchmetrics.classification import Accuracy, Recall, ConfusionMatrix
from torchmetrics import MeanMetric
import logging
import tqdm
import numpy as np
import pandas as pd
import seaborn as sn
import matplotlib.pyplot as plt
from .base import *

logger = logging.getLogger()

def draw_confusion_matrix(confusion_matrix, labels, model_name):
    from time import time
    confusion_matrix = confusion_matrix.astype(np.float32) / confusion_matrix.sum(axis = 1)[:, None]
    dataframe = pd.DataFrame(confusion_matrix, labels, labels)
    ax = sn.heatmap(dataframe, annot = True, cmap = "flare")
    
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    plt.savefig(f"confusion_matrix/{model_name}_{int(time())}.png", dpi = 200)
    # print(dataframe)

def epoch_training(epoch : int, model : nn.Module, data : DataLoader, criterion, optimizer, label_count):
    model.train()
    logger.debug(f"Training begin...")
    device = torch.device(get_device())
    # logger.debug(device)
    
    running_loss = MeanMetric().to(device)
    accuracy     = Accuracy(task = "multiclass", num_classes = label_count).to(device)
    uar_train    = Recall(task = "multiclass", num_classes = label_count, average = 'macro').to(device)
    
    # confusion_matrix = ConfusionMatrix(task = "multiclass", num_classes = label_count).to(device) # To comment out
    
    for data in tqdm.tqdm(data, desc = f"Epoch {epoch} -   Training: "):
        # Get input
        inputs, labels = data
        inputs = inputs.to(device)
        labels = labels.to(device)
        # labels = torch.argmax(labels, dim = 1)
        
        optimizer.zero_grad()
        
        # Prediction
        outputs = model(inputs)
        
        # ~~,' ,|,'_'~~
        loss = criterion(outputs, labels)
        loss.backward()
        
        # Back Propagation
        optimizer.step()
        
        # Metrics
        running_loss(loss)
        accuracy(outputs, labels)
        uar_train(outputs, labels)
            
        # confusion_matrix(outputs, labels) # To comment out
        
    logger.debug(f"Training concluded.")
    return {
        "loss"     : running_loss.compute(),
        "accuracy" : accuracy.compute(),
        "uar"      : uar_train.compute().detach().cpu().numpy(),
        # "confusion_matrix" : confusion_matrix.compute().detach().cpu().numpy(), # To comment out
    }

def epoch_evaluation(epoch : int, model : nn.Module, data : DataLoader, criterion, label_count):
    model.eval()
    logger.debug(f"Evaluation begin...")
    device = torch.device(get_device())
    # logger.debug(device)
    
    running_loss = MeanMetric().to(device)
    accuracy     = Accuracy(task = "multiclass", num_classes = label_count).to(device)
    uar_val      = Recall(task = "multiclass", num_classes = label_count, average = 'macro').to(device)
    
    confusion_matrix = ConfusionMatrix(task = "multiclass", num_classes = label_count).to(device)
    
    with torch.no_grad():
        for d in tqdm.tqdm(data, desc = f"Epoch {epoch} - Evaluation: "):
            # Get input
            inputs, labels = d
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            # Get output
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            
            # Metrics
            running_loss(loss)
            accuracy(outputs, labels)
            uar_val(outputs, labels)
            
            confusion_matrix(outputs, labels)
    
    logger.debug(f"Evaluation concluded.")
    return {
        "loss"     : running_loss.compute(),
        "accuracy" : accuracy.compute(),
        "uar"      : uar_val.compute().detach().cpu().numpy(),
        "confusion_matrix" : confusion_matrix.compute().detach().cpu().numpy(),
    }

def standardized_training(model : nn.Module, model_name : str, dataset : CustomDataset, epoch_count : int, label_count : int, labels : list, batch_size : int = 64, shuffle : bool = True):
    model.to(torch.device(get_device()))
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr = 0.001)
    
    total_size = len(dataset)
    train_size = int(total_size * 0.8)
    eval_size = total_size - train_size
    
    train_dataset, eval_dataset = random_split(dataset, [train_size, eval_size])
    
    train_loader = DataLoader(train_dataset, batch_size = batch_size, shuffle = shuffle)
    eval_loader = DataLoader(eval_dataset, batch_size = batch_size, shuffle = False)
    
    logger.info(f"Training begin (model: {model_name}):")
    final_accuracy = 0.0
    max_accuracy = 0.0
    confusion_matrix = None
    for epoch in range(epoch_count):
        logger.debug(f"Begin EPOCH {epoch}:")
        
        train_result = epoch_training(epoch, model, train_loader, criterion, optimizer, label_count)
        # confusion_matrix = train_result["confusion_matrix"] # To comment out
        
        # draw_confusion_matrix(confusion_matrix, labels)
        
        eval_result = epoch_evaluation(epoch, model, eval_loader, criterion, label_count)
        confusion_matrix = eval_result["confusion_matrix"]
        
        # draw_confusion_matrix(confusion_matrix, labels)
        
        final_accuracy = eval_result["accuracy"]
        max_accuracy = max(max_accuracy, eval_result["accuracy"])
        
        logger.debug(f"         Train loss: {train_result["loss"]:.04f}")
        logger.debug(f"     Train Accuracy: {(train_result["accuracy"] * 100):.04f}%")
        logger.debug(f"          Train UAR: {(train_result["uar"] * 100):.04f}%")
        logger.debug(f"    Evaluation loss: {eval_result["loss"]:.04f}")
        logger.debug(f"Evaluation Accuracy: {(eval_result["accuracy"] * 100):.04f}%")
        logger.debug(f"     Evaluation UAR: {(eval_result["uar"] * 100):.04f}%")
        

    logger.info("Training completed.")
    logger.info(f"Accuracy: {final_accuracy * 100:.04f}%")
    if max_accuracy != final_accuracy:
        logger.info(f"(Max) Accuracy: {max_accuracy * 100:.04f}%")
    
    # display confusion matrix
    draw_confusion_matrix(confusion_matrix, labels, model_name)
    return max_accuracy