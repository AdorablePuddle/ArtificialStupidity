# logging
import logging
import sys
import time

logger = logging.getLogger()
log_format = "[%(asctime)s][%(filename)s:%(lineno)d] %(levelname)s - %(message)s"
formatter = logging.Formatter(log_format)

log_level = logging.INFO

file_handler = logging.FileHandler(filename = f"logs/log_{time.time()}.txt", encoding = "utf-8", mode = "w")
file_handler.setLevel(log_level)
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(log_level)
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

logger.setLevel(log_level)

# dataset
dataset_name = "flowers"

# Create data file
import os
import pandas as pd
import torch
from torch.cuda import is_available

label_count = 0
data = {}
labels = []
labelling = []

def scan_folder(label : str, path : str):
    global labelling
    for file in os.listdir(path):
        labelling.append((f"{path}/{file}", data[label]))

def scan():
    global label_count
    for label in os.listdir(f"data/{dataset_name}"):
        if os.path.isdir(f"data/{dataset_name}/{label}"):
            data[label] = label_count
            labels.append(label)
            label_count += 1
            scan_folder(label, f"data/{dataset_name}/{label}")

def transfer():
    global labelling
    csv = pd.DataFrame(labelling)
    csv.to_csv(f"data/{dataset_name}/data.csv", index = False)

def label_counting():
    global label_count
    label_count = 0
    for label in os.listdir(f"data/{dataset_name}"):
        if os.path.isdir(f"data/{dataset_name}/{label}"):
            data[label] = label_count
            labels.append(label)
            label_count += 1
    

if not os.path.isfile(f"data/{dataset_name}/data.csv"):
    logger.info("Creating csv file.")
    scan()
    transfer()
else:
    label_counting()

logger.info(f"Label count: {label_count}")
logger.info(f"PyTorch version: {torch.__version__}")
logger.info(f"Cuda? {is_available()}")

# create transformation
import torchvision.transforms as tf
import torchvision.transforms.v2 as tfv2

base = tf.Compose([
    tf.Resize(256),
    tf.CenterCrop(256),
    tf.ToTensor(),
])

augmented_rotation = tf.Compose([
    tf.Resize(256),
    tf.CenterCrop(256),
    tf.RandomRotation(10),
    tf.ToTensor(),
])

augmented_perspective = tf.Compose([
    tf.Resize(256),
    tf.CenterCrop(256),
    tf.RandomPerspective(),
    tf.ToTensor(),
])

augmented_both = tf.Compose([
    # tfv2.ToDtype(torch.float32, scale = True),
    tf.Resize(256),
    tf.CenterCrop(256),
    tf.RandomRotation(10),
    tf.RandomPerspective(),
    # tf.Normalize(mean = [0.5, 0.5, 0.5], std = [0.5, 0.5, 0.5]),
    tf.ToTensor(),
])

# dataset
from lib import dataset_loader as dl
import matplotlib.pyplot as plt
from PIL import Image

logger.info("Creating dataset.")
base_dataset = dl.CustomDataset(f"data/{dataset_name}/data.csv", base)
augmented_rotation_dataset = dl.CustomDataset(f"data/{dataset_name}/data.csv", augmented_rotation)
augmented_perspective_dataset = dl.CustomDataset(f"data/{dataset_name}/data.csv", augmented_perspective)
augmented_both_dataset = dl.CustomDataset(f"data/{dataset_name}/data.csv", augmented_both)

# logger.debug(dataset)

# model
from lib import models as mdl

logger.info("Creating model.")
base_model = mdl.BaseSoftmaxConvNN([3, 8, 16, 32, 64, 128], [128, 64, label_count], padding = 1)
rotate_model = mdl.BaseSoftmaxConvNN([3, 8, 16, 32, 64, 128], [128, 64, label_count], padding = 1)
perspective_model = mdl.BaseSoftmaxConvNN([3, 8, 16, 32, 64, 128], [128, 64, label_count], padding = 1)
augmented_model = mdl.BaseSoftmaxConvNN([3, 8, 16, 32, 64, 128], [128, 64, label_count], padding = 1)
# test_model = mdl.BaseSoftmaxMLP([256 * 256 * 3, 128, 128, label_count])
# test_model = mdl.BaseSoftmaxConvNN([3, 8, 16, 32, 64], [256, 64, label_count])

logger.debug(base_model)

# training
from lib import training as tr
from lib.base import *

logger.info(f"Using device: {get_device()}")
torch.device(get_device())

logger.info("Initialize training.")
base_accuracy        = tr.standardized_training(base_model       , "base_deep_model"            , base_dataset                 , 10, label_count, labels, batch_size = 128)
rotate_accuracy      = tr.standardized_training(rotate_model     , "img_rotated_deep_model"     , augmented_rotation_dataset   , 10, label_count, labels, batch_size = 128)
perspective_accuracy = tr.standardized_training(perspective_model, "img_perspectived_deep_model", augmented_perspective_dataset, 10, label_count, labels, batch_size = 128)
augmented_accuracy   = tr.standardized_training(augmented_model  , "img_augmented_deep_model"   , augmented_both_dataset       , 10, label_count, labels, batch_size = 128)

print("Accuracy:")
print(f"\tBase Deep Model                  : {base_accuracy * 100:.04}%")
print(f"\tImage Rotated Deep Model         : {rotate_accuracy * 100:.04}%")
print(f"\tImage Perspectived Deep Model    : {perspective_accuracy * 100:.04}%")
print(f"\tImage Augmented (Both) Deep Model: {augmented_accuracy * 100:.04}%")