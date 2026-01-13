import pandas as pd
import numpy as np
import os

from torch.utils.data import Dataset
from torchvision.io import decode_image
from PIL import Image

class CustomDataset(Dataset):
    def __init__(self, label_file : str, transform = None, label_transform = None):
        df = pd.read_csv(label_file)
        self.images = []
        self.labels = []
        
        for idx, data in df.iterrows():
            self.images.append(data.iloc[0])
            self.labels.append(data.iloc[1:])
        self.transform = transform
        self.label_transform = label_transform
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = Image.open(img_path).convert("RGB")
        label = self.labels[idx].astype(np.float32).to_numpy()
        
        if self.transform:
            image = self.transform(image)
            
        if self.label_transform:
            label = self.label_transform(label)
        
        return image, label