import torch
import torch.nn as nn
import os
import pytorch_lightning as pl
import torchmetrics
from pytorch_lightning import *
from torch.nn import functional as F
from torch.utils.data import TensorDataset, DataLoader, random_split
from torchvision.datasets import MNIST
from torchvision import datasets, transforms
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from lion_pytorch import Lion

class LightningMNIST(pl.LightningModule):
    def __init__(self,lr_rate):
        super(LightningMNIST,self).__init__()
        
        # mnist image = (1, 28, 28): channel, width, height
        self.layer1 = nn.Linear(28*28,128)
        self.layer2 = nn.Linear(128,256)
        self.layer3 = nn.Linear(256,10)
        self.lr = lr_rate
        self.metric = torchmetrics.Accuracy(task="multiclass", num_classes=10)
        
    def forward(self,x):
        batch_size, channels, width, height = x.size()
        
        #(b,1,28,28) -> (b,1*28,28)
        x = x.view(batch_size,-1)
        
        x=self.layer1(x)
        x=torch.relu(x)
        
        x=self.layer2(x)
        x=torch.relu(x)
        
        x=self.layer3(x)
        x=torch.softmax(x,dim=1)
        
        return x

    def cross_entropy_loss(self, logits, labels):
        return F.nll_loss(logits,labels)
    
    def training_step(self,train_batch,batch_idx):
        x,y = train_batch
        logits = self.forward(x)
        loss = self.cross_entropy_loss(logits,y)
        
        logs = {'train_loss': loss}
        acc = self.metric(logits,y)
        acc = {'train_acc': acc}
        return {'loss': loss, 'log': logs, 'progress_bar': acc}
    
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr = self.lr)
        lr_scheduler = {'scheduler': torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma = 0.95),
                    'name': 'expo_lr'}
        return [optimizer], [lr_scheduler]
    
    def validation_step(self, val_batch, batch_idx):
        x, y = val_batch
        logits = self.forward(x)
        loss = self.cross_entropy_loss(logits, y)
        self.log("val_loss", loss)
        return {'val_loss': loss}
    
    def test_step(self, val_batch, batch_idx):
        x, y = val_batch
        logits = self.forward(x)
        loss = self.cross_entropy_loss(logits, y)
        return {'test_loss': loss}
    
    def validation_epoch_end(self, outputs):
        avg_loss = torch.stack([x['val_loss'] for x in outputs]).mean()
        tensorboard_logs = {'val_loss': avg_loss}
        return {'avg_val_loss': avg_loss, 'log': tensorboard_logs}

    def test_epoch_end(self, outputs):
        avg_loss = torch.stack([x['test_loss'] for x in outputs]).mean()
        tensorboard_logs = {'test_loss': avg_loss}
        return {'avg_test_loss': avg_loss, 'log': tensorboard_logs}
 
def prepare_data():
    transform = transforms.Compose([transforms.ToTensor(),transforms.Normalize((0.1307),(0.3081))])
    
    mnist_train = MNIST(os.getcwd(), train=True, download=True, transform=transform)
    mnist_train = [mnist_train[i] for i in range(2200)]
  
    mnist_train, mnist_val = random_split(mnist_train, [2000, 200])

    mnist_test = MNIST(os.getcwd(), train=False, download=True, transform=transform)
    mnist_test = [mnist_test[i] for i in range(3000,4000)]

    return mnist_train, mnist_val, mnist_test

  train, val, test = prepare_data()
  
  train_loader, val_loader, test_loader = DataLoader(train, batch_size=64), DataLoader(val, batch_size=64), DataLoader(test, batch_size=64)
  
  from pytorch_lightning.callbacks.early_stopping import EarlyStopping
model = LightningMNIST(lr_rate=1e-3)

early_stopping = EarlyStopping(monitor="val_loss", min_delta=0.00, patience=3, verbose=False, mode="min")
model_path = "/kaggle/working/"
checkpoint_callback = ModelCheckpoint(dirpath=model_path,filename='{epoch}-{val_loss:.2f}',
                                      monitor='val_loss', mode='min', save_top_k=3)

trainer = pl.Trainer(max_epochs=30, callbacks=[early_stopping,checkpoint_callback], 
                     default_root_dir=model_path) #gpus=1

trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
