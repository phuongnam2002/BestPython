import pytorch_lightning as pl
import torch
import torch.nn as nn
import torchmetrics
from lion_pytorch import Lion


class LightningBiLSTM(pl.LightningModule):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, dropout, batch_size, lr_rate, device):
        super(LightningBiLSTM, self).__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(hidden_dim, 4)

        self.device = device
        self.lr = lr_rate
        self.batch_size = batch_size
        self.accuracy = torchmetrics.Accuracy(task='multiclass', num_classes=4)
        self.loss = nn.CrossEntropyLoss()

    def forward(self, x, hidden):
        embs = self.embedding(x)

        out, hidden = self.lstm(embs, hidden)

        out = self.dropout(out)
        out = self.fc(out)
        out = out[:, -1]
        return out, hidden

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)

        return optimizer

    def init_hidden(self):
        return (torch.zeros(1, self.batch_size, 32), torch.zeros(1, self.batch_size, 32))

    def training_step(self, batch, batch_idx):
        h0, c0 = self.init_hidden()

        h0 = h0.to(self.device)
        c0 = c0.to(self.device)

        x, y = batch
        out, hidden = self(x, (h0, c0))
        loss = self.loss(out, y)
        acc = self.accuracy(out, y)
        pbar = {'train_acc': acc}

        self.log("train_loss", loss)
        self.log("train_acc", acc)
        return {'loss': loss, 'progress_bar': pbar}


import argparse
import yaml
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from AGNews.model.model import LightningBiLSTM
from AGNews.dataset.dataset import get_dataloader
from AGNews.dataset.DataPreprocessing import DataPreprocessing

torch.set_float32_matmul_precision('high')


def train(config):
    prepocessing = DataPreprocessing(config["max_length"], config["corpus"])
    model = LightningBiLSTM(len(prepocessing), config["batch_size"], config["embedd_size"], config["dropout"],
                            config["batch_size"],
                            config["lr_rate"], config["device"])
    model.to(config["device"])

    early_stopping = EarlyStopping(monitor="train_loss", min_delta=0.00, patience=3, verbose=False, mode="min")
    model_path = config["model_dir"] + "/Lion"
    checkpoint_callback = ModelCheckpoint(dirpath=model_path, filename='{epoch}-{train_acc:.2f}',
                                          monitor='train_loss', mode='min', save_top_k=3)

    trainer = pl.Trainer(callbacks=[early_stopping, checkpoint_callback],
                         default_root_dir=model_path, gpus=1)

    trainer.fit(model, train_dataloaders=get_dataloader("train.csv"))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='path to yaml config')
    args = parser.parse_args()

    with open(args.config, 'r') as stream:
        config = yaml.safe_load(stream)

    train(config)

