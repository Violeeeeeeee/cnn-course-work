import torch
import os
from tqdm import tqdm
from utils.logger import CSVLogger

class Trainer:
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, scheduler, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.exp_name = config['experiment_name']
        self.device = torch.device(config['device'])

        self.model.to(self.device)

        # Setup Logging
        self.logger = CSVLogger(
            output_dir=config['paths']['output_dir'],
            experiment_name=self.exp_name
        )
        self.best_loss = float('inf')

    def train_one_epoch(self, epoch):
        self.model.train()
        running_loss = 0.0
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [Train]")

        for i, (images, targets) in enumerate(pbar):
            images = images.to(self.device)
            targets = targets.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, targets)

            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})

        return running_loss / len(self.train_loader)

    def evaluate(self, epoch):
        self.model.eval()
        running_loss = 0.0

        with torch.no_grad():
            for images, targets in tqdm(self.val_loader, desc=f"Epoch {epoch} [Val]"):
                images = images.to(self.device)
                targets = targets.to(self.device)

                outputs = self.model(images)
                loss = self.criterion(outputs, targets)
                running_loss += loss.item()

        return running_loss / len(self.val_loader)

    def save_checkpoint(self, epoch, val_loss):
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            path = os.path.join(self.config['paths']['output_dir'], f"{self.exp_name}", f"best_model_{epoch}.pt")
            torch.save({
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'loss': val_loss,
            }, path)
            print(f"Saved best model to {path}")

    def save_config(self):
        path = os.path.join(self.config['paths']['output_dir'], f"{self.exp_name}", "config.yaml")
        os.system(f"cp configs/config.yaml {path}")


    def run(self):
        print(f"Starting training on {self.device}...")

        for epoch in range(1, self.config['training']['epochs'] + 1):
            train_loss = self.train_one_epoch(epoch)
            val_loss = self.evaluate(epoch)

            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch}: Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f} | LR: {current_lr:.6f}")

            # CSV Log
            self.logger.log(epoch, train_loss, val_loss, current_lr)

            # Scheduler Step
            if self.scheduler:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            # Save Checkpoint
            self.save_checkpoint(epoch, val_loss)
            self.save_config()
