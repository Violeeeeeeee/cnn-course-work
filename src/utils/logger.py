import csv
import os
from datetime import datetime

class CSVLogger:
    def __init__(self, output_dir, experiment_name):
        os.makedirs(f"{output_dir}/{experiment_name}", exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.file_path = os.path.join(output_dir, f"{experiment_name}", f"{experiment_name}_{timestamp}.csv")

        # Headers initialization
        with open(self.file_path, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['epoch', 'train_loss', 'val_loss', 'lr', 'timestamp'])

    def log(self, epoch, train_loss, val_loss, lr):
        with open(self.file_path, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch, train_loss, val_loss, lr, datetime.now().isoformat()])
        print(f"Stats saved to {self.file_path}")
