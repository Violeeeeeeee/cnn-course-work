import torch
from torch.utils.data import DataLoader, random_split

from utils.config_loader import load_config, get_args
from utils.factories import get_loss_fn, get_optimizer, get_scheduler
from data.dataset import InfraredDataset
from modules.net import InfraredObjectDetectionCNN
from engine.trainer import Trainer

def main():
    args = get_args()
    config = load_config(args.config)

    print(f"--- Experiment: {config['experiment_name']} ---")

    full_dataset = InfraredDataset(
        root_dir=config['paths']['root_dir'],
        img_folder=config['data']['img_folder'],
        label_folder=config['data']['label_folder'],
        img_size=tuple(config['data']['img_size'])
    )

    if len(full_dataset) == 0:
        print("Dataset is empty. Exiting.")
        return

    train_size = int(config['data']['train_ratio'] * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(config['seed']))

    print(f"Dataset: {len(full_dataset)} total samples.")
    print(f"Split: {len(train_ds)} train, {len(val_ds)} val.")

    train_loader = DataLoader(
        train_ds,
        batch_size=config['data']['batch_size'],
        shuffle=True,
        num_workers=config['data']['num_workers']
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config['data']['batch_size'],
        shuffle=False,
        num_workers=config['data']['num_workers']
    )

    model = InfraredObjectDetectionCNN()
    criterion = get_loss_fn(config['training']['loss'])
    optimizer = get_optimizer(model, config)
    scheduler = get_scheduler(optimizer, config)

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config
    )

    trainer.run()

if __name__ == "__main__":
    main()
