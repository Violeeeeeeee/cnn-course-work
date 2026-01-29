├── configs
│   └── config.yaml
└── src
    ├── data
    │   ├── __init__.py
    │   └── dataset.py
    ├── modules
    │   ├── __init__.py
    │   └── net.py
    ├── engine
    │   ├── __init__.py
    │   └── trainer.py
    ├── utils
    │   ├── __init__.py
    │   ├── config_loader.py
    │   ├── factories.py
    │   └── logger.py
    └── main.py

run model
```bash
python src/main.py --config configs/config.yaml
```
