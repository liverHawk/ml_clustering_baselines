from pathlib import Path
import yaml


class Config:
    def __init__(self, config_path: Path):
        self.config = self._load_config(config_path)
    
    def _load_config(self, config_path: Path):
        if not config_path.suffix == ".yaml":
            raise ValueError("Config file must be a YAML file")
        
        with open(config_path, "r") as f:
            config = yaml.load(f, Loader=yaml.FullLoader)
        return config

    def get(self, key: str):
        return self.config[key]
    
    def get_all(self) -> dict:
        """全ての設定を取得"""
        return self.config.copy()