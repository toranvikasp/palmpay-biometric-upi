import yaml
import os

DEFAULT_CONFIG = {
    "db": {
        "host": "localhost",
        "user": "root",
        "password": "",
        "database": "palmpayupi"
    },
    "biometric": {
        "threshold_min": 0.88,
        "threshold_max": 0.92,
        "quality_min": 0.75,
        "palm_size_min": 0.15,
        "palm_size_max": 0.65
    },
    "security": {
        "key_path": "key.key"
    },
    "system": {
        "fps_target": 30,
        "stability_threshold": 0.02
    }
}

class Config:
    def __init__(self, path="config.yaml"):
        self.data = DEFAULT_CONFIG
        if os.path.exists(path):
            try:
                with open(path, 'r') as f:
                    self.data.update(yaml.safe_load(f))
            except Exception:
                pass
    
    def get(self, key, default=None):
        keys = key.split('.')
        val = self.data
        try:
            for k in keys:
                val = val[k]
            return val
        except (KeyError, TypeError):
            return default

cfg = Config()
