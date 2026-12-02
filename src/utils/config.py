from pathlib import Path
import yaml

class ConfigLoader:
    @staticmethod
    def load(path) -> dict:
        path = Path(path)
        with open(path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        parent = config.pop("extends", None)
        if parent:
            base = ConfigLoader.load(path.parent / parent)
            config = ConfigLoader._merge(base, config)
        return config

    @staticmethod
    def _merge(base: dict, child: dict) -> dict:
        merged = dict(base)
        for key, value in child.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = ConfigLoader._merge(merged[key], value)
            else:
                merged[key] = value
        return merged