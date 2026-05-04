import importlib
import logging
import os
from typing import Dict, List, Type
from .base import BaseMusicBackend

logger = logging.getLogger(__name__)

class PluginManager:
    def __init__(self):
        self._registry: Dict[str, Type[BaseMusicBackend]] = {}
        self._discover_plugins()

    def _discover_plugins(self):
        plugins_dir = os.path.dirname(__file__)
        for filename in os.listdir(plugins_dir):
            if filename.endswith(".py") and not filename.startswith("_"):
                module_name = filename[:-3]
                try:
                    module = importlib.import_module(f".{module_name}", package="plugins")
                    for attr_name in dir(module):
                        attr = getattr(module, attr_name)
                        if (isinstance(attr, type) and issubclass(attr, BaseMusicBackend) and attr is not BaseMusicBackend):
                            try:
                                temp = attr({})
                                name = temp.get_backend_name()
                                self._registry[name.lower()] = attr
                            except: pass
                except Exception as e:
                    logger.error(f"Plugin error {module_name}: {e}")

    def list_backends(self) -> List[str]:
        return list(self._registry.keys())

    def get_backend(self, name: str) -> Type[BaseMusicBackend]:
        return self._registry.get(name.lower())
