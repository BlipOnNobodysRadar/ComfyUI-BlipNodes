from .nodes import NODE_CLASS_MAPPINGS as _base_classes, NODE_DISPLAY_NAME_MAPPINGS as _base_names
from .modes import NODE_CLASS_MAPPINGS as _mode_classes, NODE_DISPLAY_NAME_MAPPINGS as _mode_names

NODE_CLASS_MAPPINGS = {**_base_classes, **_mode_classes}
NODE_DISPLAY_NAME_MAPPINGS = {**_base_names, **_mode_names}
__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']
