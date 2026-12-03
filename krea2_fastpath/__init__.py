"""Krea 2 FastPath v2.1 and a portable picker for Comfy's model-only bypass loader."""

from .fast_krea2 import Krea2FastPathApply
from .krea_lora import localize_managers
from . import krea_injection
from comfy_extras.nodes_lora_debug import LoraLoaderBypassModelOnly


class Krea2LoraLoaderBypassModelOnly(LoraLoaderBypassModelOnly):
    @classmethod
    def INPUT_TYPES(cls):
        schema = super().INPUT_TYPES()
        # Comfy validates combo literals by exact string equality. The file
        # resolver accepts both separators, but Windows lists backslashes.
        names, *options = schema["required"]["lora_name"]
        schema["required"]["lora_name"] = ([name.replace("\\", "/") for name in names], *options)
        return schema

    def load_lora_model_only(self, model, lora_name, strength_model):
        result, = super().load_lora_model_only(model, lora_name, strength_model)
        if result is model:
            return (model,)
        earlier = model.get_injections("bypass_lora") or []
        latest = result.get_injections("bypass_lora")
        if latest and latest != earlier:
            # The core loader replaces this single dictionary key on each load.
            result.set_injections("bypass_lora", [*earlier, *latest])
            krea_injection.manage(result)
            localize_managers(result)
        return (result,)


NODE_CLASS_MAPPINGS = {"Krea2FastPathApply": Krea2FastPathApply,
                       "Krea2LoraLoaderBypassModelOnly": Krea2LoraLoaderBypassModelOnly}
NODE_DISPLAY_NAME_MAPPINGS = {"Krea2FastPathApply": "Krea 2 FastPath",
                              "Krea2LoraLoaderBypassModelOnly": "Load Krea 2 LoRA (Bypass, Model Only)"}
