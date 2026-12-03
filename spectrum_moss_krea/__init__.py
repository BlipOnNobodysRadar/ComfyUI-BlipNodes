from .spectrum import ApplyKrea, ApplyMoss

NODE_CLASS_MAPPINGS = {"SpectrumApplyMOSSImage": ApplyMoss, "SpectrumApplyKrea2": ApplyKrea}
NODE_DISPLAY_NAME_MAPPINGS = {"SpectrumApplyMOSSImage": "Spectrum Apply MOSS-Image",
                              "SpectrumApplyKrea2": "Spectrum Apply Krea 2"}
