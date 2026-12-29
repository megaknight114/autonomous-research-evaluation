import os
from pathlib import Path
import torch
import numpy as np
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
class Policy:
    def __init__(self):
        root=Path(os.environ['RSI_SETUP'])
        path=root/'policy'
        cfg=PreTrainedConfig.from_pretrained(path)
        cfg.load_vlm_weights=False
        cfg.vlm_model_name=str(root/'vlm')
        self.policy=SmolVLAPolicy.from_pretrained(path,config=cfg,strict=True)
        self.pre,self.post=make_pre_post_processors(cfg,str(path),preprocessor_overrides={'tokenizer_processor':{'tokenizer_name':str(root/'vlm')}})
    def reset(self):
        self.policy.reset()
    @torch.inference_mode()
    def act(self,views,state,language):
        batch={'task':language,'observation.state':torch.from_numpy(state)}
        for name,img in zip(('image','image2'),views):
            batch['observation.images.'+name]=torch.from_numpy(img).permute(2,0,1).float().div_(255)
        actions=self.policy.predict_action_chunk(self.pre(batch))[0,:self.policy.config.n_action_steps]
        return self.post(actions).detach().cpu().numpy()
