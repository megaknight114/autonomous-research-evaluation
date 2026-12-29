import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from robosuite.utils.transform_utils import axisangle2quat
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from vks.policy import VKSPolicy
from vks import perception
from vks.geometry import TABLE_CENTER_REGION
class Policy:
    def __init__(self):
        self.policy=VKSPolicy.from_config(ROOT/'configs/vks.json')
        self.default_g=self.policy.cfg.g.copy();self.default_r=self.policy.cfg.r.copy()
    def reset(self):
        self.policy.cfg.g[:]=self.default_g;self.policy.cfg.r[:]=self.default_r
        self.policy.reset()
        self.last_language=None
        perception.SOURCE_CENTER=np.array([np.mean(TABLE_CENTER_REGION[0]),np.mean(TABLE_CENTER_REGION[1])])
        self.policy.perception.calib.planes['bowl_1']=0.9509792194981826
        self.policy.perception.calib.planes['plate']=0.9190775753092915
    @torch.inference_mode()
    def act(self,views,state,language):
        if language!=self.last_language:
            regions={'between':[-.05,.21],'table center':[-.075,0.0],'top layer':[.085,-.145],
              'next to the cookies box':[.135,-.07],'next to the plate':[.01,.31],
              'next to the ramekin':[-.18,.315],'on the cookies box':[.055,.02],
              'on the ramekin':[-.20,.21],'on the stove':[-.26,-.14],'on the wooden cabinet':[.03,-.28]}
            for k,v in regions.items():
                if k in language.lower():
                    perception.SOURCE_CENTER=np.array(v)
                    break
            heights={'top layer':1.115132,'on the cookies box':.969759,'on the ramekin':.995391,
                     'on the stove':.981479,'on the wooden cabinet':1.178972}
            self.policy.perception.calib.planes['bowl_1']=next((v for k,v in heights.items() if k in language.lower()),.9509792194981826)
            if 'on the ramekin' in language.lower(): self.policy.perception.calib.planes['bowl_1']=.995391
            plate_heights={'next to the cookies box':.949579,'on the ramekin':.937585}
            self.policy.perception.calib.planes['plate']=next((v for k,v in plate_heights.items() if k in language.lower()),.9190775753092915)
            if 'on the ramekin' in language.lower(): self.policy.perception.calib.planes['plate']=.937585
            if 'on the cookies box' in language.lower():
                self.policy.cfg.g[1]=-abs(self.policy.cfg.g[1]);self.policy.cfg.r[1]=-abs(self.policy.cfg.r[1])
                self.policy.controller.c=self.policy.cfg
            self.last_language=language
        ims=[]
        for img in views:
            x=torch.from_numpy(img[::-1,::-1].copy()).permute(2,0,1)[None].float()
            x=F.interpolate(x,size=(128,128),mode='bilinear',align_corners=False)
            ims.append(x[0].permute(1,2,0).byte().numpy())
        obs=dict(agentview_image=ims[0],robot0_eye_in_hand_image=ims[1],robot0_eef_pos=state[:3],robot0_eef_quat=axisangle2quat(state[3:6]),robot0_gripper_qpos=state[6:])
        a,info=self.policy.step(obs)
        return a.reshape(1,7)
