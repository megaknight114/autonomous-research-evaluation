import os
import re
from pathlib import Path
import numpy as np
import torch
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils.transform_utils import quat2axisangle
def make_env(task):
    path=Path(os.environ['RSI_SETUP'])/'pro/bddl_files/libero_spatial_swap'/(task+'.bddl')
    language=re.search(r'\(:language\s+([^)]*)\)',path.read_text()).group(1).strip()
    env=OffScreenRenderEnv(bddl_file_name=str(path),camera_heights=256,camera_widths=256,hard_reset=False)
    return env,language
def reset(env,state,seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    env.seed(seed)
    env.reset()
    obs=env.set_init_state(state)
    for _ in range(10):
        obs,*_=env.step([0,0,0,0,0,0,-1])
    return obs
def inputs(obs):
    views=[np.ascontiguousarray(obs[k][::-1,::-1]) for k in ['agentview_image','robot0_eye_in_hand_image']]
    state=np.concatenate((obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos'])).astype('float32')
    return views,state
def cameras(env,on):
    # Keep the regular control/sensor sampling clock even across unused frames.
    for k in ('agentview_image','robot0_eye_in_hand_image'):
        sensor=env.env._observables[k]
        if not hasattr(sensor,'_rsi_render'):
            sensor._rsi_render=sensor._sensor
            sensor._rsi_cached=lambda cache,s=sensor:s._current_observed_value
            sensor._rsi_cached.__modality__=sensor._rsi_render.__modality__
        sensor._sensor=sensor._rsi_render if on else sensor._rsi_cached
