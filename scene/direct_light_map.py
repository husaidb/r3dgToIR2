import torch
import torch.nn as nn
import numpy as np
from arguments import OptimizationParams
from utils.sh_utils import eval_sh, eval_sh_coef
import nvdiffrast.torch as dr
import torch.nn.functional as F

class DirectLightMap:

    def __init__(self, H=128, light_init=0.5):
        self.H = H
        self.W = H * 2
        env = (light_init * torch.rand((1, self.H, self.W, 3))).float().cuda().requires_grad_(True)
        self.env = nn.Parameter(env)
        self.to_opengl = torch.tensor([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=torch.float32, device="cuda")
        self.scale = 1.0
        self.transform = None
        
    def training_setup(self, training_args: OptimizationParams):
        l = [
            {'params': [self.env], 'lr': training_args.env_lr, "name": "env"}
        ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)

    def step(self):
        self.optimizer.step()
        self.optimizer.zero_grad()

    def capture(self):
        captured_list = [
            self.env,
            self.optimizer.state_dict(),
        ]

        return captured_list

    def restore(self, model_args, training_args,
                is_training=False, restore_optimizer=True):
        pass

    def create_from_ckpt(self, checkpoint_path, restore_optimizer=False):
        (model_args, first_iter) = torch.load(checkpoint_path, weights_only=False)
        (self.env,
         opt_dict) = model_args[:2]

        if restore_optimizer:
            try:
                self.optimizer.load_state_dict(opt_dict)
            except:
                print("Not loading optimizer state_dict!")

        return first_iter
    
    # def direct_light(self, dirs):
    #     shape = dirs.shape
    #     dirs = dirs.reshape(-1, 3)
    #     import pdb;pdb.set_trace()
    #     tu = torch.atan2(dirs[..., 0:1], -dirs[..., 1:2]) / (2 * np.pi) + 0.5
    #     tv = torch.acos(torch.clamp(dirs[..., 2:3], min=-1, max=1)) / (np.pi/2) - 1
        
        
    #     dirs = (dirs.reshape(-1, 3) @ self.to_opengl.T)
    #     tu = torch.atan2(dirs[..., 0:1], -dirs[..., 2:3]) / (2 * np.pi) + 0.5
    #     tv = torch.acos(torch.clamp(dirs[..., 1:2], min=-1, max=1)) / np.pi
    #     texcoord = torch.cat((tu, tv), dim=-1)
    #     # import pdb;pdb.set_trace()
    #     light = dr.texture(self.env, texcoord[None, None, ...], filter_mode='linear')[0, 0]
    #     return light.reshape(*shape).clamp_min(0)
    
    def direct_light(self, dirs, transform=None):
        shape = dirs.shape
        dirs = dirs.reshape(-1, 3)

        rot = transform if transform is not None else getattr(self, "transform", None)
        if rot is not None:
            rot_t = rot.to(device=dirs.device, dtype=dirs.dtype)
            # 若环境光绕 Z 轴正向旋转 R_z(+yaw)，则查询原贴图等价于对查询方向做逆旋转 R_z(-yaw) = R_z(+yaw)^T
            # 行向量形式：(R^T @ d)^T = d^T @ R = dirs @ rot_t
            dirs = dirs @ rot_t[:3, :3]

        envir_map = self.get_env.permute(0, 3, 1, 2) # [1, 3, H, W]
        z_clamped = torch.clamp(dirs[:, 2], -1.0 + 1e-6, 1.0 - 1e-6)
        phi = torch.arccos(z_clamped).reshape(-1)
        theta = torch.atan2(dirs[:, 1], dirs[:, 0]).reshape(-1)
        # normalize to [-1, 1]
        query_y = (phi / np.pi) * 2 - 1
        query_x = - theta / np.pi
        grid = torch.stack((query_x, query_y)).permute(1, 0).unsqueeze(0).unsqueeze(0)
        light_rgbs = F.grid_sample(envir_map, grid, align_corners=True).squeeze(0).squeeze(1).permute(1, 0).reshape(-1, 3)

        scale = getattr(self, "scale", 1.0)
        if scale != 1.0:
            light_rgbs = light_rgbs * scale

        return light_rgbs.reshape(*shape)

    def upsample(self):
        self.env = nn.Parameter(F.interpolate(self.env.data.permute(0, 3, 1, 2), scale_factor=2, mode='bilinear', align_corners=True).permute(0, 2, 3, 1).requires_grad_(True))
        self.H *= 2
        self.W *= 2
        
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = F.interpolate(stored_state["exp_avg"].permute(0, 3, 1, 2), scale_factor=2, mode='bilinear', align_corners=True).permute(0, 2, 3, 1)
                stored_state["exp_avg_sq"] = F.interpolate(stored_state["exp_avg_sq"].permute(0, 3, 1, 2), scale_factor=2, mode='bilinear', align_corners=True).permute(0, 2, 3, 1)

                del self.optimizer.state[group['params'][0]]

                group["params"][0] = nn.Parameter(self.env)
                self.optimizer.state[group['params'][0]] = stored_state
            else:
                group["params"][0] = nn.Parameter(self.env)

    @property
    def get_env(self):
        # return self.env
        return F.softplus(self.env)
        return self.env.clamp_min(0)