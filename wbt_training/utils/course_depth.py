"""Deterministic D435i preprocessing for IsaacSim/MuJoCo course comparisons."""

import torch
import torch.nn.functional as F
from holosoma.managers.observation.terms.depth import WarpDepthImageObsTerm


class CourseDepthImageObsTerm(WarpDepthImageObsTerm):
    def _process_depth_images(self, depth_images, env_ids=None):
        depth = F.interpolate(
            self._crop_depth_images(depth_images).unsqueeze(1),
            size=self._resize_hw,
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).squeeze(1)
        far = self.clipping_range[1]
        depth = torch.where(depth < 0.15, far, depth.clamp(max=far))
        return self._normalize_depth_images(depth)
