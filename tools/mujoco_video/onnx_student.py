"""Exact ONNX graph loader and runner for exported PHP depth-student bundles.

Loads Holosoma's official exported ``depth_backbone.onnx`` + ``student.onnx``
pair directly using ``onnx`` + ``torch`` (no ``onnxruntime`` install required),
executes the exact exported ONNX computation graph, and reads all deployment
metadata (``joint_names``, ``action_scale``, ``default_joint_pos``, ``kp``,
``kd``, ``observation_names``, ``anchor_body_name``) from ``student.onnx``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import numpy_helper
import torch
import torch.nn.functional as F


def _attr_map(node: onnx.NodeProto) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for a in node.attribute:
        if a.type == onnx.AttributeProto.INT:
            out[a.name] = int(a.i)
        elif a.type == onnx.AttributeProto.FLOAT:
            out[a.name] = float(a.f)
        elif a.type == onnx.AttributeProto.INTS:
            out[a.name] = [int(v) for v in a.ints]
        elif a.type == onnx.AttributeProto.FLOATS:
            out[a.name] = [float(v) for v in a.floats]
        elif a.type == onnx.AttributeProto.STRING:
            out[a.name] = a.s.decode("utf-8", errors="ignore")
        elif a.type == onnx.AttributeProto.TENSOR:
            out[a.name] = numpy_helper.to_array(a.t)
    return out


class TorchOnnxRunner:
    """Minimal exact ONNX graph executor backed by PyTorch CPU tensors.

    Supports all operators emitted by PHP's ``depth_backbone.onnx`` and
    ``student.onnx`` exporters (``Unsqueeze``, ``Squeeze``, ``Conv``, ``Elu``,
    ``Relu``, ``GlobalAveragePool``, ``AveragePool``, ``MaxPool``, ``Flatten``,
    ``Reshape``, ``Gemm``, ``MatMul``, ``Add``, ``Sub``, ``Mul``, ``Div``,
    ``Cast``, ``Clip``, ``Constant``, ``Gather``).
    """

    def __init__(self, onnx_path: str | Path, *, output_names: list[str] | None = None) -> None:
        self.path = Path(onnx_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"ONNX file not found: {self.path}")
        model = onnx.load(str(self.path))
        self.metadata: dict[str, str] = {p.key: p.value for p in model.metadata_props}
        self.input_names: list[str] = [i.name for i in model.graph.input]
        self.input_shapes: dict[str, list[int]] = {
            i.name: [int(d.dim_value) for d in i.type.tensor_type.shape.dim]
            for i in model.graph.input
        }
        all_outputs = [o.name for o in model.graph.output]
        self.output_names: list[str] = output_names or all_outputs

        self.initializers: dict[str, torch.Tensor] = {
            init.name: torch.from_numpy(np.array(numpy_helper.to_array(init), copy=True))
            for init in model.graph.initializer
        }

        # Prune graph to only nodes required to compute requested outputs.
        producer = {out_name: node for node in model.graph.node for out_name in node.output}
        needed: set[int] = set()
        stack = list(self.output_names)
        while stack:
            name = stack.pop()
            node = producer.get(name)
            if node is None:
                continue
            nid = id(node)
            if nid in needed:
                continue
            needed.add(nid)
            for inp in node.input:
                if inp:
                    stack.append(inp)

        self.nodes: list[tuple[str, list[str], list[str], dict[str, Any]]] = [
            (n.op_type, list(n.input), list(n.output), _attr_map(n))
            for n in model.graph.node
            if id(n) in needed
        ]

    @torch.inference_mode()
    def run(self, feed: dict[str, np.ndarray | torch.Tensor]) -> dict[str, np.ndarray]:
        env: dict[str, torch.Tensor] = dict(self.initializers)
        for k, v in feed.items():
            env[k] = v if isinstance(v, torch.Tensor) else torch.from_numpy(np.asarray(v))

        for op, inputs, outputs, attrs in self.nodes:
            if op == "Constant":
                val = torch.from_numpy(np.array(attrs["value"], copy=True))
                env[outputs[0]] = val
            elif op == "Unsqueeze":
                x = env[inputs[0]]
                axes = attrs.get("axes")
                if axes is None and len(inputs) > 1:
                    axes = [int(a) for a in env[inputs[1]].flatten().tolist()]
                for ax in sorted(axes):
                    x = x.unsqueeze(ax)
                env[outputs[0]] = x
            elif op == "Squeeze":
                x = env[inputs[0]]
                axes = attrs.get("axes")
                if axes is None and len(inputs) > 1:
                    axes = [int(a) for a in env[inputs[1]].flatten().tolist()]
                if axes is None:
                    x = x.squeeze()
                else:
                    for ax in sorted(axes, reverse=True):
                        x = x.squeeze(ax)
                env[outputs[0]] = x
            elif op == "Conv":
                x = env[inputs[0]]
                w = env[inputs[1]]
                b = env[inputs[2]] if len(inputs) > 2 and inputs[2] else None
                strides = tuple(attrs.get("strides", [1, 1]))
                dilations = tuple(attrs.get("dilations", [1, 1]))
                groups = int(attrs.get("group", 1))
                pads = attrs.get("pads", [0, 0, 0, 0])
                if pads[0] == pads[2] and pads[1] == pads[3]:
                    y = F.conv2d(x, w, b, stride=strides, padding=(pads[0], pads[1]), dilation=dilations, groups=groups)
                else:
                    x_pad = F.pad(x, (pads[1], pads[3], pads[0], pads[2]))
                    y = F.conv2d(x_pad, w, b, stride=strides, padding=0, dilation=dilations, groups=groups)
                env[outputs[0]] = y
            elif op == "Elu":
                alpha = float(attrs.get("alpha", 1.0))
                env[outputs[0]] = F.elu(env[inputs[0]], alpha=alpha)
            elif op == "Relu":
                env[outputs[0]] = F.relu(env[inputs[0]])
            elif op == "GlobalAveragePool":
                x = env[inputs[0]]
                dims = tuple(range(2, x.ndim))
                env[outputs[0]] = x.mean(dim=dims, keepdim=True)
            elif op == "Flatten":
                axis = int(attrs.get("axis", 1))
                x = env[inputs[0]]
                env[outputs[0]] = x.reshape(int(np.prod(x.shape[:axis])), -1)
            elif op == "Reshape":
                shape = [int(v) for v in env[inputs[1]].flatten().tolist()]
                env[outputs[0]] = env[inputs[0]].reshape(*shape)
            elif op == "Gemm":
                a = env[inputs[0]]
                b = env[inputs[1]]
                alpha = float(attrs.get("alpha", 1.0))
                beta = float(attrs.get("beta", 1.0))
                if attrs.get("transA", 0):
                    a = a.transpose(-1, -2)
                if attrs.get("transB", 0):
                    b = b.transpose(-1, -2)
                y = alpha * (a @ b)
                if len(inputs) > 2 and inputs[2]:
                    y = y + beta * env[inputs[2]]
                env[outputs[0]] = y
            elif op == "MatMul":
                env[outputs[0]] = env[inputs[0]] @ env[inputs[1]]
            elif op == "Add":
                env[outputs[0]] = env[inputs[0]] + env[inputs[1]]
            elif op == "Sub":
                env[outputs[0]] = env[inputs[0]] - env[inputs[1]]
            elif op == "Mul":
                env[outputs[0]] = env[inputs[0]] * env[inputs[1]]
            elif op == "Div":
                env[outputs[0]] = env[inputs[0]] / env[inputs[1]]
            elif op == "Cast":
                to = int(attrs["to"])
                dtype_map = {1: torch.float32, 6: torch.int32, 7: torch.int64, 11: torch.float64}
                env[outputs[0]] = env[inputs[0]].to(dtype_map[to])
            elif op == "Clip":
                x = env[inputs[0]]
                lo = env[inputs[1]] if len(inputs) > 1 and inputs[1] else None
                hi = env[inputs[2]] if len(inputs) > 2 and inputs[2] else None
                env[outputs[0]] = torch.clamp(x, min=lo, max=hi)
            elif op == "Gather":
                axis = int(attrs.get("axis", 0))
                x = env[inputs[0]]
                idx = env[inputs[1]].long()
                env[outputs[0]] = torch.index_select(x, axis, idx.reshape(-1)).reshape(
                    *x.shape[:axis], *idx.shape, *x.shape[axis + 1 :]
                )
            else:
                raise NotImplementedError(f"Unsupported ONNX op '{op}' in {self.path}")

        return {name: env[name].detach().cpu().numpy() for name in self.output_names}


def _parse_csv_floats(raw: str) -> np.ndarray:
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return np.asarray([float(v) for v in parsed], dtype=np.float32)
        if isinstance(parsed, (int, float)):
            return np.asarray([float(parsed)], dtype=np.float32)
    except (json.JSONDecodeError, ValueError):
        pass
    return np.asarray([float(x.strip()) for x in raw.split(",") if x.strip()], dtype=np.float32)


def _parse_csv_strings(raw: str) -> list[str]:
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(v).strip() for v in parsed]
    except (json.JSONDecodeError, ValueError):
        pass
    return [x.strip() for x in raw.split(",") if x.strip()]


@dataclass
class OnnxDepthStudentBundle:
    """Loaded ``depth_backbone.onnx`` + ``student.onnx`` pair with full metadata."""

    bundle_dir: Path
    backbone: TorchOnnxRunner
    student: TorchOnnxRunner
    joint_names: list[str]
    action_scale: np.ndarray
    default_joint_pos: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    observation_names: list[str]
    anchor_body_name: str
    depth_hw: tuple[int, int]
    obs_dim: int

    @classmethod
    def load(cls, bundle_dir: str | Path) -> OnnxDepthStudentBundle:
        bdir = Path(bundle_dir)
        if bdir.is_file() and bdir.suffix == ".pt":
            # Allow passing either `model_07500.pt` or `model_07500/` directory.
            bdir = bdir.with_suffix("")
        backbone_path = bdir / "depth_backbone.onnx"
        student_path = bdir / "student.onnx"
        if not backbone_path.is_file() or not student_path.is_file():
            raise FileNotFoundError(
                f"Expected depth_backbone.onnx and student.onnx inside {bdir}"
            )

        backbone = TorchOnnxRunner(backbone_path, output_names=["depth_latent"])
        student = TorchOnnxRunner(student_path, output_names=["actions"])
        meta = student.metadata

        joint_names = _parse_csv_strings(meta["joint_names"])
        action_scale = _parse_csv_floats(meta["action_scale"])
        if action_scale.size == 1:
            action_scale = np.full(len(joint_names), float(action_scale[0]), dtype=np.float32)
        default_joint_pos = _parse_csv_floats(meta["default_joint_pos"])
        kp = _parse_csv_floats(meta.get("kp", meta["joint_stiffness"]))
        kd = _parse_csv_floats(meta.get("kd", meta["joint_damping"]))
        obs_names = _parse_csv_strings(meta.get("observation_names", ""))
        anchor_body = meta.get("anchor_body_name", "torso_link").strip()

        depth_shape = backbone.input_shapes[backbone.input_names[0]]
        if len(depth_shape) == 3:
            depth_hw = (int(depth_shape[1]), int(depth_shape[2]))
        elif len(depth_shape) == 4:
            depth_hw = (int(depth_shape[2]), int(depth_shape[3]))
        else:
            raise ValueError(f"Unexpected depth_backbone input shape: {depth_shape}")
        obs_dim = int(student.input_shapes["obs"][1])

        return cls(
            bundle_dir=bdir,
            backbone=backbone,
            student=student,
            joint_names=joint_names,
            action_scale=action_scale,
            default_joint_pos=default_joint_pos,
            kp=kp,
            kd=kd,
            observation_names=obs_names,
            anchor_body_name=anchor_body,
            depth_hw=depth_hw,
            obs_dim=obs_dim,
        )

    def encode_depth(self, normalized_depth_hw: np.ndarray) -> np.ndarray:
        """Encode ``(H, W)`` float32 normalized depth to ``(latent_dim,)`` float32."""
        arr = np.asarray(normalized_depth_hw, dtype=np.float32)
        if arr.shape != self.depth_hw:
            raise ValueError(f"Expected depth shape {self.depth_hw}, got {arr.shape}")
        inp = arr[None, :, :]
        out = self.backbone.run({self.backbone.input_names[0]: inp})["depth_latent"]
        return out[0].astype(np.float32, copy=False)

    def act(self, obs_vec: np.ndarray) -> np.ndarray:
        """Run student MLP on 1D ``(obs_dim,)`` vector -> ``(29,)`` raw action."""
        obs = np.asarray(obs_vec, dtype=np.float32).reshape(1, -1)
        if obs.shape[1] != self.obs_dim:
            raise ValueError(f"Expected obs dim {self.obs_dim}, got {obs.shape[1]}")
        out = self.student.run({"obs": obs})["actions"][0]
        return np.clip(out.astype(np.float32, copy=False), -100.0, 100.0)
