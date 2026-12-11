"""text_pack：离线中文文本语义包（``text_sem_pack.npz``）与对比同位嵌入包纯 NumPy O(1) 加载器。

严禁导入 ``torch`` / ``transformers`` / ``pyarrow`` / ``polars`` / ``bridge``。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

TEXT_SEM_DIM = 64
CONTRASTIVE_EMB_DIM = 64
ROLE_HEAD_DIM = 16


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return (mat / np.maximum(norms, 1e-8)).astype(np.float32)


class TextSemPack:
    """``text_sem_pack.npz`` 纯 NumPy O(1) 查表封装（单次查询 < 0.05 ms）。"""

    def __init__(
        self,
        *,
        dim: int = TEXT_SEM_DIM,
        op_keys: SequenceLike = (),
        op_emb: np.ndarray | None = None,
        char_keys: SequenceLike = (),
        char_emb: np.ndarray | None = None,
        enemy_keys: SequenceLike = (),
        enemy_emb: np.ndarray | None = None,
        device_keys: SequenceLike = (),
        device_emb: np.ndarray | None = None,
        stage_keys: SequenceLike = (),
        stage_emb: np.ndarray | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> None:
        self.dim = int(dim)
        self.meta: dict[str, Any] = dict(meta or {})
        self._zero = np.zeros((self.dim,), dtype=np.float32)

        self._op_emb = (
            np.asarray(op_emb, dtype=np.float32)
            if op_emb is not None and op_emb.size > 0
            else np.zeros((0, self.dim), dtype=np.float32)
        )
        self._op_idx: dict[str, int] = {str(k): i for i, k in enumerate(op_keys)}

        self._char_emb = (
            np.asarray(char_emb, dtype=np.float32)
            if char_emb is not None and char_emb.size > 0
            else np.zeros((0, self.dim), dtype=np.float32)
        )
        self._char_idx: dict[str, int] = {str(k): i for i, k in enumerate(char_keys)}

        self._enemy_emb = (
            np.asarray(enemy_emb, dtype=np.float32)
            if enemy_emb is not None and enemy_emb.size > 0
            else np.zeros((0, self.dim), dtype=np.float32)
        )
        self._enemy_idx: dict[str, int] = {str(k): i for i, k in enumerate(enemy_keys)}

        self._device_emb = (
            np.asarray(device_emb, dtype=np.float32)
            if device_emb is not None and device_emb.size > 0
            else np.zeros((0, self.dim), dtype=np.float32)
        )
        self._device_idx: dict[str, int] = {str(k): i for i, k in enumerate(device_keys)}

        self._stage_emb = (
            np.asarray(stage_emb, dtype=np.float32)
            if stage_emb is not None and stage_emb.size > 0
            else np.zeros((0, self.dim), dtype=np.float32)
        )
        self._stage_idx: dict[str, int] = {str(k): i for i, k in enumerate(stage_keys)}

    @classmethod
    def empty(cls, dim: int = TEXT_SEM_DIM) -> TextSemPack:
        return cls(dim=dim)

    @classmethod
    def load(cls, path: Path | str) -> TextSemPack:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"找不到离线文本语义包: {p}")
        with np.load(p, allow_pickle=False) as zf:
            meta: dict[str, Any] = {}
            if "meta_json" in zf:
                raw_m = zf["meta_json"]
                m_str = str(raw_m.item() if getattr(raw_m, "ndim", 0) == 0 else raw_m)
                if m_str:
                    meta = json.loads(m_str)
            dim = int(meta.get("dim") or TEXT_SEM_DIM)
            return cls(
                dim=dim,
                op_keys=zf["op_keys"].tolist() if "op_keys" in zf else (),
                op_emb=zf["op_emb"] if "op_emb" in zf else None,
                char_keys=zf["char_keys"].tolist() if "char_keys" in zf else (),
                char_emb=zf["char_emb"] if "char_emb" in zf else None,
                enemy_keys=zf["enemy_keys"].tolist() if "enemy_keys" in zf else (),
                enemy_emb=zf["enemy_emb"] if "enemy_emb" in zf else None,
                device_keys=zf["device_keys"].tolist() if "device_keys" in zf else (),
                device_emb=zf["device_emb"] if "device_emb" in zf else None,
                stage_keys=zf["stage_keys"].tolist() if "stage_keys" in zf else (),
                stage_emb=zf["stage_emb"] if "stage_emb" in zf else None,
                meta=meta,
            )

    @property
    def is_loaded(self) -> bool:
        return len(self._op_idx) > 0 or len(self._char_idx) > 0 or len(self._enemy_idx) > 0

    @staticmethod
    def make_loadout_key(char_id: str, skill_index: int = 0, module_id: str = "") -> str:
        mod = str(module_id or "none").strip() or "none"
        return f"{char_id}#s{int(skill_index)}#m{mod}"

    def lookup_operator_loadout(
        self,
        char_id: str,
        skill_index: int = 0,
        module_id: str = "",
    ) -> np.ndarray:
        """O(1) 查询 ``(char_id, skill_index, module_id)`` 的 64 维语义向量。"""
        k1 = self.make_loadout_key(char_id, skill_index, module_id)
        idx = self._op_idx.get(k1)
        if idx is not None:
            return self._op_emb[idx]
        if module_id:
            k2 = self.make_loadout_key(char_id, skill_index, "")
            idx = self._op_idx.get(k2)
            if idx is not None:
                return self._op_emb[idx]
        if skill_index != 0:
            k3 = self.make_loadout_key(char_id, 0, "")
            idx = self._op_idx.get(k3)
            if idx is not None:
                return self._op_emb[idx]
        c_idx = self._char_idx.get(str(char_id))
        if c_idx is not None:
            return self._char_emb[c_idx]
        return self._zero

    def lookup_enemy(self, enemy_id: str) -> np.ndarray:
        idx = self._enemy_idx.get(str(enemy_id))
        if idx is not None:
            return self._enemy_emb[idx]
        return self._zero

    def lookup_device(self, unit_id: str) -> np.ndarray:
        idx = self._device_idx.get(str(unit_id))
        if idx is not None:
            return self._device_emb[idx]
        return self._zero

    def lookup_stage(self, stage_id: str) -> np.ndarray:
        idx = self._stage_idx.get(str(stage_id))
        if idx is not None:
            return self._stage_emb[idx]
        return self._zero


class ContrastiveSubPack:
    """``m1_contrastive_pack.npz`` 纯 NumPy 推理与查表封装（同位替代嵌入 64 维 + 职能头 16 维）。"""

    def __init__(
        self,
        *,
        weights: Mapping[str, np.ndarray] | None = None,
        op_keys: SequenceLike = (),
        z_sub: np.ndarray | None = None,
        role_probs: np.ndarray | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> None:
        self.weights: dict[str, np.ndarray] = {
            str(k): np.asarray(v, dtype=np.float32) for k, v in (weights or {}).items()
        }
        self.meta: dict[str, Any] = dict(meta or {})
        self._op_idx: dict[str, int] = {str(k): i for i, k in enumerate(op_keys)}
        self._z_sub = (
            np.asarray(z_sub, dtype=np.float32)
            if z_sub is not None and z_sub.size > 0
            else np.zeros((0, CONTRASTIVE_EMB_DIM), dtype=np.float32)
        )
        self._role_probs = (
            np.asarray(role_probs, dtype=np.float32)
            if role_probs is not None and role_probs.size > 0
            else np.zeros((0, ROLE_HEAD_DIM), dtype=np.float32)
        )

    @classmethod
    def empty(cls) -> ContrastiveSubPack:
        return cls()

    @classmethod
    def load(cls, path: Path | str) -> ContrastiveSubPack:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"找不到对比学习权重包: {p}")
        with np.load(p, allow_pickle=False) as zf:
            meta: dict[str, Any] = {}
            if "meta_json" in zf:
                raw_m = zf["meta_json"]
                m_str = str(raw_m.item() if getattr(raw_m, "ndim", 0) == 0 else raw_m)
                if m_str:
                    meta = json.loads(m_str)
            weights = {
                k: zf[k]
                for k in zf.files
                if k not in ("meta_json", "op_keys", "z_sub", "role_probs")
            }
            return cls(
                weights=weights,
                op_keys=zf["op_keys"].tolist() if "op_keys" in zf else (),
                z_sub=zf["z_sub"] if "z_sub" in zf else None,
                role_probs=zf["role_probs"] if "role_probs" in zf else None,
                meta=meta,
            )

    @property
    def is_loaded(self) -> bool:
        return bool(self._op_idx or ("in_w" in self.weights))

    @staticmethod
    def _gelu(x: np.ndarray) -> np.ndarray:
        # 精确 GELU 近似（与 PyTorch nn.GELU() 数值偏差 < 1e-4，或使用 erf）
        return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * (x * x * x))))

    @staticmethod
    def _layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        mean = x.mean(axis=-1, keepdims=True)
        var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
        return ((x - mean) / np.sqrt(var + eps)) * w + b

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        x_clip = np.clip(x, -40.0, 40.0)
        return (1.0 / (1.0 + np.exp(-x_clip))).astype(np.float32)

    def infer_numpy(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """纯 NumPy 前向推理 3 层残差 MLP，返回 ``(z_sub [..., 64], role_probs [..., 16])``。"""
        arr = np.asarray(x, dtype=np.float32)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]

        if "in_w" not in self.weights:
            b = arr.shape[0]
            z0 = np.zeros((b, CONTRASTIVE_EMB_DIM), dtype=np.float32)
            r0 = np.zeros((b, ROLE_HEAD_DIM), dtype=np.float32)
            return (z0[0], r0[0]) if single else (z0, r0)

        w = self.weights
        if "x_mean" in w and "x_std" in w:
            arr = (arr - w["x_mean"]) / np.maximum(w["x_std"], 1e-6)
        in_dim = int(w["in_w"].shape[1])
        if arr.shape[1] < in_dim:
            pad = np.zeros((arr.shape[0], in_dim - arr.shape[1]), dtype=np.float32)
            arr = np.concatenate((arr, pad), axis=1)
        elif arr.shape[1] > in_dim:
            arr = arr[:, :in_dim]

        h = arr @ w["in_w"].T + w["in_b"]
        h = self._layernorm(h, w["in_ln_w"], w["in_ln_b"])
        h = self._gelu(h)

        # 3 层残差块
        for layer_idx in range(3):
            p = f"blk{layer_idx}_"
            r = self._layernorm(h, w[f"{p}ln1_w"], w[f"{p}ln1_b"])
            r = r @ w[f"{p}fc1_w"].T + w[f"{p}fc1_b"]
            r = self._gelu(r)
            r = r @ w[f"{p}fc2_w"].T + w[f"{p}fc2_b"]
            h = h + r

        h = self._layernorm(h, w["out_ln_w"], w["out_ln_b"])
        emb_raw = h @ w["emb_w"].T + w["emb_b"]
        if "emb_skip_w" in w:
            res_scale = float(w["emb_res_scale"].item()) if "emb_res_scale" in w else 1.0
            skip_emb = arr @ w["emb_skip_w"].T
            if "emb_skip_b" in w:
                skip_emb = skip_emb + w["emb_skip_b"]
            emb_raw = skip_emb + res_scale * emb_raw
        z = _l2_normalize_rows(emb_raw)
        role_logits = h @ w["role_w"].T + w["role_b"]
        if "role_skip_w" in w and "role_skip_b" in w:
            role_logits = role_logits + arr @ w["role_skip_w"].T + w["role_skip_b"]
        roles = self._sigmoid(role_logits)
        return (z[0], roles[0]) if single else (z, roles)

    def lookup_or_infer(
        self,
        key: str,
        x_fallback: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        idx = self._op_idx.get(key)
        if idx is not None:
            return self._z_sub[idx], self._role_probs[idx]
        if x_fallback is not None and "in_w" in self.weights:
            return self.infer_numpy(x_fallback)
        return np.zeros((CONTRASTIVE_EMB_DIM,), dtype=np.float32), np.zeros(
            (ROLE_HEAD_DIM,), dtype=np.float32
        )


SequenceLike = Any
