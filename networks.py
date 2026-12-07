from __future__ import annotations
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

_IS_ROCM_HIP = bool(getattr(torch.version, "hip", None))
if _IS_ROCM_HIP:
    os.environ.setdefault("MIOPEN_DEBUG_CONV_IMPLICIT_GEMM", "0")
from backend_config import (
    HIDDEN_LAYER_1,
    HIDDEN_LAYER_2,
    GLOBAL_SIGNAL_LABELS,
    MODEL_ACTION_LABELS,
    NETWORK_INPUT_ADAPTER_MODE,
    NETWORK_INPUT_WARN_ON_ADAPT,
    NETWORK_INPUT_PAD_VALUE,
    PPO_CNN_RESBLOCKS,
    PPO_CNN_STRIDE1,
    PPO_CONV1_CHANNELS,
    PPO_CONV2_CHANNELS,
    PPO_GRU_DIM,
    PPO_HIDDEN_LAYER_1,
    PPO_HIDDEN_LAYER_2,
    PPO_MAP_CHANNELS,
    PPO_MAP_FEAT_SIZE,
    PPO_MAP_SIZE,
    PPO_SIGNAL_LABELS,
)

class BaseSignalNetwork(nn.Module):
    def __init__(
        self,
        input_size: int = len(GLOBAL_SIGNAL_LABELS),
        *,
        hidden1: int = HIDDEN_LAYER_1,
        hidden2: int = HIDDEN_LAYER_2,
        input_adapter_mode: str = NETWORK_INPUT_ADAPTER_MODE,
        warn_on_adapt: bool = NETWORK_INPUT_WARN_ON_ADAPT,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden1_size = int(hidden1)
        self.hidden2_size = int(hidden2)
        self.input_adapter_mode = input_adapter_mode
        self.warn_on_adapt = warn_on_adapt
        self._adapter_warning_emitted = False

        self.hidden1_layer = nn.Linear(self.input_size, self.hidden1_size)
        self.hidden2_layer = nn.Linear(self.hidden1_size, self.hidden2_size)

    def load_state_dict(self, state_dict, strict=True):
        key = "hidden1_layer.weight"
        if key in state_dict:
            val = state_dict[key]
            curr_val = self.state_dict()[key]
            if val.shape != curr_val.shape and val.dim() == 2 and curr_val.dim() == 2:
                out_feat, in_feat = curr_val.shape
                s_out_feat, s_in_feat = val.shape
                if out_feat == s_out_feat:
                    if s_in_feat == 26 and in_feat == 27:
                        # 26 -> 27 adaptation (inserting food_reachable at index 7)
                        new_weight = curr_val.clone()
                        new_weight[:, :7] = val[:, :7]
                        new_weight[:, 7] = 0.0
                        new_weight[:, 8:] = val[:, 7:]
                    elif s_in_feat == 23 and in_feat == 27:
                        # 23 -> 27 adaptation (no partition, no food_reachable)
                        new_weight = curr_val.clone()
                        new_weight.fill_(0.0)
                        new_weight[:, :7] = val[:, :7]
                        new_weight[:, 8:24] = val[:, 7:23]
                    else:
                        # Default fallback
                        new_weight = curr_val.clone()
                        copy_cols = min(in_feat, s_in_feat)
                        new_weight[:, :copy_cols] = val[:, :copy_cols]
                        if in_feat > s_in_feat:
                            new_weight[:, s_in_feat:] = 0.0
                    
                    state_dict[key] = new_weight
                    if not self._adapter_warning_emitted:
                        print(f"[network] Adapted hidden1_layer.weight from loaded shape {tuple(val.shape)} to target shape {tuple(curr_val.shape)}")
                        self._adapter_warning_emitted = True
        return super().load_state_dict(state_dict, strict=strict)

    def _prepare_inputs(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.dim() == 1:
            inputs = inputs.unsqueeze(0)
        if inputs.dim() != 2:
            raise ValueError(f"Expected 1D/2D tensor input, got shape={tuple(inputs.shape)}")
        if inputs.dtype != self.hidden1_layer.weight.dtype:
            inputs = inputs.to(dtype=self.hidden1_layer.weight.dtype)
        width = int(inputs.shape[1])
        if width == self.input_size:
            return inputs
        mode = self.input_adapter_mode
        if mode == "strict":
            raise ValueError(f"Input feature size mismatch: got {width}, expected {self.input_size}")
        if mode == "trim":
            if self.warn_on_adapt and not self._adapter_warning_emitted:
                print(f"[network] trim input from {width} to {self.input_size}")
                self._adapter_warning_emitted = True
            return inputs[:, -self.input_size:] if width > self.input_size else inputs
        if mode == "pad":
            if width > self.input_size:
                if self.warn_on_adapt and not self._adapter_warning_emitted:
                    print(f"[network] trim input from {width} to {self.input_size} in pad mode")
                    self._adapter_warning_emitted = True
                return inputs[:, -self.input_size:]
            pad_cols = self.input_size - width
            pad = torch.full(
                (inputs.shape[0], pad_cols),
                float(NETWORK_INPUT_PAD_VALUE),
                dtype=inputs.dtype,
                device=inputs.device,
            )
            if self.warn_on_adapt and not self._adapter_warning_emitted:
                print(f"[network] pad input from {width} to {self.input_size}")
                self._adapter_warning_emitted = True
            return torch.cat((inputs, pad), dim=1)
        raise ValueError(f"Unsupported input adapter mode: {mode}")

    def forward_features(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = self._prepare_inputs(inputs)

        x = self.hidden1_layer(inputs)
        x = torch.tanh(x)
        hidden2 = self.hidden2_layer(x)
        hidden2 = torch.tanh(hidden2)

        return inputs, hidden2

    def forward_with_activations(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        inputs = self._prepare_inputs(inputs)

        hidden1 = self.hidden1_layer(inputs)
        hidden1 = torch.tanh(hidden1)
        hidden2 = self.hidden2_layer(hidden1)
        hidden2 = torch.tanh(hidden2)

        return {
            "input": inputs.squeeze(0),
            "hidden1": hidden1.squeeze(0),
            "hidden2": hidden2.squeeze(0),
        }

class QNetwork(BaseSignalNetwork):
    def __init__(
        self,
        input_size: int = len(GLOBAL_SIGNAL_LABELS),
        *,
        hidden1: int = HIDDEN_LAYER_1,
        hidden2: int = HIDDEN_LAYER_2,
        input_adapter_mode: str = NETWORK_INPUT_ADAPTER_MODE,
    ) -> None:
        super().__init__(
            input_size,
            hidden1=hidden1,
            hidden2=hidden2,
            input_adapter_mode=input_adapter_mode,
        )
        self.value_head = nn.Linear(self.hidden2_size, 1)
        self.value_head.bias.data.zero_()
        self.advantage_head = nn.Linear(self.hidden2_size, len(MODEL_ACTION_LABELS))
        self.advantage_head.bias.data.zero_()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        _, hidden2 = self.forward_features(inputs)
        value = self.value_head(hidden2)
        advantage = self.advantage_head(hidden2)
        return value + advantage - advantage.mean(dim=1, keepdim=True)

    def forward_with_activations(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        activations = super().forward_with_activations(inputs)
        hidden2 = activations["hidden2"].unsqueeze(0)
        value = self.value_head(hidden2)
        advantage = self.advantage_head(hidden2)
        output = value + advantage - advantage.mean(dim=1, keepdim=True)
        activations["output"] = output.squeeze(0)
        activations["value"] = value.squeeze(0)
        return activations

def _ortho_init(layer: nn.Module, gain: float = 1.41421356237) -> None:
    if isinstance(layer, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(layer.weight, gain=gain)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)


class PPOMapNetwork(nn.Module):
    """Гибридная Actor-Critic сеть для PPO: эгоцентричная 2D-карта + вектор глобальных сигналов.

    После fusion-слоя ветки Actor (policy) и Critic (value) разделены на независимые
    скрытые слои, чтобы градиенты value-функции не разрушали политику.
    """

    def __init__(
        self,
        input_size: int = len(PPO_SIGNAL_LABELS),
        *,
        map_channels: int = PPO_MAP_CHANNELS,
        map_size: int = PPO_MAP_SIZE,
        conv1_channels: int = PPO_CONV1_CHANNELS,
        conv2_channels: int = PPO_CONV2_CHANNELS,
        map_feat_size: int = PPO_MAP_FEAT_SIZE,
        hidden1: int = PPO_HIDDEN_LAYER_1,
        hidden2: int = PPO_HIDDEN_LAYER_2,
    ) -> None:
        super().__init__()
        self.input_size = int(input_size)
        self.map_channels = int(map_channels)
        self.map_size = int(map_size)
        self.conv1_channels = int(conv1_channels)
        self.conv2_channels = int(conv2_channels)
        self.map_feat_size = int(map_feat_size)
        self.hidden1_size = int(hidden1)
        self.hidden2_size = int(hidden2)

        self.map_conv = nn.Sequential(
            nn.Conv2d(self.map_channels, self.conv1_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.conv1_channels, self.conv2_channels, kernel_size=3, stride=2, padding=0),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, self.map_channels, self.map_size, self.map_size)
            conv_out_dim = int(self.map_conv(dummy).shape[1])

        self.map_proj = nn.Linear(conv_out_dim, self.map_feat_size)
        fused_dim = self.input_size + self.map_feat_size

        # Ветка Actor (policy): первые input_size столбцов hidden1_layer напрямую
        # соответствуют GLOBAL_SIGNAL_LABELS для совместимости с графом сети в UI.
        self.hidden1_layer = nn.Linear(fused_dim, self.hidden1_size)
        self.hidden2_layer = nn.Linear(self.hidden1_size, self.hidden2_size)
        self.output = nn.Linear(self.hidden2_size, len(MODEL_ACTION_LABELS))

        # Независимая ветка Critic (value) после fusion-слоя
        self.critic_hidden1_layer = nn.Linear(fused_dim, self.hidden1_size)
        self.critic_hidden2_layer = nn.Linear(self.hidden1_size, self.hidden2_size)
        self.value_head = nn.Linear(self.hidden2_size, 1)

        for mod in self.map_conv:
            _ortho_init(mod, gain=1.41421356237)
        _ortho_init(self.map_proj, gain=0.25)
        _ortho_init(self.hidden1_layer, gain=1.41421356237)
        _ortho_init(self.hidden2_layer, gain=1.41421356237)
        _ortho_init(self.output, gain=0.01)
        _ortho_init(self.critic_hidden1_layer, gain=1.41421356237)
        _ortho_init(self.critic_hidden2_layer, gain=1.41421356237)
        _ortho_init(self.value_head, gain=1.0)
        self.map_conv.to(memory_format=torch.channels_last)

    def _prepare_pair(
        self,
        signals: torch.Tensor,
        ego_map: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if signals.dim() == 1:
            signals = signals.unsqueeze(0)
        if signals.dim() != 2 or int(signals.shape[1]) != self.input_size:
            raise ValueError(f"Expected signals shape (*, {self.input_size}), got {tuple(signals.shape)}")
        target_dtype = self.hidden1_layer.weight.dtype
        target_device = self.hidden1_layer.weight.device
        if signals.device != target_device or signals.dtype != target_dtype:
            signals = signals.to(device=target_device, dtype=target_dtype)

        if ego_map is None:
            ego_map = torch.zeros(
                (signals.shape[0], self.map_channels, self.map_size, self.map_size),
                dtype=target_dtype,
                device=target_device,
            )
        else:
            if ego_map.dim() == 3:
                ego_map = ego_map.unsqueeze(0)
            if (
                ego_map.device != target_device
                or ego_map.dtype != target_dtype
                or not ego_map.is_contiguous(memory_format=torch.channels_last)
            ):
                ego_map = ego_map.to(device=target_device, dtype=target_dtype, memory_format=torch.channels_last)
        return signals, ego_map

    def forward_fast(
        self,
        sig_t: torch.Tensor,
        map_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Быстрый forward для заранее подготовленных (float32, channels_last) тензоров PPO."""
        map_feat = torch.tanh(self.map_proj(self.map_conv(map_t)))
        fused = torch.cat((sig_t, map_feat), dim=1)
        actor_h2 = torch.tanh(self.hidden2_layer(torch.tanh(self.hidden1_layer(fused))))
        critic_h2 = torch.tanh(self.critic_hidden2_layer(torch.tanh(self.critic_hidden1_layer(fused))))
        return self.output(actor_h2), self.value_head(critic_h2).squeeze(-1)

    def forward_features(
        self,
        signals: torch.Tensor,
        ego_map: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sig_t, map_t = self._prepare_pair(signals, ego_map)
        map_feat = torch.tanh(self.map_proj(self.map_conv(map_t)))
        fused = torch.cat((sig_t, map_feat), dim=1)
        actor_h1 = torch.tanh(self.hidden1_layer(fused))
        actor_h2 = torch.tanh(self.hidden2_layer(actor_h1))
        critic_h1 = torch.tanh(self.critic_hidden1_layer(fused))
        critic_h2 = torch.tanh(self.critic_hidden2_layer(critic_h1))
        return sig_t, map_feat, actor_h1, actor_h2, critic_h1, critic_h2

    def forward(
        self,
        signals: torch.Tensor,
        ego_map: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, _, actor_h2, _, critic_h2 = self.forward_features(signals, ego_map)
        logits = self.output(actor_h2)
        value = self.value_head(critic_h2).squeeze(-1)
        return logits, value

    def forward_with_activations(
        self,
        signals: torch.Tensor,
        ego_map: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        sig_t, map_feat, actor_h1, actor_h2, critic_h1, critic_h2 = self.forward_features(signals, ego_map)
        logits = self.output(actor_h2)
        value = self.value_head(critic_h2)
        return {
            "input": sig_t.squeeze(0),
            "map_features": map_feat.squeeze(0),
            "hidden1": actor_h1.squeeze(0),
            "hidden2": actor_h2.squeeze(0),
            "critic_hidden1": critic_h1.squeeze(0),
            "critic_hidden2": critic_h2.squeeze(0),
            "output": logits.squeeze(0),
            "value": value.squeeze(0),
        }


class ResBlock2d(nn.Module):
    """Остаточный 2D свёрточный блок для эгоцентричной карты PPO-v2."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        _ortho_init(self.conv1, gain=1.41421356237)
        _ortho_init(self.conv2, gain=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.conv1(x))
        out = self.conv2(out)
        return F.relu(x + out)


class PPORecurrentResNet(nn.Module):
    """Gen-2 чистый 1-step Actor-Critic: ResNet CNN (channels_last) + LayerNorm/SiLU + residual GRU."""

    def __init__(
        self,
        sig_dim: int = len(PPO_SIGNAL_LABELS),
        *,
        map_channels: int = PPO_MAP_CHANNELS,
        map_size: int = PPO_MAP_SIZE,
        base_ch: int = PPO_CONV1_CHANNELS,
        out_ch: int | None = PPO_CONV2_CHANNELS,
        map_feat: int | None = PPO_MAP_FEAT_SIZE,
        gru_dim: int = PPO_GRU_DIM,
        stride1: int = PPO_CNN_STRIDE1,
        resblocks: int = PPO_CNN_RESBLOCKS,
    ) -> None:
        super().__init__()
        self.sig_dim = int(sig_dim)
        self.input_size = self.sig_dim
        self.map_channels = int(map_channels)
        self.map_size = int(map_size)
        self.base_ch = int(base_ch)
        self.out_ch = int(out_ch) if out_ch is not None else self.base_ch * 2
        self.gru_dim = int(gru_dim)
        self.hidden1_size = self.gru_dim
        self.map_feat = int(map_feat) if map_feat is not None else self.gru_dim
        self.stride1 = int(stride1)
        self.resblocks = int(resblocks)

        self.stem = nn.Sequential(
            nn.Conv2d(self.map_channels, self.base_ch, kernel_size=3, stride=self.stride1, padding=1),
            nn.ReLU(),
        )
        self.block1: nn.Module = ResBlock2d(self.base_ch) if self.resblocks >= 1 else nn.Identity()
        if self.stride1 == 2:
            self.down1: nn.Module = nn.Identity()
            self.block2: nn.Module = ResBlock2d(self.base_ch) if self.resblocks >= 2 else nn.Identity()
            self.down2 = nn.Sequential(
                nn.Conv2d(self.base_ch, self.out_ch, kernel_size=3, stride=2, padding=0),
                nn.ReLU(),
            )
        else:
            self.down1 = nn.Sequential(
                nn.Conv2d(self.base_ch, self.out_ch, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
            )
            self.block2 = ResBlock2d(self.out_ch) if self.resblocks >= 2 else nn.Identity()
            self.down2 = nn.Sequential(
                nn.Conv2d(self.out_ch, self.out_ch, kernel_size=3, stride=2, padding=0),
                nn.ReLU(),
            )

        with torch.no_grad():
            dummy = torch.zeros(1, self.map_channels, self.map_size, self.map_size)
            flat_dim = int(self._conv_encode(dummy).shape[1])

        self.map_proj = nn.Sequential(
            nn.Linear(flat_dim, self.map_feat),
            nn.LayerNorm(self.map_feat),
            nn.SiLU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(self.sig_dim + self.map_feat, self.gru_dim),
            nn.LayerNorm(self.gru_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRU(self.gru_dim, self.gru_dim, num_layers=1, batch_first=False)

        head_mid = max(32, self.gru_dim // 2)
        self.hidden2_size = head_mid
        self.actor = nn.Sequential(
            nn.Linear(self.gru_dim, head_mid),
            nn.SiLU(),
            nn.Linear(head_mid, len(MODEL_ACTION_LABELS)),
        )
        self.critic = nn.Sequential(
            nn.Linear(self.gru_dim, head_mid),
            nn.SiLU(),
            nn.Linear(head_mid, 1),
        )

        _ortho_init(self.stem[0], gain=1.41421356237)
        if isinstance(self.down1, nn.Sequential):
            _ortho_init(self.down1[0], gain=1.41421356237)
        _ortho_init(self.down2[0], gain=1.41421356237)
        _ortho_init(self.map_proj[0], gain=0.5)
        _ortho_init(self.fuse[0], gain=1.0)
        for name, param in self.gru.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param, gain=1.0)
            elif "bias" in name:
                nn.init.zeros_(param)
        _ortho_init(self.actor[0], gain=1.41421356237)
        _ortho_init(self.actor[2], gain=0.01)
        _ortho_init(self.critic[0], gain=1.41421356237)
        _ortho_init(self.critic[2], gain=1.0)

        for mod in (self.stem, self.block1, self.down1, self.block2, self.down2):
            mod.to(memory_format=torch.channels_last)

    def _conv_encode(self, map_nchw: torch.Tensor) -> torch.Tensor:
        x = map_nchw.contiguous(memory_format=torch.channels_last)
        x = self.stem(x)
        x = self.block1(x)
        x = self.down1(x)
        x = self.block2(x)
        x = self.down2(x)
        return x.reshape(x.shape[0], -1)

    def _fuse_batch(self, sig: torch.Tensor, map_nchw: torch.Tensor) -> torch.Tensor:
        mf = self.map_proj(self._conv_encode(map_nchw))
        return self.fuse(torch.cat([sig, mf], dim=-1))

    def _prepare_pair(
        self,
        signals: torch.Tensor,
        ego_map: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if signals.dim() == 1:
            signals = signals.unsqueeze(0)
        if signals.dim() != 2 or int(signals.shape[1]) != self.sig_dim:
            raise ValueError(f"Expected signals shape (*, {self.sig_dim}), got {tuple(signals.shape)}")
        target_dtype = self.fuse[0].weight.dtype
        target_device = self.fuse[0].weight.device
        if signals.device != target_device or signals.dtype != target_dtype:
            signals = signals.to(device=target_device, dtype=target_dtype)
        if ego_map is None:
            ego_map = torch.zeros(
                (signals.shape[0], self.map_channels, self.map_size, self.map_size),
                dtype=target_dtype,
                device=target_device,
            )
        else:
            if ego_map.dim() == 3:
                ego_map = ego_map.unsqueeze(0)
            if (
                ego_map.device != target_device
                or ego_map.dtype != target_dtype
                or not ego_map.is_contiguous(memory_format=torch.channels_last)
            ):
                ego_map = ego_map.to(device=target_device, dtype=target_dtype, memory_format=torch.channels_last)
        return signals, ego_map

    def _gru_step_fast(self, fused: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Одношаговое обновление GRU без MIOpen RNN (безопасно и быстро на ROCm/HIP)."""
        hx = h.squeeze(0)
        gi = F.linear(fused, self.gru.weight_ih_l0, self.gru.bias_ih_l0)
        gh = F.linear(hx, self.gru.weight_hh_l0, self.gru.bias_hh_l0)
        i_r, i_i, i_n = gi.chunk(3, 1)
        h_r, h_i, h_n = gh.chunk(3, 1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_i + h_i)
        n = torch.tanh(i_n + r * h_n)
        hx_next = n + z * (hx - n)
        return hx_next.unsqueeze(0), hx_next.unsqueeze(0)

    def _gru_seq_fast(
        self,
        fused_tb: torch.Tensor,
        h: torch.Tensor,
        prev_dones_tb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Последовательный BPTT GRU с единой проекцией входа и маской эпизодов без синхронизаций GPU."""
        t_len, bsz, dim = int(fused_tb.shape[0]), int(fused_tb.shape[1]), int(fused_tb.shape[2])
        w_ih, b_ih = self.gru.weight_ih_l0, self.gru.bias_ih_l0
        w_hh, b_hh = self.gru.weight_hh_l0, self.gru.bias_hh_l0
        gi_all = F.linear(fused_tb.reshape(t_len * bsz, dim), w_ih, b_ih).view(t_len, bsz, 3 * dim)
        hx = h.squeeze(0)
        outs: list[torch.Tensor] = []
        keep_mask = (1.0 - prev_dones_tb).unsqueeze(-1) if prev_dones_tb is not None else None
        for t in range(t_len):
            if keep_mask is not None:
                hx = hx * keep_mask[t]
            gi = gi_all[t]
            gh = F.linear(hx, w_hh, b_hh)
            i_r, i_i, i_n = gi.chunk(3, 1)
            h_r, h_i, h_n = gh.chunk(3, 1)
            r = torch.sigmoid(i_r + h_r)
            z = torch.sigmoid(i_i + h_i)
            n = torch.tanh(i_n + r * h_n)
            hx = n + z * (hx - n)
            outs.append(hx)
        return torch.stack(outs, dim=0), hx.unsqueeze(0)

    def _apply_gru_seq(
        self,
        fused_tb: torch.Tensor,
        h: torch.Tensor,
        prev_dones_tb: torch.Tensor | None,
        has_done: bool | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t_len, bsz = int(fused_tb.shape[0]), int(fused_tb.shape[1])
        use_hip_fast = (
            _IS_ROCM_HIP
            and fused_tb.is_cuda
            and self.gru.num_layers == 1
            and not self.gru.bidirectional
        )
        if use_hip_fast:
            pd = prev_dones_tb if (prev_dones_tb is not None and has_done is not False) else None
            return self._gru_seq_fast(fused_tb, h, pd)

        use_cudnn = not (_IS_ROCM_HIP and fused_tb.is_cuda)
        no_done = (
            prev_dones_tb is None
            or has_done is False
            or (has_done is None and not bool(prev_dones_tb.any().item()))
        )
        with torch.backends.cudnn.flags(enabled=use_cudnn):
            if no_done:
                return self.gru(fused_tb, h)
            assert prev_dones_tb is not None
            reset_ts = torch.nonzero(prev_dones_tb.any(dim=1), as_tuple=False).flatten().tolist()
            outs: list[torch.Tensor] = []
            cur_t = 0
            for rt in reset_ts:
                if rt > cur_t:
                    seg_out, h = self.gru(fused_tb[cur_t:rt], h)
                    outs.append(seg_out)
                mask = (1.0 - prev_dones_tb[rt]).view(1, bsz, 1)
                h = h * mask
                cur_t = rt
            if cur_t < t_len:
                seg_out, h = self.gru(fused_tb[cur_t:t_len], h)
                outs.append(seg_out)
            return torch.cat(outs, dim=0), h

    def forward_step(
        self,
        sig: torch.Tensor,
        map_nchw: torch.Tensor,
        h: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Одношаговый батч-инференс: sig (B, 46), map_nchw (B, C, H, W), h (1, B, G)."""
        bsz = int(sig.shape[0])
        if h is None:
            h = torch.zeros(1, bsz, self.gru_dim, dtype=sig.dtype, device=sig.device)
        fused = self._fuse_batch(sig, map_nchw)
        if _IS_ROCM_HIP and fused.is_cuda:
            if self.gru.num_layers == 1 and not self.gru.bidirectional:
                gru_out, h_next = self._gru_step_fast(fused, h)
            else:
                with torch.backends.cudnn.flags(enabled=False):
                    gru_out, h_next = self.gru(fused.unsqueeze(0), h)
        else:
            gru_out, h_next = self.gru(fused.unsqueeze(0), h)
        feat = gru_out.squeeze(0) + fused
        logits = self.actor(feat)
        values = self.critic(feat).squeeze(-1)
        return logits, values, h_next

    def forward_seq(
        self,
        sig_tb: torch.Tensor,
        map_tb: torch.Tensor,
        h0: torch.Tensor | None = None,
        prev_dones_tb: torch.Tensor | None = None,
        *,
        has_done: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Последовательный BPTT через C++ GRU с маскированием скрытого состояния на границах эпизодов."""
        T, B = int(sig_tb.shape[0]), int(sig_tb.shape[1])
        if h0 is None:
            h = torch.zeros(1, B, self.gru_dim, dtype=sig_tb.dtype, device=sig_tb.device)
        else:
            h = h0

        flat_sig = sig_tb.reshape(T * B, self.sig_dim)
        flat_map = map_tb.reshape(T * B, self.map_channels, self.map_size, self.map_size)
        fused = self._fuse_batch(flat_sig, flat_map).reshape(T, B, self.gru_dim)

        gru_out, h = self._apply_gru_seq(fused, h, prev_dones_tb, has_done)

        feat = (gru_out + fused).reshape(T * B, self.gru_dim)
        logits = self.actor(feat).reshape(T, B, len(MODEL_ACTION_LABELS))
        values = self.critic(feat).reshape(T, B)
        return logits, values, h

    def _forward_seq_nhwc_ml_to_lm(
        self,
        sig_ml: torch.Tensor,
        map_ml_nhwc: torch.Tensor,
        h0: torch.Tensor | None = None,
        prev_dones_lm: torch.Tensor | None = None,
        *,
        has_done: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Быстрый BPTT: кодирует (m, L) в zero-copy channels_last и транспонирует только 96-dim эмбеддинг."""
        m, L = int(sig_ml.shape[0]), int(sig_ml.shape[1])
        if h0 is None:
            h = torch.zeros(1, m, self.gru_dim, dtype=sig_ml.dtype, device=sig_ml.device)
        else:
            h = h0

        flat_sig = sig_ml.reshape(m * L, self.sig_dim)
        flat_map = map_ml_nhwc.reshape(m * L, self.map_size, self.map_size, self.map_channels).permute(0, 3, 1, 2)
        fused_ml = self._fuse_batch(flat_sig, flat_map).reshape(m, L, self.gru_dim)
        fused_lm = fused_ml.transpose(0, 1).contiguous()

        gru_out, h = self._apply_gru_seq(fused_lm, h, prev_dones_lm, has_done)

        feat = (gru_out + fused_lm).reshape(L * m, self.gru_dim)
        logits = self.actor(feat).reshape(L, m, len(MODEL_ACTION_LABELS))
        values = self.critic(feat).reshape(L, m)
        return logits, values, h

    def forward(
        self,
        signals: torch.Tensor,
        ego_map: torch.Tensor | None = None,
        h: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sig_t, map_t = self._prepare_pair(signals, ego_map)
        logits, values, _ = self.forward_step(sig_t, map_t, h)
        return logits, values

    def forward_with_activations(
        self,
        signals: torch.Tensor,
        ego_map: torch.Tensor | None = None,
        h: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        sig_t, map_t = self._prepare_pair(signals, ego_map)
        bsz = int(sig_t.shape[0])
        if h is None:
            h = torch.zeros(1, bsz, self.gru_dim, dtype=sig_t.dtype, device=sig_t.device)
        else:
            h = h.to(device=sig_t.device, dtype=sig_t.dtype)
        map_feat = self.map_proj(self._conv_encode(map_t))
        fused = self.fuse(torch.cat([sig_t, map_feat], dim=-1))
        gru_out, h_next = self.gru(fused.unsqueeze(0), h)
        feat = gru_out.squeeze(0) + fused
        actor_h2 = F.silu(self.actor[0](feat))
        logits = self.actor[2](actor_h2)
        critic_h2 = F.silu(self.critic[0](feat))
        value = self.critic[2](critic_h2)
        return {
            "input": sig_t.squeeze(0),
            "map_features": map_feat.squeeze(0),
            "hidden1": feat.squeeze(0),
            "hidden2": actor_h2.squeeze(0),
            "critic_hidden2": critic_h2.squeeze(0),
            "output": logits.squeeze(0),
            "value": value.squeeze(0),
            "h_next": h_next,
        }
