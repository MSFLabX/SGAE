import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath, to_2tuple, trunc_normal_


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features or in_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features or in_features, out_features or in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


def window_partition(x, window_size):
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)


def window_reverse(windows, window_size, H, W):
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


class MSI_ResBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3, 1, 1)
        self.act = nn.LeakyReLU(0.1, True)
        self.conv2 = nn.Conv2d(dim, dim, 3, 1, 1)

    def forward(self, x):
        return x + self.conv2(self.act(self.conv1(x)))


class PGFA_WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None,
                 attn_drop=0., proj_drop=0., topk_ratio=1.0,
                 use_history_gate=True, use_anchor_gate=True):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.topk_ratio = topk_ratio

        self.use_history_gate = use_history_gate
        self.use_anchor_gate = use_anchor_gate

        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv_hsi = nn.Linear(dim, dim * 3, bias=qkv_bias)

        if self.use_anchor_gate:
            self.qk_msi = nn.Linear(dim, dim * 2, bias=qkv_bias)
            self.anchor_gate = nn.Sequential(
                nn.Linear(dim, dim // 2),
                nn.GELU(),
                nn.Linear(dim // 2, num_heads)
            )
            nn.init.constant_(self.anchor_gate[-1].weight, 0)
            nn.init.constant_(self.anchor_gate[-1].bias, 0.0)

        if self.use_history_gate:
            self.history_gate = nn.Linear(dim, num_heads)
            nn.init.constant_(self.history_gate.weight, 0)
            nn.init.constant_(self.history_gate.bias, -2.0)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )
        self._init_relative_position_index()
        trunc_normal_(self.relative_position_bias_table, std=.02)

    def _init_relative_position_index(self):
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        self.register_buffer("relative_position_index", relative_coords.sum(-1))

    def forward(self, x_hsi, x_msi, mask=None, prev_attn=None):
        B_, N, C = x_hsi.shape

        qkv_h = self.qkv_hsi(x_hsi).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q_h, k_h, v_h = qkv_h[0], qkv_h[1], qkv_h[2]

        attn = (q_h @ k_h.transpose(-2, -1)) * self.scale
        rel_pos_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)
        rel_pos_bias = rel_pos_bias.permute(2, 0, 1).contiguous()
        attn = attn + rel_pos_bias.unsqueeze(0)

        if self.use_anchor_gate:
            qk_m = self.qk_msi(x_msi).reshape(B_, N, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            q_m, k_m = qk_m[0], qk_m[1]
            attn_stru = (q_m @ k_m.transpose(-2, -1)) * self.scale
            attn_stru = attn_stru + rel_pos_bias.unsqueeze(0)

            gate_feat = self.anchor_gate(x_msi)
            lambda_q = gate_feat.permute(0, 2, 1)
            lambda_k = lambda_q
            Lambda = torch.sigmoid(lambda_q.unsqueeze(-1) * lambda_k.unsqueeze(-2))
            attn = attn + Lambda * attn_stru

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)

        attn = self.softmax(attn)

        if self.use_history_gate and prev_attn is not None:
            feat_mean = x_hsi.mean(dim=1)
            gamma_raw = torch.sigmoid(self.history_gate(feat_mean))
            gamma = 0.05 + 0.90 * gamma_raw
            gamma = gamma.view(B_, self.num_heads, 1, 1)
            attn = (1.0 - gamma) * prev_attn + gamma * attn

        if self.topk_ratio < 1.0:
            k_val = max(1, int(N * self.topk_ratio))
            topk_values, topk_indices = torch.topk(attn, k_val, dim=-1)
            attn_sparse = torch.zeros_like(attn)
            attn_sparse.scatter_(-1, topk_indices, topk_values)
            attn = attn_sparse / (attn_sparse.sum(dim=-1, keepdim=True) + 1e-8)
        else:
            attn = self.attn_drop(attn)

        curr_attn_out = attn.detach()

        x = (attn @ v_h).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x, curr_attn_out


class GPFA_TransformerBlock(nn.Module):
    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., drop=0., attn_drop=0., drop_path=0., topk_ratio=1.0,
                 use_history_gate=True, use_anchor_gate=True):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.window_size = window_size
        self.shift_size = shift_size

        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)

        self.norm1 = nn.LayerNorm(dim)
        self.attn = PGFA_WindowAttention(
            dim, window_size=to_2tuple(self.window_size), num_heads=num_heads,
            attn_drop=attn_drop, proj_drop=drop, topk_ratio=topk_ratio,
            use_history_gate=use_history_gate, use_anchor_gate=use_anchor_gate
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), drop=drop)

        if self.shift_size > 0:
            H, W = self.input_resolution
            img_mask = torch.zeros((1, H, W, 1))
            h_slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            w_slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1
            mask_windows = window_partition(img_mask, self.window_size).view(-1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        else:
            attn_mask = None
        self.register_buffer("attn_mask", attn_mask)

    def forward(self, x, msi_feat, prev_attn=None):
        H, W = self.input_resolution
        B, L, C = x.shape
        shortcut = x
        x = self.norm1(x).view(B, H, W, C)
        msi = msi_feat.permute(0, 2, 3, 1)

        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            shifted_msi = torch.roll(msi, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x, shifted_msi = x, msi

        x_windows = window_partition(shifted_x, self.window_size).view(-1, self.window_size ** 2, C)
        msi_windows = window_partition(shifted_msi, self.window_size).view(-1, self.window_size ** 2, C)

        attn_windows, curr_attn = self.attn(x_windows, x_msi=msi_windows, mask=self.attn_mask, prev_attn=prev_attn)

        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)

        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        x = x.view(B, H * W, C)
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x, curr_attn


class GPFA_FeatureExtraction(nn.Module):
    def __init__(self, dim, input_resolution, depth, num_heads, window_size, mlp_ratio=4.,
                 drop_path=0., topk_ratios=None, use_history_gate=True, use_anchor_gate=True):
        super().__init__()
        self.blocks = nn.ModuleList()
        for i in range(depth):
            topk = topk_ratios[i] if topk_ratios else 1.0
            shift = 0 if (i % 2 == 0) else window_size // 2
            self.blocks.append(
                GPFA_TransformerBlock(
                    dim=dim, input_resolution=input_resolution, num_heads=num_heads,
                    window_size=window_size, shift_size=shift, mlp_ratio=mlp_ratio,
                    drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                    topk_ratio=topk, use_history_gate=use_history_gate, use_anchor_gate=use_anchor_gate
                )
            )

    def forward(self, x, msi_feat, prev_attn_even=None, prev_attn_odd=None):
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)

        for blk in self.blocks:
            if blk.shift_size == 0:
                x, prev_attn_even = blk(x, msi_feat, prev_attn_even)
            else:
                x, prev_attn_odd = blk(x, msi_feat, prev_attn_odd)

        x = x.transpose(1, 2).view(B, C, H, W)
        return x, prev_attn_even, prev_attn_odd


class SGAE_Net(nn.Module):
    def __init__(self, hsi_channel=31, msi_channel=3, upscale_factor=8, n_feats=64,
                 depths=[2, 2, 2], num_heads=[8, 8, 8], window_size=8, drop_path_rate=0.1,
                 use_history_gate=True, use_anchor_gate=True):
        super().__init__()
        self.up_factor = upscale_factor

        self.head_hsi = nn.Conv2d(hsi_channel, n_feats, 3, 1, 1)
        self.head_msi = nn.Conv2d(msi_channel, n_feats, 3, 1, 1)
        self.head_fuse = nn.Conv2d(2 * n_feats, n_feats, 3, 1, 1)

        self.msi_branch1 = MSI_ResBlock(n_feats)
        self.msi_branch2 = MSI_ResBlock(n_feats)
        self.msi_branch3 = MSI_ResBlock(n_feats)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        self.body1 = GPFA_FeatureExtraction(n_feats, (64, 64), depths[0], num_heads[0], window_size,
                                            drop_path=dpr[0:depths[0]], topk_ratios=[0.8, 0.6],
                                            use_history_gate=use_history_gate, use_anchor_gate=use_anchor_gate)
        self.body2 = GPFA_FeatureExtraction(n_feats, (64, 64), depths[1], num_heads[1], window_size,
                                            drop_path=dpr[depths[0]:depths[0] + depths[1]], topk_ratios=[0.6, 0.4],
                                            use_history_gate=use_history_gate, use_anchor_gate=use_anchor_gate)
        self.body3 = GPFA_FeatureExtraction(n_feats, (64, 64), depths[2], num_heads[2], window_size,
                                            drop_path=dpr[depths[0] + depths[1]:], topk_ratios=[0.4, 0.2],
                                            use_history_gate=use_history_gate, use_anchor_gate=use_anchor_gate)

        self.cat1 = nn.Conv2d(2 * n_feats, n_feats, 3, 1, 1)
        self.cat2 = nn.Conv2d(3 * n_feats, n_feats, 3, 1, 1)
        self.cat3 = nn.Conv2d(4 * n_feats, n_feats, 3, 1, 1)
        self.final = nn.Conv2d(n_feats, hsi_channel, 3, 1, 1)

    def forward(self, x, y):
        x_up = F.interpolate(x, scale_factor=self.up_factor, mode='bicubic', align_corners=False)

        feat_hsi = self.head_hsi(x_up)
        feat_msi = self.head_msi(y)
        feat_hsi = self.head_fuse(torch.cat([feat_hsi, feat_msi], 1))
        res = feat_hsi

        prev_attn_even, prev_attn_odd = None, None

        feat_msi = self.msi_branch1(feat_msi)
        feat_out1, prev_attn_even, prev_attn_odd = self.body1(feat_hsi, feat_msi, prev_attn_even, prev_attn_odd)
        feat_hsi = self.cat1(torch.cat([res, feat_out1], 1))

        feat_msi = self.msi_branch2(feat_msi)
        feat_out2, prev_attn_even, prev_attn_odd = self.body2(feat_hsi, feat_msi, prev_attn_even, prev_attn_odd)
        feat_hsi = self.cat2(torch.cat([res, feat_out1, feat_out2], 1))

        feat_msi = self.msi_branch3(feat_msi)
        feat_out3, prev_attn_even, prev_attn_odd = self.body3(feat_hsi, feat_msi, prev_attn_even, prev_attn_odd)
        feat_hsi = self.cat3(torch.cat([res, feat_out1, feat_out2, feat_out3], 1))

        return self.final(feat_hsi) + x_up