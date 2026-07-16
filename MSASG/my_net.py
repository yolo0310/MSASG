# -*- coding: utf-8 -*-
import torch
from torch import nn
from einops import rearrange
import torch.nn.functional as F


class MSA(nn.Module):
    def __init__(self, num_vector, num_heads_column, heads_number):
        """
        :param num_vector: 向量的个数
        :param num_heads_column: Wk矩阵的列——dim_vector×num_head_column
        :param heads_number: 多头的个数
        """
        super(MSA, self).__init__()
        # print(num_vector,num_heads_column,heads_number)
        self.num_vector = num_vector
        self.num_heads_column = num_heads_column
        self.heads_number = heads_number
        self.to_q = nn.Linear(num_vector, num_heads_column * heads_number, bias=False)
        self.to_k = nn.Linear(num_vector, num_heads_column * heads_number, bias=False)
        self.to_v = nn.Linear(num_vector, num_heads_column * heads_number, bias=False)
        self.rescale = nn.Parameter(torch.ones(heads_number, 1, 1))  # 权重参数*CORE
        self.proj = nn.Linear(num_heads_column * heads_number, num_vector)
        # 位置编码这里 待修改一下，不用M-MSA的
        self.pos_emb = nn.Sequential(
            nn.Conv2d(num_heads_column * heads_number, num_heads_column * heads_number,
                      kernel_size=(3, 3), stride=(1, 1), padding=1),
            nn.modules.activation.GELU(),
            nn.Conv2d(num_heads_column * heads_number, num_heads_column * heads_number,
                      kernel_size=(3, 3), stride=(1, 1), padding=1)
        )

    def forward(self, x_in):
        """
        :param x_in:
                    输入的图像形状 b, h, w, c  则是对c进行注意力
                    输入的图像形状 b, w, c, h  则是对h进行注意力
                    输入的图像形状 b, c, h, w  则是对w进行注意力
        :return out_c:    主干的输出的形状与输入一致
                out_p:    位置编码输出的形状与输入一致
                为了方便后续分别进行卷积操作不进行相加了
        """
        b, h, w, c = x_in.shape
        # print (x_in.shape)
        x = x_in.reshape(b, h * w, c)  # x 形状变为 B,H*W,C
        # print (x.shape)
        # print("to_q前{}".format(x.shape))
        q_inp = self.to_q(x)
        k_inp = self.to_k(x)
        v_inp = self.to_v(x)
        # print(v_inp.shape)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads_number),
                      (q_inp, k_inp, v_inp))
        v = v
        # q,k,v: b,heads,hw,c   这里的c不再是x_in.shape的c了  应该就是num_heads_column
        q = q.transpose(-2, -1)  # q,k,v: b,heads,c,hw
        k = k.transpose(-2, -1)
        v = v.transpose(-2, -1)
        q = F.normalize(q, dim=-1, p=2)
        k = F.normalize(k, dim=-1, p=2)
        attn = (k @ q.transpose(-2, -1))  # A = K^T*Q
        attn = attn * self.rescale
        attn = attn.softmax(dim=-1)
        x = attn @ v  # b,heads,d,hw
        x = x.permute(0, 3, 1, 2)  # Transpose
        x = x.reshape(b, h * w, self.heads_number * self.num_heads_column)
        out_c = self.proj(x).view(b, h, w, c)  # 没有view之前  x的形状是 b,h*w,num_vector  num_vector:x_in.shape的c

        out_p = self.pos_emb(v_inp.reshape(b, h, w, c).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

        return [out_c, out_p]


class SpatialAttention2D(nn.Module):
    """
    标准空间自注意力：在 (H×W) 个位置上做多头注意力，每个 token 为 C 维通道向量。
    输入/输出均为 (B, C, H_sp, W_sp)；在本工程中 x_in 为 (B, C, W, H)，W/H 对应空间两维。
    返回 (out_main, out_pos)，与 MSA 双分支接口一致，便于接 VE 的 H/W 因子路径。
    """

    def __init__(self, channels, num_heads, dropout=0.0):
        super(SpatialAttention2D, self).__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads})")
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm = nn.GroupNorm(1, channels)
        self.to_qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=False)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.rescale = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.pos_emb = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, x):
        """
        :param x: (B, C, W, H) —— 与 SIB 中 x_in 布局一致
        :return: out_main, out_pos，形状均为 (B, C, W, H)
        """
        b, c, w, h = x.shape
        residual = x
        x = self.norm(x)
        qkv = self.to_qkv(x)
        qkv = rearrange(qkv, 'b (three h d) x y -> three b h (x y) d', three=3, h=self.num_heads, d=self.head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = F.normalize(q, dim=-1, p=2)
        k = F.normalize(k, dim=-1, p=2)
        attn = torch.matmul(k, q.transpose(-2, -1)) * self.rescale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b heads (x y) d -> b (heads d) x y', x=w, y=h)
        out_main = self.proj(out) + residual
        out_pos = self.pos_emb(
            rearrange(v, 'b heads (x y) d -> b (heads d) x y', x=w, y=h)
        )
        return out_main, out_pos


class sfa(nn.Module):
    def __init__(self, num_vector, num_heads_column, heads_number, hsi_in_c):
        super(sfa, self).__init__()
        self.num_vector = num_vector
        self.num_heads_column = num_heads_column
        self.heads_number = heads_number
        self.hsi_in_c = hsi_in_c
        self.embed_dim = num_heads_column * heads_number

        self.to_q = nn.Linear(num_vector, self.embed_dim, bias=False)
        self.k_from_hsi = nn.Linear(hsi_in_c, self.embed_dim)
        self.v_from_hsi = nn.Linear(hsi_in_c, self.embed_dim)

        self.rescale = nn.Parameter(torch.ones(heads_number, 1, 1))
        self.proj = nn.Linear(self.embed_dim, num_vector)

        self.pos_emb = nn.Sequential(
            nn.Conv2d(self.embed_dim, self.embed_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(self.embed_dim, self.embed_dim, kernel_size=3, padding=1),
        )
        self.spectrum_refine = nn.Sequential(
            nn.Linear(hsi_in_c, hsi_in_c),
            nn.ReLU(inplace=True),
            nn.Linear(hsi_in_c, hsi_in_c),
        )

    def _align_hsi_spatial(self, hsi_in, h, w):
        """将 HSI 对齐到与 x_in 相同的空间尺寸 (H, W)。"""
        if hsi_in.shape[2] == h and hsi_in.shape[3] == w:
            return hsi_in
        return F.interpolate(hsi_in, size=(h, w), mode='bilinear', align_corners=False)

    def forward(self, x_in, hsi_in):
        b, h, w, c = x_in.shape
        x = x_in.reshape(b, h * w, c)
        q_inp = self.to_q(x)

        # hsi_in: (B, hsi_in_c, H, W)，与 x_in 空间对齐后做逐波段空间平均 → CP 光谱因子
        hsi_in = self._align_hsi_spatial(hsi_in, h, w)
        hsi_flat = hsi_in.reshape(b, self.hsi_in_c, h * w)
        hsi_spectrum = self.spectrum_refine(hsi_flat.mean(dim=2))

        k_inp = self.k_from_hsi(hsi_spectrum).unsqueeze(1).expand(-1, h * w, -1)
        v_inp = self.v_from_hsi(hsi_spectrum).unsqueeze(1).expand(-1, h * w, -1)

        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h d n', h=self.heads_number),
                      (q_inp, k_inp, v_inp))

        v = v
        # q,k,v: b,heads,hw,c   这里的c不再是x_in.shape的c了  应该就是num_heads_column
        q = q.transpose(-2, -1)  # q,k,v: b,heads,c,hw
        k = k.transpose(-2, -1)
        v = v.transpose(-2, -1)
        q = F.normalize(q, dim=-1, p=2)
        k = F.normalize(k, dim=-1, p=2)
        attn = (k @ q.transpose(-2, -1))  # A = K^T*Q
        attn = attn * self.rescale
        attn = attn.softmax(dim=-1)
        x = attn @ v  # b,heads,d,hw
        x = x.permute(0, 3, 1, 2)  # Transpose
        x = x.reshape(b, h * w, self.heads_number * self.num_heads_column)
        out_c = self.proj(x).view(b, h, w, c)  # 没有view之前  x的形状是 b,h*w,num_vector  num_vector:x_in.shape的c

        out_p = self.pos_emb(
            v_inp.reshape(b, h, w, self.embed_dim).permute(0, 3, 1, 2)
        ).permute(0, 2, 3, 1)

        return [out_c, out_p]


class FRBlock(nn.Module):  # 不是经典的残差块
    def __init__(self, c_in):
        super(FRBlock, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(c_in, c_in, kernel_size=(1, 1), bias=False),  # padding =0
            nn.ReLU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(c_in, c_in // 2, kernel_size=(3, 3),
                      stride=(1, 1), padding=1, bias=False),  # padding =0
            nn.ReLU(),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(c_in // 2, c_in // 2, kernel_size=(1, 1), bias=False),
            nn.LeakyReLU(negative_slope=0.2, inplace=False),
            nn.Conv2d(c_in // 2, c_in, kernel_size=(1, 1), bias=False),
        )

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.conv3(out)
        out = out + x
        out = F.leaky_relu(out, negative_slope=0.2, inplace=False)
        return out

### 第五次修改
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        mid = max(1, channels // reduction)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        weight = self.se(x)
        return x * weight


class ve(nn.Module):
    def __init__(self, num_direction):
        """
        平均池化和最大池化组合
        :param num_direction:   要进行全局平均池化的面的个数
                                输入是 b c h w --> b c 1 1   num_direction=c
                                输入是 b w c h --> b w 1 1   num_direction=w
                                输入是 b h w c --> b h 1 1   num_direction=h
        """
        super(ve, self).__init__()
        self.ve_average = nn.AdaptiveAvgPool2d((1, 1))
        self.ve_max = nn.AdaptiveMaxPool2d((1, 1))
        self.conv_share = nn.Sequential(
            nn.Conv2d(num_direction, num_direction // 2, (1, 1)),  # 不能padding
            nn.Conv2d(num_direction // 2, num_direction, (1, 1)),
            nn.Sigmoid()
        )
        self.conv = nn.Sequential(
            nn.Conv2d(num_direction, num_direction // 2, (1, 1)),  # 不能padding
            nn.Conv2d(num_direction // 2, num_direction, (1, 1)),
            nn.Sigmoid()
        )
        self.se = SEBlock(num_direction)  ## 第五次

    def forward(self, x):
        """

        :param x:  输入是 b c h w --> b c 1 1
                   输入是 b w c h --> b w 1 1
                   输入是 b h w w --> b h 1 1
        :return:   b c(w)(h) 1 1
        """
        x_average = self.ve_average(x)
        x_max = self.ve_max(x)
        x_all = self.conv_share(x_average) + self.conv_share(x_max)
        out = self.conv(x_all)
        out = out * self.se(out) + out  # SE注意力残差增强第五次

        return out


class sib(nn.Module):
    def __init__(self, c_in, w_in, h_in, heads, hsi_in_c):
        """

        :param heads_number 多头数
        :param  c_in, h_in, w_in:   输入图像的通道b c h w
        sib_method: spectral injection block selection
        """
        super(sib, self).__init__()
        # msa的参数：num_vector: 向量的个数  即对谁做注意力机制
        #           num_heads_column: Wk矩阵的列——dim_vector×num_head_column
        #                                  一般的设置为 num_vector/heads_number
        #           heads_number: 多头的个数
        self.sfa_c = sfa(
            num_vector=c_in, num_heads_column=c_in // heads, heads_number=heads, hsi_in_c=hsi_in_c
        )

        # 统一空间注意力（替代沿 H、W 分别做 MSA 的因子分解注意力）
        self.spatial_attn = SpatialAttention2D(c_in, num_heads=heads)
        self.conv_c = nn.Sequential(
            nn.Conv2d(c_in, c_in, (1, 1), bias=False),
            nn.LeakyReLU(negative_slope=0.2, inplace=False),
        )
        self.conv_w = nn.Sequential(
            nn.Conv2d(w_in, w_in, (1, 1), bias=False),
            nn.LeakyReLU(negative_slope=0.2, inplace=False),
        )
        self.conv_h = nn.Sequential(
            nn.Conv2d(h_in, h_in, (1, 1), bias=False),
            nn.LeakyReLU(negative_slope=0.2, inplace=False),
        )

        # LayerNorm 归一化操作应用于最后一个维度（通道）
        self.layernorm_c0 = nn.LayerNorm(c_in)  # 对通道维度进行归一化
        self.layernorm_sp0 = nn.GroupNorm(1, c_in)

        self.layernorm_c = nn.LayerNorm(c_in)
        self.layernorm_w = nn.LayerNorm(w_in)
        self.layernorm_h = nn.LayerNorm(h_in)
        self.layernorm_sp = nn.GroupNorm(1, c_in)

        """         
        self.norm_c =nn.BatchNorm2d(c_in, eps=1e-05, momentum=0.1,
         affine=True, track_running_stats=True)
        self.norm_w =nn.BatchNorm2d(w_in, eps=1e-05, momentum=0.1,
         affine=True, track_running_stats=True)
        self.norm_h =nn.BatchNorm2d(h_in, eps=1e-05, momentum=0.1,
         affine=True, track_running_stats=True) 
         """
        # ve:
        # 输入是 b c h w --> b c 1 1
        # 输入是 b w c h --> b w 1 1
        # 输入是 b h w c --> b h 1 1

        # 平均+最大

        self.ve_c1 = ve(c_in)
        self.ve_h1 = ve(h_in)
        self.ve_w1 = ve(w_in)


    def forward(self, x_in, hsi_spectrum):
        """

        :param x_in:   初始形状是 b c w h
        :return: out 是低秩张量  b c w h
        """
        # x_in : b, c, w, h
        b_in, c_in, w_in, h_in = x_in.shape

        x_c = x_in.permute(0, 3, 2, 1)  # (B, H, W, C)，通道分支 CMSA
        # 所有msa的输出形状与输入一致，一个主干编码，一个位置编码
        x_c = self.layernorm_c0(x_c)
        out_c, out_pc = self.sfa_c(x_c, hsi_spectrum)

        # 空间分支：在 (W×H) 上做自注意力，再拆成 H/W 两路供 CP 外积
        x_sp = self.layernorm_sp0(x_in)
        out_sp, out_ps = self.spatial_attn(x_sp)
        out_sp = out_sp + out_ps
        out_sp = self.layernorm_sp(out_sp)
        out_h = out_sp.permute(0, 2, 1, 3)  # (B, W, C, H)，对应原 msa_h 路径
        out_w = out_sp.permute(0, 1, 3, 2)  # (B, C, H, W)，对应原 msa_w 路径
        x_h = x_in.permute(0, 2, 1, 3)  # (B, W, C, H)
        x_w = x_in.permute(0, 2, 1, 3).permute(0, 2, 3, 1)  # (B, C, H, W)

        out_c = out_c + out_pc
        out_c = self.layernorm_c(out_c)
        out_w = self.layernorm_w(out_w)
        out_h = self.layernorm_h(out_h)
        out_c = self.conv_c(out_c.permute(0, 3, 1, 2) + x_c.permute(0, 3, 1, 2))  # out:b  h w c  -->b c  h w
        out_h = self.conv_h(out_h.permute(0, 3, 1, 2) + x_h.permute(0, 3, 1, 2))  # out:b, w, c, h  --> b h w c
        out_w = self.conv_w(out_w.permute(0, 3, 1, 2) + x_w.permute(0, 3, 1, 2))  # out : b, c, h ,w --> b w c h
        # out 与对应的 x x1 x2形状相同
        # 此处只做了一次self-attention
        # 如果多次的话 需要 1：out_+out_pc
        #                2：做一个线性变换
        #                3：做一个类似FFN的函数
        # ve: 输入b c h w --> 输出b c 1 1
        #       输入b h w c --> b h 1 1
        #       输入b w c h --> b w 1 1
        vector_c = self.ve_c1(out_c)  # out:b  h w c  -->b c  h w
        vector_h = self.ve_h1(out_h)  # out:b, w, c, h  --> b h w c
        vector_w = self.ve_w1(out_w)  # out : b, c, h ,w --> b w c h
        assert torch.isnan(vector_c).sum() == 0, print("////")
        assert torch.isnan(vector_h).sum() == 0, print("////")
        assert torch.isnan(vector_w).sum() == 0, print("////")

        # 至此所有out都是向量了: b,c(w)(h),1,1
        # 加一个一个行、列、通道的上下文信息学习
        device = x_in.device  # 获取输入设备
        matrix3d = torch.empty(b_in, w_in, h_in, requires_grad=False, device=device)

        # print(matrix3d.shape)
        for i in range(0, b_in):
            matrix3d[i] = torch.outer(vector_w.view(b_in, -1)[i],
                                      vector_h.view(b_in, -1)[i])  # Kronecker product得到bachsize个W*H的矩阵
        # print("应该是带batch的三维的张量的{}".format(matrix3d.shape))
        # mat_3d = matrix3d.detach().cpu().numpy()  # 这行可以删除，因为不再需要numpy操作
        for j in range(0, b_in):
            assert torch.isnan(matrix3d[j]).sum() == 0, print("////")
        assert torch.isnan(matrix3d).sum() == 0, print("////")

        matrix4d = torch.empty(b_in, c_in, w_in, h_in, requires_grad=False, device=device)
        for i in range(0, b_in):
            # print("一个c_1:{}".format(c_1.view(cb,-1)[i].shape))

            # print("一个matrix3d[i]:{}:".format(matrix3d[i].view(-1).shape))
            matrix4d[i] = torch.outer(vector_c.view(b_in, -1)[i], matrix3d[i].view(-1)) \
                .view(c_in, w_in, h_in)  # Kronecker product积操作，得到product得到bachsize个C*(W*H)的二维张量
        assert torch.isnan(matrix4d).sum() == 0, print("////")

        out = matrix4d
        return out


class psra(nn.Module):
    def __init__(self, c_in, w_in, h_in, heads_num, rtgb_num, hsi_in_c):
        """

        :param c_in:    做CP分解的原特征形状   就是cp_in_c
        :param h_in:
        :param w_in:
        :param sib_method:
        """
        super(psra, self).__init__()
        # self.sib_layers = nn.ModuleList([])
        # for i in range(rtgb_num):
        #     self.rtgb_layers.append(nn.ModuleList([
        #         sib(c_in, w_in, h_in, heads_num, hsi_in_c),
        #     ]))
        # SIB的参数：
        #  c_in, h_in, w_in
        self.sib1 = sib(c_in, w_in, h_in, heads_num, hsi_in_c)
        self.sib2 = sib(c_in, w_in, h_in, heads_num, hsi_in_c)
        self.sib3 = sib(c_in, w_in, h_in, heads_num, hsi_in_c)
        # self.sib4 = sib(c_in, w_in, h_in, heads_num, hsi_in_c)
        self.conv = nn.Sequential(
            # nn.Conv2d(c_in * rtgb_num, c_in, (3, 3), padding=1),
            nn.Conv2d(c_in * 3, c_in, (3, 3), padding=1),
        )
        # 因为要进行Hadamard product，所示与输入时的通道一致

    def forward(self, x, hsi_tensor):
        """
        :param x:   输入的形状是 b c w h
        :return: output 形状是  b c w h
        """
        # print("sib1{}".format(x.shape))
        # o = []
        # fea = x
        # o_all = []
        # for i, sib_block in enumerate(self.sib_layers):
        #     print(i)
        #     if i != 0:
        #         fea = fea - o[i - 1]
        #     fea = sib_block(x)
        #     o.append(fea)
        #     o_all = torch.cat((o_all, fea), dim=1)

        o1 = self.sib1(x, hsi_tensor)  # x是B*C*W*H的  o1也是    o2也是
        o2 = self.sib2(x - o1, hsi_tensor)
        o3 = self.sib3(x - o1 - o2, hsi_tensor)
        # o4 = self.sib4(x - o1 - o2 - o3)
        o_all = torch.cat((o1, o2,o3), dim=1)
        #assert torch.isnan(o1).sum() == 0, print("////")
        #assert torch.isnan(o2).sum() == 0, print("////")
        #assert torch.isnan(o3).sum() == 0, print("////")

        # o1 = self.sib1(x)  # x是B*C*W*H的  o1也是    o2也是
        # o2 = self.sib2(x - o1)
        # o3 = self.sib3(x - o1 - o2)
        # o_all = torch.cat((o1, o2, o3), dim=1)

        output = self.conv(o_all)  # 学习CP分解中的各低秩张量系数
        return output  # 已经是CP分解后的秩一张量了


class sirg(nn.Module):
    def __init__(self, w_in, h_in, cp_in_c, heads_num, rtgb_num, hsi_in_c):
        """

        :param w_in:  输入图像的宽
        :param h_in:  输入图像的高
        :param cp_in_c:   做cp分解的时三维数据的通道数，即 SIB 和 PSRA 的参数c_in
                          我觉得cp_in_c 应该大于等于 out_c   会好一点？
        :param out_c:      最终超分结果的通道数
        :param       sib_method
        """
        super(sirg, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cp_in_c, cp_in_c, kernel_size=(3, 3), stride=(1, 1), padding=1),
            # nn.BatchNorm2d(128, eps=1e-05, momentum=0.1,
            # affine=True, track_running_stats=True),
            nn.LeakyReLU(negative_slope=0.2, inplace=False),
            nn.Conv2d(cp_in_c, cp_in_c, kernel_size=(3, 3), stride=(1, 1), padding=1),
        )
        self.psra = psra(
            cp_in_c, w_in, h_in, heads_num, rtgb_num, hsi_in_c
        )
        self.fr_block = FRBlock(cp_in_c)

    def forward(self, x, hsi_tensor):
        """

        :param x:   输入的图像  b c w h
        :return:    形状是  b c w h   # c 应该时cp_in_c
        """

        # print(x_input.shape)

        x1 = self.conv(x)
        assert torch.isnan(x1).sum() == 0, print("////")

        x2 = self.psra(x1,hsi_tensor)  # 至此cp分解完成，得到了低秩张量x2  后续进行恢复
        assert torch.isnan(x2).sum() == 0, print("////")

        # x2 : b cp_in_c w h
        out = x2 * x1
        assert torch.isnan(out).sum() == 0, print("////")
        out = self.fr_block(out)
        return out


# patch 的 W、H 需能被 4 整除（两次 stride-2 下采样）；cp_in_c 需能被 heads_num 整除
class UDoubleTransformerCP3(nn.Module):
    def __init__(self, c_in, w_in, h_in, cp_in_c, c_out, heads_num, stage, rtgb_num, hsi_in_c=None):
        super(UDoubleTransformerCP3, self).__init__()
        self.stage = stage
        if hsi_in_c is None:
            hsi_in_c = c_out
        self.hsi_in_c = hsi_in_c
        self.conv0 = nn.Conv2d(c_in, cp_in_c, kernel_size=(3, 3), stride=(1, 1), padding=1)
        self.conv00 = nn.Conv2d(c_in, c_out, kernel_size=(3, 3), stride=(1, 1), padding=1)
        # 多尺度金字塔：全分辨率 -> 1/2 (sirg1) -> 1/4 (sirg2) -> 两次上采样 + 跨尺度跳跃
        self.conv_de = nn.Conv2d(cp_in_c, cp_in_c, 4, 2, 1, bias=False)  # 1/2
        self.conv_de2 = nn.Conv2d(cp_in_c, cp_in_c, 4, 2, 1, bias=False)  # 1/2 -> 1/4
        self.conv_de_hsi = nn.Conv2d(hsi_in_c, hsi_in_c, 4, 2, 1, bias=False)
        self.conv_de_hsi2 = nn.Conv2d(hsi_in_c, hsi_in_c, 4, 2, 1, bias=False)

        self.sirg1 = sirg(w_in // 2, h_in // 2, cp_in_c, heads_num, rtgb_num, hsi_in_c)
        self.sirg2 = sirg(w_in // 4, h_in // 4, cp_in_c, heads_num, rtgb_num, hsi_in_c)

        self.fusion_mid = nn.Conv2d(cp_in_c * 2, cp_in_c, (1, 1), (1, 1), bias=False)  # sirg2↑ 与 sirg1 在 1/2 尺度融合
        self.conv_up1 = nn.ConvTranspose2d(cp_in_c, cp_in_c, stride=2, kernel_size=2, padding=0, output_padding=0)  # 1/4 -> 1/2
        self.conv_up2 = nn.ConvTranspose2d(cp_in_c, cp_in_c, stride=2, kernel_size=2, padding=0, output_padding=0)  # 1/2 -> 1

        self.conv1 = nn.Sequential(
            nn.Conv2d(cp_in_c, 32, (3, 3), (1, 1), 1, bias=False),
            nn.LeakyReLU(negative_slope=0.2, inplace=False),
            nn.Conv2d(32, 32, (3, 3), (1, 1), 1, bias=False),
            nn.Conv2d(32, cp_in_c, (3, 3), (1, 1), 1, bias=False),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(cp_in_c, 32, (3, 3), (1, 1), 1, bias=False),
            nn.LeakyReLU(negative_slope=0.2, inplace=False),
            nn.Conv2d(32, 32, (3, 3), (1, 1), 1, bias=False),
            nn.Conv2d(32, c_out, (3, 3), (1, 1), 1, bias=False),
        )

        self.conv1_fu = nn.Conv2d(cp_in_c, cp_in_c, (1, 1), (1, 1), bias=False)
        self.conv1_fu2 = nn.Conv2d(cp_in_c, cp_in_c, (1, 1), (1, 1), bias=False)
        self.conv1_fu3 = nn.Conv2d(cp_in_c, cp_in_c, (1, 1), (1, 1), bias=False)
        self.fusion_final = nn.Conv2d(2 * c_out, c_out, (1, 1), (1, 1), bias=False)
        self.se = SEBlock(c_out)##第五次

    def forward(self, x,x_hsi):
        """

        :param x: 输入的图像 b c w h
        :return:
        """
        x = x.float()
        x_hsi = x_hsi.float()
        x0 = self.conv0(x)  # 全分辨率浅层特征 (B, cp_in_c, W, H)
        x_de = self.conv_de(x0)  # 1/2
        x_hsi_de = self.conv_de_hsi(x_hsi)
        x_hsi_de2 = self.conv_de_hsi2(x_hsi_de)  # 1/4，与 sirg2 对齐

        fea1 = self.sirg1(x_de, x_hsi_de)  # SIRG1 @ 1/2
        fea_d = self.conv_de2(fea1)  # 1/4
        fea2 = self.sirg2(fea_d, x_hsi_de2)  # SIRG2 @ 1/4

        fea2 = self.conv1_fu3(fea2)
        fea_up = self.conv_up1(fea2)  # 1/4 -> 1/2，与 sirg1 跳跃连接
        fea_mid = self.fusion_mid(torch.cat([fea_up, self.conv1_fu2(fea1)], dim=1))

        fea_full = self.conv_up2(fea_mid)  # 1/2 -> 全分辨率
        out = self.conv1(fea_full)
        out = self.conv2(self.conv1_fu(x0) + out)  # 全分辨率浅层跳跃
        out1 = self.conv00(x)     # 直接从原图输出31的跳跃连接
        # out = out1 + out
        out = self.se(out) ## 第五次
        out = self.fusion_final(torch.cat([out, out1], dim=1))  # Conv2d(2*c_out, c_out, 1)

        return out

# #         #     print(f"Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}/{len(dataloader)}, Loss: {loss.item():.4f}")
