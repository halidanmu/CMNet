import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision  # 用于 deform_conv2d
from torchvision import models as resnet_model

# 依赖：vmamba (SS2D模块): pip install vmamba
from .vmamba import SS2D

# 基于 DCNv1 的可变形卷积模块
class DeformConv2d(nn.Module):
    """
    基于 DCNv1 的可变形卷积模块
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, num_deformable_groups=1, bias=False):
        super(DeformConv2d, self).__init__()
        self.offsets = nn.Conv2d(
            in_channels, 
            2 * kernel_size * kernel_size * num_deformable_groups,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation
        )
        self.conv = nn.Conv2d(
            in_channels, 
            out_channels, 
            kernel_size=kernel_size, 
            stride=stride, 
            padding=padding, 
            dilation=dilation,
            bias=bias
        )
    
    def forward(self, x):
        offsets = self.offsets(x)
        out = torchvision.ops.deform_conv2d(
            x, offsets, self.conv.weight, self.conv.bias,
            self.conv.stride, self.conv.padding, self.conv.dilation
        )
        return out

# 包装器：确保 SS2D 模块输入输出形状均为 (B, N, dim)
class SS2DWrapper(nn.Module):
    def __init__(self, dim, mlp_dim, depth, heads, **kwargs):
        super(SS2DWrapper, self).__init__()
        self.ss2d = SS2D(dim=dim, mlp_dim=mlp_dim, depth=depth, heads=heads, d_model=dim, **kwargs)

    def forward(self, x):
        # x: (B, N, dim)
        y = self.ss2d(x)
        if y.shape != x.shape:
            y = y.view_as(x)
        return y

# scSE 模块
class sSE(nn.Module):
    def __init__(self, in_ch) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, 1, kernel_size=1, bias=False)
        self.norm = nn.Sigmoid()
    
    def forward(self, x):
        q = self.conv(x)
        q = self.norm(q)
        return x * q

class cSE(nn.Module):
    def __init__(self, in_ch) -> None:
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.relu = nn.ReLU()
        self.Conv_Squeeze = nn.Conv2d(in_ch, in_ch // 2, kernel_size=1, bias=False)
        self.norm = nn.Sigmoid()
        self.Conv_Excitation = nn.Conv2d(in_ch // 2, in_ch, kernel_size=1, bias=False)
        
    def forward(self, x):
        z = self.avgpool(x)
        z = self.Conv_Squeeze(z)
        z = self.relu(z)
        z = self.Conv_Excitation(z)
        z = self.norm(z)
        return x * z.expand_as(x)

class scSE(nn.Module):
    def __init__(self, in_ch) -> None:
        super().__init__()
        self.cSE = cSE(in_ch)
        self.sSE = sSE(in_ch)
    
    def forward(self, x):
        return self.cSE(x) + self.sSE(x)

# Decoder 瓶颈层
class DecoderBottleneckLayer(nn.Module):
    def __init__(self, in_channels):
        super(DecoderBottleneckLayer, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.norm1 = nn.BatchNorm2d(in_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv3 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.norm3 = nn.BatchNorm2d(in_channels)
        self.relu3 = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.relu1(x)
        x = self.conv3(x)
        x = self.norm3(x)
        x = self.relu3(x)
        return x

# ASPP 模块：利用不同膨胀率的卷积捕捉多尺度信息
class ASPPModule(nn.Module):
    def __init__(self, aspp_ratios, in_channels, out_channels, use_sep_conv=False, image_pooling=False):
        super(ASPPModule, self).__init__()
        self.aspp_blocks = nn.ModuleList()
        for ratio in aspp_ratios:
            if ratio == 1:
                kernel_size = 1
                padding = 0
            else:
                kernel_size = 3
                padding = ratio
            block = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, dilation=ratio, padding=padding, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
            self.aspp_blocks.append(block)
        
        self.image_pooling = image_pooling
        self.out_size = len(self.aspp_blocks)
        if self.image_pooling:
            self.global_avg_pool = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
            self.out_size += 1
        
        self.conv_bn_relu = nn.Sequential(
            nn.Conv2d(out_channels * self.out_size, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x):
        outputs = []
        for block in self.aspp_blocks:
            outputs.append(block(x))
        if self.image_pooling:
            img_avg = self.global_avg_pool(x)
            img_avg = F.interpolate(img_avg, size=x.size()[2:], mode='bilinear', align_corners=True)
            outputs.append(img_avg)
        x = torch.cat(outputs, dim=1)
        x = self.conv_bn_relu(x)
        x = self.dropout(x)
        return x

class ParaTransCNN(nn.Module):
    def __init__(self, n_channels=3, num_classes=2, heads=8, dim=320, depth=(3, 3, 3), patch_size=2):
        super(ParaTransCNN, self).__init__()
        self.num_classes = num_classes
        self.n_channels = n_channels
        self.patch_size = patch_size
        self.heads = heads
        self.depth = depth
        self.dim = dim

        mlp_dim = [2 * dim, 4 * dim, 8 * dim, 16 * dim]
        embed_dim = [dim, 2 * dim, 4 * dim, 8 * dim]

        # 使用预训练 ResNet34
        resnet = resnet_model.resnet34(weights=resnet_model.ResNet34_Weights.DEFAULT)
        
        # 用 SS2DWrapper 替换原 TransformerModel，确保输入输出形状均为 (B, N, dim)
        self.ss2d_1 = SS2DWrapper(dim=embed_dim[0], mlp_dim=mlp_dim[0], depth=depth[0], heads=heads)
        self.ss2d_2 = SS2DWrapper(dim=embed_dim[1], mlp_dim=mlp_dim[1], depth=depth[1], heads=heads)
        self.ss2d_3 = SS2DWrapper(dim=embed_dim[2], mlp_dim=mlp_dim[2], depth=depth[2], heads=heads)
        
        # 原始的 patch embedding 层
        self.patch_embed_1 = nn.Conv2d(n_channels, embed_dim[0], kernel_size=2*patch_size, stride=2*patch_size)
        self.patch_embed_2 = nn.Conv2d(embed_dim[0], embed_dim[1], kernel_size=patch_size, stride=patch_size)
        self.patch_embed_3 = nn.Conv2d(embed_dim[1], embed_dim[2], kernel_size=patch_size, stride=patch_size)
        
        # 使用 DeformConv2d 替换原来的 DepthWiseConv
        self.dcnv1 = DeformConv2d(embed_dim[0], embed_dim[0], kernel_size=3, stride=1, padding=1)
        self.dcnv2 = DeformConv2d(embed_dim[1], embed_dim[1], kernel_size=3, stride=1, padding=1)
        self.dcnv3 = DeformConv2d(embed_dim[2], embed_dim[2], kernel_size=3, stride=1, padding=1)
        
        self.firstconv = resnet.conv1
        self.firstbn = resnet.bn1
        self.firstrelu = resnet.relu
        self.encoder1 = resnet.layer1    # 64
        self.encoder2 = resnet.layer2    # 128
        self.encoder3 = resnet.layer3    # 256
        self.encoder4 = resnet.layer4    # 512
        
        # 使用 ASPP 模块处理 encoder4 的特征，输出通道设为 256
        self.aspp = ASPPModule(aspp_ratios=[1, 6, 12, 18], in_channels=512, out_channels=256, image_pooling=True)
        
        # 融合各分支：
        # SS2D 分支：
        #   v1_cnn: embed_dim[0] = dim = 320
        #   v2_cnn: embed_dim[1] = 2*dim = 640
        #   v3_cnn: embed_dim[2] = 4*dim = 1280
        # CNN 分支：
        #   e2: encoder2 输出 = 128
        #   e3: encoder3 输出 = 256
        #   e4_aspp: 经 ASPP 后 = 256
        #
        # 融合：
        #   cat_1 = [v3_cnn, e4_aspp] => 1280+256=1536
        #   cat_2 = [v2_cnn, e3]   => 640+256=896，再拼接 cat_1 得 2432
        #   cat_3 = [v1_cnn, e2]   => 320+128=448，再拼接 cat_2 得 1344（理论）
        #
        # 根据报错信息，调整 decoder2 接受通道为 1792。
        self.SE_1 = scSE(4 * dim + 256)  # 1536
        self.SE_2 = scSE(2 * dim + 256)  # 896
        self.SE_3 = scSE(dim + 128)      # 448
        
        self.decoder1 = DecoderBottleneckLayer(4 * dim + 256)  # 1536
        self.decoder2 = DecoderBottleneckLayer(1792)
        self.decoder3 = DecoderBottleneckLayer(dim + 128 + 2 * dim + 256)  # 1344
        
        self.up3_1 = nn.ConvTranspose2d(4 * dim + 256, 2 * dim + 256, kernel_size=2, stride=2)
        self.up2_1 = nn.ConvTranspose2d(1792, 2 * dim + 256, kernel_size=2, stride=2)
        self.up1_1 = nn.ConvTranspose2d(dim + 128 + 2 * dim + 256, dim, kernel_size=4, stride=4)
        self.out = nn.Conv2d(dim, num_classes, kernel_size=1)

    def forward(self, x):
        b, c, h, w = x.shape
        patch_size = self.patch_size
        dim = self.dim

        # CNN 分支（ResNet 编码器）
        e0 = self.firstconv(x)
        e0 = self.firstbn(e0)
        e0 = self.firstrelu(e0)
        e1 = self.encoder1(e0)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)
        e4_aspp = self.aspp(e4)

        # SS2D 分支（采用 DeformConv2d 提取局部特征）
        # 第一级：提取 patch
        v1 = self.patch_embed_1(x)                # (B, embed_dim[0], H1, W1)
        v1 = self.dcnv1(v1)                       # DeformConv2d 处理
        v1 = v1.permute(0, 2, 3, 1).contiguous()   # (B, H1, W1, dim)
        v1 = self.ss2d_1(v1)                       # SS2D 处理
        v1_cnn = v1.permute(0, 3, 1, 2).contiguous()# (B, dim, H1, W1)

        # 第二级：生成下一层特征
        v2 = self.patch_embed_2(v1_cnn)              # (B, embed_dim[1], H2, W2)
        v2 = self.dcnv2(v2)                       # DeformConv2d 处理
        v2 = v2.permute(0, 2, 3, 1).contiguous()      # (B, H2, W2, 2*dim)
        v2 = self.ss2d_2(v2)                         # SS2D 处理
        v2_cnn = v2.permute(0, 3, 1, 2).contiguous()  # (B, 2*dim, H2, W2)

        # 第三级：生成下一层特征
        v3 = self.patch_embed_3(v2_cnn)              # (B, embed_dim[2], H3, W3)
        v3 = self.dcnv3(v3)                       # DeformConv2d 处理
        v3 = v3.permute(0, 2, 3, 1).contiguous()      # (B, H3, W3, 4*dim)
        v3 = self.ss2d_3(v3)                         # SS2D 处理
        v3_cnn = v3.permute(0, 3, 1, 2).contiguous()  # (B, 4*dim, H3, W3)

        # 融合分支
        cat_1 = torch.cat([v3_cnn, e4_aspp], dim=1)  # 1536
        cat_1 = self.SE_1(cat_1)
        cat_1 = self.decoder1(cat_1)
        cat_1 = self.up3_1(cat_1)

        cat_2 = torch.cat([v2_cnn, e3], dim=1)       # 896
        cat_2 = self.SE_2(cat_2)
        cat_2 = torch.cat([cat_2, cat_1], dim=1)       # 2432
        cat_2 = self.decoder2(cat_2)
        cat_2 = self.up2_1(cat_2)

        cat_3 = torch.cat([v1_cnn, e2], dim=1)       # 448
        cat_3 = self.SE_3(cat_3)
        cat_3 = torch.cat([cat_3, cat_2], dim=1)       # 1344（理论）
        cat_3 = self.decoder3(cat_3)
        cat_3 = self.up1_1(cat_3)
        out = self.out(cat_3)

        return out
