import os
import math
import torch
import torch.nn as nn
import torch.utils.model_zoo as model_zoo
from .quant_conv import Quant_Conv2d, Quant_Linear

__all__ = [
    'VGG', 'vgg11', 'vgg11_bn', 'vgg13', 'vgg13_bn', 'gc_vgg16', 'ft_vgg16', 'ds_vgg16', 'vgg16_bn', 'vgg19_bn', 'vgg19',
    'ft_vgg16_4096', 'qft_vgg16_4096', 'qft_vgg16bn_4096'
]

# you need to download the models to ~/.torch/models
# model_urls = {
#     'vgg11': 'https://download.pytorch.org/models/vgg11-bbd30ac9.pth',
#     'vgg13': 'https://download.pytorch.org/models/vgg13-c768596a.pth',
#     'vgg16': 'https://download.pytorch.org/models/vgg16-397923af.pth',
#     'vgg19': 'https://download.pytorch.org/models/vgg19-dcbb9e9d.pth',
#     'vgg11_bn': 'https://download.pytorch.org/models/vgg11_bn-6002323d.pth',
#     'vgg13_bn': 'https://download.pytorch.org/models/vgg13_bn-abd245e5.pth',
#     'vgg16_bn': 'https://download.pytorch.org/models/vgg16_bn-6c64b313.pth',
#     'vgg19_bn': 'https://download.pytorch.org/models/vgg19_bn-c79401a0.pth',
# }
models_dir = os.path.expanduser('~/.torch/models')
model_name = {
    'vgg11': 'vgg11-bbd30ac9.pth',
    'vgg11_bn': 'vgg11_bn-6002323d.pth',
    'vgg13': 'vgg13-c768596a.pth',
    'vgg13_bn': 'vgg13_bn-abd245e5.pth',
    'gc_vgg16': 'vgg16-397923af.pth',
    'vgg16_bn': 'vgg16_bn-6c64b313.pth',
    'vgg19': 'vgg19-dcbb9e9d.pth',
    'vgg19_bn': 'vgg19_bn-c79401a0.pth',
}


class QVN_BasicBlock(nn.Module):
    def __init__(self, inplanes, planes):
        super(QVN_BasicBlock, self).__init__()
        self.conv1 = Quant_Conv2d(inplanes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv2 = Quant_Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        out = self.conv1(x)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.relu(out)

        out = self.maxpool(out)
        
        return out


class QVN_NormalBlock(nn.Module):
    def __init__(self, inplanes, planes):
        super(QVN_NormalBlock, self).__init__()
        self.conv1 = Quant_Conv2d(inplanes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv2 = Quant_Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv3 = Quant_Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True)

        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        out = self.conv1(x)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.relu(out)

        out = self.maxpool(out)
        
        return out


class QVN_BN_BasicBlock(nn.Module):
    def __init__(self, inplanes, planes):
        super(QVN_BN_BasicBlock, self).__init__()
        self.conv1 = Quant_Conv2d(inplanes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv2 = Quant_Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bn1 = nn.BatchNorm2d(planes)
        self.bn2 = nn.BatchNorm2d(planes)

    def forward(self, x):
        out = self.conv1(x)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.relu(out)

        out = self.maxpool(out)
        
        return out


class QVN_BN_NormalBlock(nn.Module):
    def __init__(self, inplanes, planes):
        super(QVN_BN_NormalBlock, self).__init__()
        self.conv1 = Quant_Conv2d(inplanes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv2 = Quant_Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv3 = Quant_Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True)

        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bn1 = nn.BatchNorm2d(planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.bn3 = nn.BatchNorm2d(planes)

    def forward(self, x):
        out = self.conv1(x)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.relu(out)

        out = self.maxpool(out)
        
        return out


class VN_BasicBlock(nn.Module):
    def __init__(self, inplanes, planes):
        super(VN_BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        out = self.conv1(x)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.relu(out)

        out = self.maxpool(out)
        
        return out


class VN_NormalBlock(nn.Module):
    def __init__(self, inplanes, planes):
        super(VN_NormalBlock, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv3 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True)

        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        out = self.conv1(x)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.relu(out)

        out = self.maxpool(out)
        
        return out


class FT_BasicBlock(nn.Module):
    def __init__(self, inplanes, planes):
        super(FT_BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        if inplanes > 3:
            self.fg_conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.fg_conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        out = self.conv1(x)
        if x.shape[1] > 3:
            out += self.fg_conv1(x)
        out1 = self.relu(out)

        out = self.conv2(out1)
        out += self.fg_conv2(out1)
        out = self.relu(out)

        out = self.maxpool(out)
        
        return out


class FT_NormalBlock(nn.Module):
    def __init__(self, inplanes, planes):
        super(FT_NormalBlock, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.fg_conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=1, padding=1, bias=False)

        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.fg_conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)

        self.conv3 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.fg_conv3 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)

        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        out = self.conv1(x)
        out += self.fg_conv1(x)
        out1 = self.relu(out)

        out = self.conv2(out1)
        out += self.fg_conv2(out1)
        out1 = self.relu(out)

        out = self.conv3(out1)
        out += self.fg_conv3(out1)
        out = self.relu(out)

        out = self.maxpool(out)
        
        return out


class DS_BasicBlock(nn.Module):
    def __init__(self, inplanes, planes):
        super(DS_BasicBlock, self).__init__()
        cluster_size = 16
        self.fg_num = int(planes // cluster_size)
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        if inplanes > 3:
            self.fg_conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=1, padding=1, bias=True, groups=self.fg_num)
            self.fg2_conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=1, padding=1, bias=True, groups=self.fg_num)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.fg_conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True, groups=self.fg_num)
        self.fg2_conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True, groups=self.fg_num)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        out = self.conv1(x)
        if x.shape[1] > 3:
            out += self.fg_conv1(x)
            out += self.fg2_conv1(x)
        out1 = self.relu(out)

        out = self.conv2(out1)
        out += self.fg_conv2(out1)
        out += self.fg2_conv2(out1)
        out = self.relu(out)

        out = self.maxpool(out)
        
        return out


class DS_NormalBlock(nn.Module):
    def __init__(self, inplanes, planes):
        super(DS_NormalBlock, self).__init__()
        cluster_size = 16
        self.fg_num = int(planes // cluster_size)
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.fg_conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=1, padding=1, bias=True, groups=self.fg_num)
        self.fg2_conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=1, padding=1, bias=True, groups=self.fg_num)

        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.fg_conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True, groups=self.fg_num)
        self.fg2_conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True, groups=self.fg_num)

        self.conv3 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.fg_conv3 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True, groups=self.fg_num)
        self.fg2_conv3 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True, groups=self.fg_num)

        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        out = self.conv1(x)
        out += self.fg_conv1(x)
        out += self.fg2_conv1(x)
        out1 = self.relu(out)

        out = self.conv2(out1)
        out += self.fg_conv2(out1)
        out += self.fg2_conv2(out1)
        out1 = self.relu(out)

        out = self.conv3(out1)
        out += self.fg_conv3(out1)
        out += self.fg2_conv3(out1)
        out = self.relu(out)

        out = self.maxpool(out)
        
        return out



class BasicBlock(nn.Module):
    def __init__(self, inplanes, planes):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        if inplanes > 3:
            self.fg_conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.fg_conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        out = self.conv1(x)
        if x.shape[1] > 3:
            out += self.fg_conv1(x)
        out1 = self.relu(out)

        out = self.conv2(out1)
        out += self.fg_conv2(out1)
        out = self.relu(out)

        out = self.maxpool(out)
        
        return out


class NormalBlock(nn.Module):
    def __init__(self, inplanes, planes):
        super(NormalBlock, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.fg_conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=1, padding=1, bias=True)

        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.fg_conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True)

        self.conv3 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.fg_conv3 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True)

        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        out = self.conv1(x)
        out += self.fg_conv1(x)
        out1 = self.relu(out)

        out = self.conv2(out1)
        out += self.fg_conv2(out1)
        out1 = self.relu(out)

        out = self.conv3(out1)
        out += self.fg_conv3(out1)
        out = self.relu(out)

        out = self.maxpool(out)
        
        return out
    

class VGG(nn.Module):

    def __init__(self, block_a, block_b, num_classes=1000, init_weights=True):
        super(VGG, self).__init__()
        self.layer1 = self._fg_make_layer(block_a, 3, 64)
        self.layer2 = self._fg_make_layer(block_a, 64, 128)
        self.layer3 = self._fg_make_layer(block_b, 128, 256)
        self.layer4 = self._fg_make_layer(block_b, 256, 512)
        self.layer5 = self._fg_make_layer(block_b, 512, 512)
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, num_classes)
        )
        if init_weights:
            self._initialize_weights()

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.layer5(out)
        out = out.view(x.size(0), -1)
        out = self.classifier(out)
        return out

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)
                m.bias.data.zero_()


    def _fg_make_layer(self, block, inplanes, planes):
        layer = block(inplanes, planes)
        return nn.Sequential(layer)


class FT_VGG_4096(nn.Module):

    def __init__(self, block_a, block_b, num_classes=1000, init_weights=True):
        super(FT_VGG_4096, self).__init__()
        self.layer1 = self._fg_make_layer(block_a, 3, 64)
        self.layer2 = self._fg_make_layer(block_a, 64, 128)
        self.layer3 = self._fg_make_layer(block_b, 128, 256)
        self.layer4 = self._fg_make_layer(block_b, 256, 512)
        self.layer5 = self._fg_make_layer(block_b, 512, 512)
        self.avgpool = nn.AvgPool2d(7, stride=1)
        
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout()
        self.fc1 = nn.Linear(512, 4096)
        self.fc2 = nn.Linear(4096,4096)
        self.fc3 = nn.Linear(4096, num_classes)

        self.fg_fc2 = nn.Linear(4096, 4096, bias=False)
        self.fg_fc3 = nn.Linear(4096, 1000, bias=False)

        # if init_weights:
        #     self._initialize_weights()

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.layer5(out)
        out = self.avgpool(out)
        out = out.view(x.size(0), -1)
        
        out = self.fc1(out)
        out = self.relu(out)
        out = self.drop(out)

        out_fc = self.fc2(out)
        out_fc += self.fg_fc2(out)
        out = self.relu(out_fc)
        out = self.drop(out)

        out_fc = self.fc3(out)
        out_fc += self.fg_fc3(out)

        return out_fc

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)
                m.bias.data.zero_()


    def _fg_make_layer(self, block, inplanes, planes):
        layer = block(inplanes, planes)
        return nn.Sequential(layer)


class QFT_VGG_4096(nn.Module):

    def __init__(self, block_a, block_b, num_classes=1000, init_weights=True):
        super(QFT_VGG_4096, self).__init__()
        self.layer1 = self._fg_make_layer(block_a, 3, 64)
        self.layer2 = self._fg_make_layer(block_a, 64, 128)
        self.layer3 = self._fg_make_layer(block_b, 128, 256)
        self.layer4 = self._fg_make_layer(block_b, 256, 512)
        self.layer5 = self._fg_make_layer(block_b, 512, 512)
        self.avgpool = nn.AvgPool2d(7, stride=1)
        
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout()
        self.fc1 = Quant_Linear(512, 4096)
        self.fc2 = Quant_Linear(4096,4096)
        self.fc3 = Quant_Linear(4096, num_classes)
        # if init_weights:
        #     self._initialize_weights()

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.layer5(out)
        out = self.avgpool(out)
        out = out.view(x.size(0), -1)
        
        out = self.fc1(out)
        out = self.relu(out)
        out = self.drop(out)

        out = self.fc2(out)
        out = self.relu(out)
        out = self.drop(out)

        out = self.fc3(out)

        return out

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)
                m.bias.data.zero_()


    def _fg_make_layer(self, block, inplanes, planes):
        layer = block(inplanes, planes)
        return nn.Sequential(layer)


def make_layers(cfg, batch_norm=False):
    layers = []
    in_channels = 3
    for v in cfg:
        if v == 'M':
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        else:
            conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
            if batch_norm:
                layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
            else:
                layers += [conv2d, nn.ReLU(inplace=True)]
            in_channels = v
    return nn.Sequential(*layers)

fg_cfg = [[3, 64], [64, 128], [128, 256], [256, 512]]

cfg = {
    'A': [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'B': [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'D': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M'],
    'E': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 512, 512, 512, 512, 'M']
}


def vgg11(pretrained=False, **kwargs):
    """VGG 11-layer model (configuration "A")

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    if pretrained:
        kwargs['init_weights'] = False
    model = VGG(make_layers(cfg['A']), **kwargs)
    if pretrained:
        model.load_state_dict(torch.load(os.path.join(models_dir, model_name['vgg11'])))
    return model


def vgg11_bn(pretrained=False, **kwargs):
    """VGG 11-layer model (configuration "A") with batch normalization

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    if pretrained:
        kwargs['init_weights'] = False
    model = VGG(make_layers(cfg['A'], batch_norm=True), **kwargs)
    if pretrained:
        model.load_state_dict(torch.load(os.path.join(models_dir, model_name['vgg11_bn'])))
    return model


def vgg13(pretrained=False, **kwargs):
    """VGG 13-layer model (configuration "B")

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    if pretrained:
        kwargs['init_weights'] = False
    model = VGG(make_layers(cfg['B']), **kwargs)
    if pretrained:
        model.load_state_dict(torch.load(os.path.join(models_dir, model_name['vgg13'])))
    return model


def vgg13_bn(pretrained=False, **kwargs):
    """VGG 13-layer model (configuration "B") with batch normalization

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    if pretrained:
        kwargs['init_weights'] = False
    model = VGG(make_layers(cfg['B'], batch_norm=True), **kwargs)
    if pretrained:
        model.load_state_dict(torch.load(os.path.join(models_dir, model_name['vgg13_bn'])))
    return model


def ft_vgg16(pretrained=False, **kwargs):
    """VGG 16-layer model (configuration "D")

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    if pretrained:
        kwargs['init_weights'] = False
    model = VGG(BasicBlock, NormalBlock, **kwargs)
    if pretrained:
        model.load_state_dict(torch.load(os.path.join(models_dir, model_name['vgg16'])))
    return model


def ft_vgg16_4096(pretrained=False, **kwargs):
    """VGG 16-layer model (configuration "D")

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    if pretrained:
        kwargs['init_weights'] = False
    model = FT_VGG_4096(FT_BasicBlock, FT_NormalBlock, **kwargs)
    if pretrained:
        model.load_state_dict(torch.load(os.path.join(models_dir, model_name['vgg16'])))
    return model


def qft_vgg16_4096(pretrained=False, **kwargs):
    """VGG 16-layer model (configuration "D")

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    if pretrained:
        kwargs['init_weights'] = False
    model = QFT_VGG_4096(QVN_BasicBlock, QVN_NormalBlock, **kwargs)
    if pretrained:
        model.load_state_dict(torch.load(os.path.join(models_dir, model_name['vgg16'])))
    return model


def qft_vgg16bn_4096(pretrained=False, **kwargs):
    """VGG 16-layer model (configuration "D")

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    if pretrained:
        kwargs['init_weights'] = False
    model = QFT_VGG_4096(QVN_BN_BasicBlock, QVN_BN_NormalBlock, **kwargs)
    if pretrained:
        model.load_state_dict(torch.load(os.path.join(models_dir, model_name['vgg16'])))
    return model

def vgg16_bn(pretrained=False, **kwargs):
    """VGG 16-layer model (configuration "D") with batch normalization

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    if pretrained:
        kwargs['init_weights'] = False
    model = VGG(make_layers(cfg['D'], batch_norm=True), **kwargs)
    if pretrained:
        model.load_state_dict(torch.load(os.path.join(models_dir, model_name['vgg16_bn'])))
    return model


def vgg19(pretrained=False, **kwargs):
    """VGG 19-layer model (configuration "E")

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    if pretrained:
        kwargs['init_weights'] = False
    model = VGG(make_layers(cfg['E']), **kwargs)
    if pretrained:
        model.load_state_dict(torch.load(os.path.join(models_dir, model_name['vgg19'])))
    return model


def vgg19_bn(pretrained=False, **kwargs):
    """VGG 19-layer model (configuration "E") with batch normalization

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    if pretrained:
        kwargs['init_weights'] = False
    model = VGG(make_layers(cfg['E'], batch_norm=True), **kwargs)
    if pretrained:
        model.load_state_dict(torch.load(os.path.join(models_dir, model_name['vgg19_bn'])))
    return model
