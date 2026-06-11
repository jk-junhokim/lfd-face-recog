import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce, repeat
import torchvision.models as models

from torchvision.models import ResNet18_Weights, ResNet50_Weights

class Resnet18(nn.Module):
    def __init__(self, num_classes, in_channels=3):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT
        self.x_bkbone = self.adapt_backbone(models.resnet18(weights=weights,progress=False), in_channels=in_channels)


        self.final_out = nn.Linear(512, num_classes)
        self.last_bn = nn.BatchNorm1d(512)

    def adapt_backbone(self, resnet, in_channels):
        # delete adap avg pool and classifier
        resnet.avgpool = nn.Identity()
        resnet.fc = nn.Identity()

        
        if in_channels != 3:
            resnet.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3,
                                bias=False)
            
        return resnet

    def bkbone_forward(self, bkbone, x):
        x = bkbone.conv1(x)
        x = bkbone.bn1(x)
        x = bkbone.relu(x)
        x = bkbone.maxpool(x)

        x = bkbone.layer1(x)
        x = bkbone.layer2(x)
        x = bkbone.layer3(x)
        x = bkbone.layer4(x)
        return x

    def forward(self, x):
        x_feat = self.bkbone_forward(self.x_bkbone, x) 
        features = reduce(x_feat, 'b c h w -> b c', 'mean')
        features = self.last_bn(features)
        out = self.final_out(features)
        return out

class Resnet50(nn.Module):
    def __init__(self, num_classes, in_channels=3):
        super().__init__()
        weights = ResNet50_Weights.DEFAULT
        self.x_bkbone = self.adapt_backbone(models.resnet50(weights=weights,progress=False), in_channels=in_channels)


        self.final_out = nn.Linear(2048, num_classes)
        self.last_bn = nn.BatchNorm1d(2048)

		

    def adapt_backbone(self, resnet, in_channels):
        # delete adap avg pool and classifier
        resnet.avgpool = nn.Identity()
        resnet.fc = nn.Identity()


        if in_channels != 3:
            resnet.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3,
                                bias=False)
            
        return resnet
	
    def bkbone_forward(self, bkbone, x):
        x = bkbone.conv1(x)
        x = bkbone.bn1(x)
        x = bkbone.relu(x)
        x = bkbone.maxpool(x)

        x = bkbone.layer1(x)
        x = bkbone.layer2(x)
        x = bkbone.layer3(x)
        x = bkbone.layer4(x)
        return x

    def forward(self, x):
        x_feat = self.bkbone_forward(self.x_bkbone,x);print(x_feat.shape)
        features = reduce(x_feat, 'b c h w -> b c', 'mean')
        features = self.last_bn(features)
        out = self.final_out(features)
        return out

if __name__ == "__main__":
    num_vgg_classes = 8631
    rn = Resnet18(num_vgg_classes,3)
    im = torch.randn(4,3,160,160)
    print(rn(im).shape)
	