import torch
import torch.nn as nn
import utils.torch_DLT as torch_DLT
import utils.torch_homo_transform as torch_homo_transform
import utils.torch_tps_transform as torch_tps_transform
import ssl
import torch.nn.functional as f
import cv2
import numpy as np
import torchvision.models as models
import torchvision.transforms as t

resize_512 = t.Resize((512, 512))

grid_h = 12
grid_w = 12

def draw_mesh_on_warp(warp: np.ndarray, f_local: np.ndarray) -> np.ndarray:
    warp = np.ascontiguousarray(warp)
    point_color = (0, 255, 0)
    thickness = 2
    line_type = 8
    for i in range(grid_h + 1):
        for j in range(grid_w + 1):
            if j == grid_w and i == grid_h:
                continue
            elif j == grid_w:
                cv2.line(warp, (int(f_local[i, j, 0]), int(f_local[i, j, 1])), (int(f_local[i + 1, j, 0]), int(f_local[i + 1, j, 1])), point_color, thickness, line_type)
            elif i == grid_h:
                cv2.line(warp, (int(f_local[i, j, 0]), int(f_local[i, j, 1])), (int(f_local[i, j + 1, 0]), int(f_local[i, j + 1, 1])), point_color, thickness, line_type)
            else:
                cv2.line(warp, (int(f_local[i, j, 0]), int(f_local[i, j, 1])), (int(f_local[i + 1, j, 0]), int(f_local[i + 1, j, 1])), point_color, thickness, line_type)
                cv2.line(warp, (int(f_local[i, j, 0]), int(f_local[i, j, 1])), (int(f_local[i, j + 1, 0]), int(f_local[i, j + 1, 1])), point_color, thickness, line_type)
    return warp

def h2mesh(h: torch.Tensor, rigid_mesh: torch.Tensor) -> torch.Tensor:
    h_inv = torch.inverse(h)
    ori_pt = rigid_mesh.reshape(rigid_mesh.size()[0], -1, 2)
    ones = torch.ones(rigid_mesh.size()[0], (grid_h + 1) * (grid_w + 1), 1)
    if torch.cuda.is_available():
        ori_pt = ori_pt.cuda()
        ones = ones.cuda()
    ori_pt = torch.cat((ori_pt, ones), 2)
    tar_pt = torch.matmul(h_inv, ori_pt.permute(0, 2, 1))
    mesh_x = torch.unsqueeze(tar_pt[:, 0, :] / tar_pt[:, 2, :], 2)
    mesh_y = torch.unsqueeze(tar_pt[:, 1, :] / tar_pt[:, 2, :], 2)
    mesh = torch.cat((mesh_x, mesh_y), 2).reshape([rigid_mesh.size()[0], grid_h + 1, grid_w + 1, 2])
    return mesh

def get_rigid_mesh(batch_size: int, height: int, width: int) -> torch.Tensor:
    ww = torch.matmul(torch.ones([grid_h + 1, 1]), torch.unsqueeze(torch.linspace(0., float(width), grid_w + 1), 0))
    hh = torch.matmul(torch.unsqueeze(torch.linspace(0.0, float(height), grid_h + 1), 1), torch.ones([1, grid_w + 1]))
    if torch.cuda.is_available():
        ww = ww.cuda()
        hh = hh.cuda()
    ori_pt = torch.cat((ww.unsqueeze(2), hh.unsqueeze(2)), 2)
    ori_pt = ori_pt.unsqueeze(0).expand(batch_size, -1, -1, -1)
    return ori_pt

def get_norm_mesh(mesh: torch.Tensor, height: int, width: int) -> torch.Tensor:
    batch_size = mesh.size()[0]
    mesh_w = mesh[..., 0] * 2. / float(width) - 1.
    mesh_h = mesh[..., 1] * 2. / float(height) - 1.
    norm_mesh = torch.stack([mesh_w, mesh_h], 3)
    return norm_mesh.reshape([batch_size, -1, 2])

def data_aug(img1: torch.Tensor, img2: torch.Tensor) -> tuple:
    random_brightness = torch.randn(1).uniform_(0.7, 1.3).cuda()
    img1_aug = img1 * random_brightness
    random_brightness = torch.randn(1).uniform_(0.7, 1.3).cuda()
    img2_aug = img2 * random_brightness
    white = torch.ones([img1.size()[0], img1.size()[2], img1.size()[3]]).cuda()
    random_colors = torch.randn(3).uniform_(0.7, 1.3).cuda()
    color_image = torch.stack([white * random_colors[i] for i in range(3)])
    img1_aug = img1_aug * color_image
    random_colors = torch.randn(3).uniform_(0.7, 1.3).cuda()
    color_image = torch.stack([white * random_colors[i] for i in range(3)])
    img2_aug = img2_aug * color_image
    img1_aug = torch.clamp(img1_aug, -1, 1)
    img2_aug = torch.clamp(img2_aug, -1, 1)
    return img1_aug, img2_aug

def _get_src_dst_points(img_w: int, img_h: int, batch_size: int, h_motion: torch.Tensor) -> tuple:
    src_p = torch.tensor([[0., 0.], [img_w, 0.], [0., img_h], [img_w, img_h]])
    if torch.cuda.is_available():
        src_p = src_p.cuda()
    src_p = src_p.unsqueeze(0).expand(batch_size, -1, -1)
    dst_p = src_p + h_motion
    return src_p, dst_p

def _get_mask(input_tensor: torch.Tensor) -> torch.Tensor:
    mask = torch.ones_like(input_tensor)
    if torch.cuda.is_available():
        mask = mask.cuda()
    return mask

def _get_mesh_and_norm(batch_size: int, img_h: int, img_w: int, h: torch.Tensor, mesh_motion: torch.Tensor) -> tuple:
    rigid_mesh = get_rigid_mesh(batch_size, img_h, img_w)
    ini_mesh = h2mesh(h, rigid_mesh)
    mesh = ini_mesh + mesh_motion
    norm_rigid_mesh = get_norm_mesh(rigid_mesh, img_h, img_w)
    norm_mesh = get_norm_mesh(mesh, img_h, img_w)
    return rigid_mesh, mesh, norm_rigid_mesh, norm_mesh

def build_model(net: nn.Module, input1_tensor: torch.Tensor, input2_tensor: torch.Tensor, is_training: bool = True) -> dict:
    batch_size, _, img_h, img_w = input1_tensor.size()
    if is_training:
        aug_input1_tensor, aug_input2_tensor = data_aug(input1_tensor, input2_tensor)
        h_motion, mesh_motion = net(aug_input1_tensor, aug_input2_tensor)
    else:
        h_motion, mesh_motion = net(input1_tensor, input2_tensor)
    h_motion = h_motion.reshape(-1, 4, 2)
    mesh_motion = mesh_motion.reshape(-1, grid_h + 1, grid_w + 1, 2)
    src_p, dst_p = _get_src_dst_points(img_w, img_h, batch_size, h_motion)
    h_mat = torch_DLT.tensor_DLT(src_p, dst_p)
    m_tensor = torch.tensor([[img_w / 2.0, 0., img_w / 2.0], [0., img_h / 2.0, img_h / 2.0], [0., 0., 1.]])
    if torch.cuda.is_available():
        m_tensor = m_tensor.cuda()
    m_tile = m_tensor.unsqueeze(0).expand(batch_size, -1, -1)
    m_tensor_inv = torch.inverse(m_tensor)
    m_tile_inv = m_tensor_inv.unsqueeze(0).expand(batch_size, -1, -1)
    h_mat_final = torch.matmul(torch.matmul(m_tile_inv, h_mat), m_tile)
    mask = _get_mask(input2_tensor)
    output_h = torch_homo_transform.transformer(torch.cat((input2_tensor, mask), 1), h_mat_final, (img_h, img_w))
    h_inv_mat = torch.matmul(torch.matmul(m_tile_inv, torch.inverse(h_mat)), m_tile)
    output_h_inv = torch_homo_transform.transformer(torch.cat((input1_tensor, mask), 1), h_inv_mat, (img_h, img_w))
    rigid_mesh, mesh, norm_rigid_mesh, norm_mesh = _get_mesh_and_norm(batch_size, img_h, img_w, h_mat, mesh_motion)
    output_tps = torch_tps_transform.transformer(torch.cat((input2_tensor, mask), 1), norm_mesh, norm_rigid_mesh, (img_h, img_w))
    warp_mesh = output_tps[:, 0:3, ...]
    warp_mesh_mask = output_tps[:, 3:6, ...]
    overlap = torch_tps_transform.transformer(warp_mesh_mask, norm_rigid_mesh, norm_mesh, (img_h, img_w))
    overlap = overlap.permute(0, 2, 3, 1).unfold(1, int(img_h / grid_h), int(img_h / grid_h)).unfold(2, int(img_w / grid_w), int(img_w / grid_w))
    overlap = torch.mean(overlap.reshape(batch_size, grid_h, grid_w, -1), 3)
    overlap_one = torch.ones_like(overlap)
    overlap_zero = torch.zeros_like(overlap)
    overlap = torch.where(overlap < 0.9, overlap_one, overlap_zero)
    out_dict = {}
    out_dict.update(output_h = output_h, output_h_inv = output_h_inv, warp_mesh = warp_mesh, warp_mesh_mask = warp_mesh_mask, mesh1 = rigid_mesh, mesh2 = mesh, overlap = overlap)
    return out_dict

def build_new_ft_model(net: nn.Module, input1_tensor: torch.Tensor, input2_tensor: torch.Tensor) -> dict:
    batch_size, _, img_h, img_w = input1_tensor.size()
    h_motion, mesh_motion = net(input1_tensor, input2_tensor)
    h_motion = h_motion.reshape(-1, 4, 2)
    mesh_motion = mesh_motion.reshape(-1, grid_h + 1, grid_w + 1, 2)
    src_p, dst_p = _get_src_dst_points(img_w, img_h, batch_size, h_motion)
    h_mat = torch_DLT.tensor_DLT(src_p, dst_p)
    rigid_mesh, mesh, norm_rigid_mesh, norm_mesh = _get_mesh_and_norm(batch_size, img_h, img_w, h_mat, mesh_motion)
    mask = _get_mask(input2_tensor)
    output_tps = torch_tps_transform.transformer(torch.cat((input2_tensor, mask), 1), norm_mesh, norm_rigid_mesh, (img_h, img_w))
    warp_mesh = output_tps[:, 0:3, ...]
    warp_mesh_mask = output_tps[:, 3:6, ...]
    out_dict = {}
    out_dict.update(warp_mesh = warp_mesh, warp_mesh_mask = warp_mesh_mask, rigid_mesh = rigid_mesh, mesh = mesh)
    return out_dict

def get_stitched_result(input1_tensor: torch.Tensor, input2_tensor: torch.Tensor, rigid_mesh: torch.Tensor, mesh: torch.Tensor) -> dict:
    batch_size, _, img_h, img_w = input1_tensor.size()
    rigid_mesh = torch.stack([rigid_mesh[..., 0] * img_w / 512, rigid_mesh[..., 1] * img_h / 512], 3)
    mesh = torch.stack([mesh[..., 0] * img_w / 512, mesh[..., 1] * img_h / 512], 3)
    width_max = torch.max(mesh[..., 0])
    width_max = torch.maximum(torch.tensor(img_w).cuda(), width_max)
    width_min = torch.min(mesh[..., 0])
    width_min = torch.minimum(torch.tensor(0).cuda(), width_min)
    height_max = torch.max(mesh[..., 1])
    height_max = torch.maximum(torch.tensor(img_h).cuda(), height_max)
    height_min = torch.min(mesh[..., 1])
    height_min = torch.minimum(torch.tensor(0).cuda(), height_min)
    out_width = width_max - width_min
    out_height = height_max - height_min
    warp1 = torch.zeros([batch_size, 3, int(out_height), int(out_width)]).cuda()
    warp1[:, :, int(torch.abs(height_min)) : int(torch.abs(height_min)) + img_h, int(torch.abs(width_min)) : int(torch.abs(width_min)) + img_w] = (input1_tensor + 1) * 127.5
    mask1 = torch.zeros([batch_size, 3, int(out_height), int(out_width)]).cuda()
    mask1[:, :, int(torch.abs(height_min)) : int(torch.abs(height_min)) + img_h, int(torch.abs(width_min)) : int(torch.abs(width_min)) + img_w] = 255
    mask = _get_mask(input2_tensor)
    mesh_trans = torch.stack([mesh[..., 0] - width_min, mesh[..., 1] - height_min], 3)
    norm_rigid_mesh = get_norm_mesh(rigid_mesh, img_h, img_w)
    norm_mesh = get_norm_mesh(mesh_trans, out_height, out_width)
    stitch_tps_out = torch_tps_transform.transformer(torch.cat([input2_tensor + 1, mask], 1), norm_mesh, norm_rigid_mesh, (int(out_height), int(out_width)))
    warp2 = stitch_tps_out[:, 0:3, :, :] * 127.5
    mask2 = stitch_tps_out[:, 3:6, :, :] * 255
    stitched = warp1 * (warp1 / (warp1 + warp2 + 1e-6)) + warp2 * (warp2 / (warp1 + warp2 + 1e-6))
    
    # 修改合成方式：当mask1存在时完全使用warp1，否则使用warp2
    mask1_bool = (mask1 > 0).float()
    stitched = warp1 * mask1_bool + warp2 * (1 - mask1_bool)
    
    stitched_mesh = draw_mesh_on_warp(stitched[0].cpu().detach().numpy().transpose(1, 2, 0), mesh_trans[0].cpu().detach().numpy())
    out_dict = {}
    out_dict.update(warp1 = warp1, mask1 = mask1, warp2 = warp2, mask2 = mask2, stitched = stitched, stitched_mesh = stitched_mesh)
    return out_dict

# define and forward
class Network(nn.Module):

    def __init__(self):
        super(Network, self).__init__()

        self.regressNet1_part1 = nn.Sequential(
            nn.Conv2d(2, 64, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )

        self.regressNet1_part2 = nn.Sequential(
            nn.Linear(in_features=4096, out_features=4096, bias=True),
            nn.ReLU(inplace=True),

            nn.Linear(in_features=4096, out_features=1024, bias=True),
            nn.ReLU(inplace=True),

            nn.Linear(in_features=1024, out_features=8, bias=True)
        )

        self.regressNet2_part1 = nn.Sequential(
            nn.Conv2d(2, 64, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(256, 512, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )

        self.regressNet2_part2 = nn.Sequential(
            nn.Linear(in_features=8192, out_features=4096, bias=True),
            nn.ReLU(inplace=True),

            nn.Linear(in_features=4096, out_features=2048, bias=True),
            nn.ReLU(inplace=True),

            nn.Linear(in_features=2048, out_features=(grid_w + 1) * (grid_h + 1) * 2, bias=True)

        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

        ssl._create_default_https_context = ssl._create_unverified_context
        resnet50_model = models.resnet.resnet50(pretrained=True)

        if torch.cuda.is_available():
            resnet50_model = resnet50_model.cuda()
        self.feature_extractor_stage1, self.feature_extractor_stage2 = self.get_res50_feature_map(resnet50_model)

    def get_res50_feature_map(self, resnet50_model: nn.Module) -> tuple:
        layers_list = []
        layers_list.append(resnet50_model.conv1)
        layers_list.append(resnet50_model.bn1)
        layers_list.append(resnet50_model.relu)
        layers_list.append(resnet50_model.maxpool)
        layers_list.append(resnet50_model.layer1)
        layers_list.append(resnet50_model.layer2)
        feature_extractor_stage1 = nn.Sequential(*layers_list)
        feature_extractor_stage2 = nn.Sequential(resnet50_model.layer3)
        return feature_extractor_stage1, feature_extractor_stage2

    def forward(self, input1_tensor: torch.Tensor, input2_tensor: torch.Tensor) -> tuple:
        batch_size, _, img_h, img_w = input1_tensor.size()
        feature_1_64 = self.feature_extractor_stage1(input1_tensor)
        feature_1_32 = self.feature_extractor_stage2(feature_1_64)
        feature_2_64 = self.feature_extractor_stage1(input2_tensor)
        feature_2_32 = self.feature_extractor_stage2(feature_2_64)
        correlation_32 = self.ccl(feature_1_32, feature_2_32)
        temp_1 = self.regressNet1_part1(correlation_32)
        temp_1 = temp_1.view(temp_1.size()[0], -1)
        offset_1 = self.regressNet1_part2(temp_1)
        h_motion_1 = offset_1.reshape(-1, 4, 2)
        src_p = torch.tensor([[0., 0.], [img_w, 0.], [0., img_h], [img_w, img_h]])
        if torch.cuda.is_available():
            src_p = src_p.cuda()
        src_p = src_p.unsqueeze(0).expand(batch_size, -1, -1)
        dst_p = src_p + h_motion_1
        h_mat = torch_DLT.tensor_DLT(src_p, dst_p)
        m_tensor = torch.tensor([[img_w / 2.0, 0., img_w / 2.0], [0., img_h / 2.0, img_h / 2.0], [0., 0., 1.]])
        if torch.cuda.is_available():
            m_tensor = m_tensor.cuda()
        m_tile = m_tensor.unsqueeze(0).expand(batch_size, -1, -1)
        m_tensor_inv = torch.inverse(m_tensor)
        m_tile_inv = m_tensor_inv.unsqueeze(0).expand(batch_size, -1, -1)
        h_mat_final = torch.matmul(torch.matmul(m_tile_inv, h_mat), m_tile)
        warp_feature_2_64 = torch_homo_transform.transformer(feature_2_64, h_mat_final, (int(img_h / 8), int(img_w / 8)))
        correlation_64 = self.ccl(feature_1_64, warp_feature_2_64)
        temp_2 = self.regressNet2_part1(correlation_64)
        temp_2 = temp_2.view(temp_2.size()[0], -1)
        offset_2 = self.regressNet2_part2(temp_2)
        return offset_1, offset_2

    def extract_patches(self, x: torch.Tensor, kernel: int = 3, stride: int = 1) -> torch.Tensor:
        if kernel != 1:
            x = nn.ZeroPad2d(1)(x)
        x = x.permute(0, 2, 3, 1)
        all_patches = x.unfold(1, kernel, stride).unfold(2, kernel, stride)
        return all_patches

    def ccl(self, feature_1: torch.Tensor, feature_2: torch.Tensor) -> torch.Tensor:
        bs, c, h, w = feature_1.size()
        norm_feature_1 = f.normalize(feature_1, p=2, dim=1)
        norm_feature_2 = f.normalize(feature_2, p=2, dim=1)
        patches = self.extract_patches(norm_feature_2)
        if torch.cuda.is_available():
            patches = patches.cuda()
        matching_filters = patches.reshape((patches.size()[0], -1, patches.size()[3], patches.size()[4], patches.size()[5]))
        match_vol = []
        for i in range(bs):
            single_match = f.conv2d(norm_feature_1[i].unsqueeze(0), matching_filters[i], padding=1)
            match_vol.append(single_match)
        match_vol = torch.cat(match_vol, 0)
        softmax_scale = 10
        match_vol = f.softmax(match_vol * softmax_scale, 1)
        channel = match_vol.size()[1]
        h_one = torch.linspace(0, h - 1, h)
        one1w = torch.ones(1, w)
        if torch.cuda.is_available():
            h_one = h_one.cuda()
            one1w = one1w.cuda()
        h_one = torch.matmul(h_one.unsqueeze(1), one1w)
        h_one = h_one.unsqueeze(0).unsqueeze(0).expand(bs, channel, -1, -1)
        w_one = torch.linspace(0, w - 1, w)
        one_h1 = torch.ones(h, 1)
        if torch.cuda.is_available():
            w_one = w_one.cuda()
            one_h1 = one_h1.cuda()
        w_one = torch.matmul(one_h1, w_one.unsqueeze(0))
        w_one = w_one.unsqueeze(0).unsqueeze(0).expand(bs, channel, -1, -1)
        c_one = torch.linspace(0, channel - 1, channel)
        if torch.cuda.is_available():
            c_one = c_one.cuda()
        c_one = c_one.unsqueeze(0).unsqueeze(2).unsqueeze(3).expand(bs, -1, h, w)
        flow_h = match_vol * (c_one // w - h_one)
        flow_h = torch.sum(flow_h, dim=1, keepdim=True)
        flow_w = match_vol * (c_one % w - w_one)
        flow_w = torch.sum(flow_w, dim=1, keepdim=True)
        feature_flow = torch.cat([flow_w, flow_h], 1)
        return feature_flow
