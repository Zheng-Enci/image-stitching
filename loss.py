import torch
import torch.nn.functional as f

grid_h = 12
grid_w = 12


def l_num_loss(img1: torch.Tensor, img2: torch.Tensor, l_num: int = 1) -> torch.Tensor:
    return torch.mean(torch.abs((img1 - img2)**l_num))


def _tps_lp(input1: torch.Tensor, warp_mesh: torch.Tensor, warp_mesh_mask: torch.Tensor) -> torch.Tensor:
    batch_size, _, img_h, img_w = input1.size()
    delta = (torch.sum(warp_mesh, [2,3]) - torch.sum(input1*warp_mesh_mask, [2,3])) / torch.sum(warp_mesh_mask, [2,3])
    input1_new_balance = input1 + delta.unsqueeze(2).unsqueeze(3).expand(-1, -1, img_h, img_w)
    lp_loss_2 = l_num_loss(input1_new_balance*warp_mesh_mask, warp_mesh, 1)
    return lp_loss_2


def cal_lp_loss(input1: torch.Tensor, input2: torch.Tensor, output_h: torch.Tensor, output_h_inv: torch.Tensor, warp_mesh: torch.Tensor, warp_mesh_mask: torch.Tensor) -> torch.Tensor:
    batch_size, _, img_h, img_w = input1.size()

    # part one: sym homo loss with color balance
    delta1 = ( torch.sum(output_h[:,0:3,:,:], [2,3])  -   torch.sum(input1*output_h[:,3:6,:,:], [2,3]) ) /  torch.sum(output_h[:,3:6,:,:], [2,3])
    input1_balance = input1 + delta1.unsqueeze(2).unsqueeze(3).expand(-1, -1, img_h, img_w)

    delta2 = ( torch.sum(output_h_inv[:,0:3,:,:], [2,3])  -   torch.sum(input2*output_h_inv[:,3:6,:,:], [2,3]) ) /  torch.sum(output_h_inv[:,3:6,:,:], [2,3])
    input2_balance = input2 + delta2.unsqueeze(2).unsqueeze(3).expand(-1, -1, img_h, img_w)

    lp_loss_1 = l_num_loss(input1_balance*output_h[:,3:6,:,:], output_h[:,0:3,:,:], 1) + l_num_loss(input2_balance*output_h_inv[:,3:6,:,:], output_h_inv[:,0:3,:,:], 1)

    # part two: tps loss with color balance
    lp_loss_2 = _tps_lp(input1, warp_mesh, warp_mesh_mask)

    lp_loss = 3. * lp_loss_1 + 1. * lp_loss_2

    return lp_loss

def cal_lp_loss2(input1: torch.Tensor, warp_mesh: torch.Tensor, warp_mesh_mask: torch.Tensor) -> torch.Tensor:
    lp_loss_2 = _tps_lp(input1, warp_mesh, warp_mesh_mask)
    lp_loss =  1. * lp_loss_2
    return lp_loss

def inter_grid_loss(overlap: torch.Tensor, mesh: torch.Tensor) -> torch.Tensor:

    ##############################
    # compute horizontal edges
    w_edges = mesh[:,:,0:grid_w,:] - mesh[:,:,1:grid_w+1,:]
    # compute angles of two successive horizontal edges
    cos_w = torch.sum(w_edges[:,:,0:grid_w-1,:] * w_edges[:,:,1:grid_w,:],3) / (torch.sqrt(torch.sum(w_edges[:,:,0:grid_w-1,:]*w_edges[:,:,0:grid_w-1,:],3))*torch.sqrt(torch.sum(w_edges[:,:,1:grid_w,:]*w_edges[:,:,1:grid_w,:],3)))
    # horizontal angle-preserving error for two successive horizontal edges
    delta_w_angle = 1 - cos_w
    # horizontal angle-preserving error for two successive horizontal grids
    delta_w_angle = delta_w_angle[:,0:grid_h,:] + delta_w_angle[:,1:grid_h+1,:]
    ##############################

    ##############################
    # compute vertical edges
    h_edges = mesh[:,0:grid_h,:,:] - mesh[:,1:grid_h+1,:,:]
    # compute angles of two successive vertical edges
    cos_h = torch.sum(h_edges[:,0:grid_h-1,:,:] * h_edges[:,1:grid_h,:,:],3) / (torch.sqrt(torch.sum(h_edges[:,0:grid_h-1,:,:]*h_edges[:,0:grid_h-1,:,:],3))*torch.sqrt(torch.sum(h_edges[:,1:grid_h,:,:]*h_edges[:,1:grid_h,:,:],3)))
    # vertical angle-preserving error for two successive vertical edges
    delta_h_angle = 1 - cos_h
    # vertical angle-preserving error for two successive vertical grids
    delta_h_angle = delta_h_angle[:,:,0:grid_w] + delta_h_angle[:,:,1:grid_w+1]
    ##############################

    # on overlapping regions
    depth_diff_w = (1-torch.abs(overlap[:,:,0:grid_w-1] - overlap[:,:,1:grid_w])) * overlap[:,:,0:grid_w-1]
    error_w = depth_diff_w * delta_w_angle
    # on overlapping regions
    depth_diff_h = (1-torch.abs(overlap[:,0:grid_h-1,:] - overlap[:,1:grid_h,:])) * overlap[:,0:grid_h-1,:]
    error_h = depth_diff_h * delta_h_angle

    return torch.mean(error_w) + torch.mean(error_h)



# intra-grid constraint
def intra_grid_loss(pts: torch.Tensor) -> torch.Tensor:

    max_w = 512/grid_w * 2
    max_h = 512/grid_h * 2

    delta_x = pts[:,:,1:grid_w+1,0] - pts[:,:,0:grid_w,0]
    delta_y = pts[:,1:grid_h+1,:,1] - pts[:,0:grid_h,:,1]

    loss_x = f.relu(delta_x - max_w)
    loss_y = f.relu(delta_y - max_h)
    loss = torch.mean(loss_x) + torch.mean(loss_y)


    return loss



