import torch
import torch.optim as optim
import cv2
from functions import get_config, change_imread_image_to_tensor
from network import get_stitched_result, Network, build_new_ft_model
from loss import cal_lp_loss2
from torchvision import transforms
import os

def main() -> None:
    config = get_config()

    os.environ['DEVICE'] = config['device']

    net = Network()
    if config['device'] == 'cuda':
        net = net.cuda()

    optimizer = optim.Adam(net.parameters(), lr =  config['lr'])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = config['scheduler_T_max'])
    net.load_state_dict(torch.load(config['pretrained_model_path'], weights_only = True)['model'])

    main_image = cv2.imread(config['main_image_path'])
    secondary_image = cv2.imread(config['secondary_image_path'])
    main_tensor_image = change_imread_image_to_tensor(main_image)
    secondary_tensor_image = change_imread_image_to_tensor(secondary_image)

    main_tensor_image = transforms.Resize((config['image_target_size'], config['image_target_size']))(main_tensor_image)
    secondary_tensor_image = transforms.Resize((config['image_target_size'], config['image_target_size']))(secondary_tensor_image)

    if config['device'] == 'cuda':
        main_tensor_image = main_tensor_image.cuda()
        secondary_tensor_image = secondary_tensor_image.cuda()

    min_loss = float('inf')
    loss_not_down_epochs = 0

    epoch = 0
    while True:
        net.train()

        optimizer.zero_grad()

        batch_out = build_new_ft_model(net, main_tensor_image, secondary_tensor_image)
        warp_mesh = batch_out['warp_mesh']
        warp_mesh_mask = batch_out['warp_mesh_mask']
        rigid_mesh = batch_out['rigid_mesh']
        mesh = batch_out['mesh']

        total_loss = cal_lp_loss2(main_tensor_image, warp_mesh, warp_mesh_mask)
        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm = 3, norm_type = 2)
        optimizer.step()

        if total_loss < min_loss:
            min_loss = total_loss
            loss_not_down_epochs = 0

            with torch.no_grad():
                output = get_stitched_result(main_tensor_image, secondary_tensor_image, rigid_mesh, mesh)

            cv2.imwrite(config['output_image_save_path'] + '/' + "iter" + ".jpg", output['stitched'][0].cpu().detach().numpy().transpose(1, 2, 0))
            torch.save(net.state_dict(), config['new_model_weight_save_path'])
            # cv2.imwrite(config['output_image_save_path'] + '/' + "iter_mesh.jpg", output['stitched_mesh'])
            # cv2.imwrite(config['output_image_save_path'] + '/' + 'warp1.jpg', output['warp1'][0].cpu().detach().numpy().transpose(1, 2, 0))
            # cv2.imwrite(config['output_image_save_path'] + '/' + 'warp2.jpg', output['warp2'][0].cpu().detach().numpy().transpose(1, 2, 0))
            # cv2.imwrite(config['output_image_save_path'] + '/' + 'mask1.jpg', output['mask1'][0].cpu().detach().numpy().transpose(1, 2, 0))
            # cv2.imwrite(config['output_image_save_path'] + '/' + 'mask2.jpg', output['mask2'][0].cpu().detach().numpy().transpose(1, 2, 0))

        elif loss_not_down_epochs > config['early_stop_epochs']:
            break

        loss_not_down_epochs += 1
        epoch += 1
        scheduler.step()
        print('Total Loss: {:.6f}'.format(total_loss.item()), 'Min Loss: {:.6f}'.format(min_loss))



if __name__ == "__main__":

    main()