import torch
import cv2
from functions import get_config, change_imread_image_to_tensor
from network import get_stitched_result, Network, build_new_ft_model
from torchvision import transforms
import os

def main() -> None:
    config = get_config()

    os.environ['DEVICE'] = config['device']

    net = Network()
    if config['device'] == 'cuda':
        net = net.cuda()

    net.load_state_dict(torch.load('model/new_model.pth', weights_only = True))

    image_roots = [os.path.join('images', image_root) for image_root in os.listdir('images/')]
    for image_root in image_roots:
        main_image_path = image_root + '/' + '4.jpg'
        secondary_image_path = image_root + '/' + '123.jpg'

        main_image = cv2.imread(main_image_path)
        secondary_image = cv2.imread(secondary_image_path)
        main_tensor_image = change_imread_image_to_tensor(main_image)
        secondary_tensor_image = change_imread_image_to_tensor(secondary_image)

        main_tensor_image = transforms.Resize((config['image_target_size'], config['image_target_size']))(main_tensor_image)
        secondary_tensor_image = transforms.Resize((config['image_target_size'], config['image_target_size']))(secondary_tensor_image)

        if config['device'] == 'cuda':
            main_tensor_image = main_tensor_image.cuda()
            secondary_tensor_image = secondary_tensor_image.cuda()

        net.eval()
        with torch.no_grad():
            batch_out = build_new_ft_model(net, main_tensor_image, secondary_tensor_image)
        warp_mesh = batch_out['warp_mesh']
        warp_mesh_mask = batch_out['warp_mesh_mask']
        rigid_mesh = batch_out['rigid_mesh']
        mesh = batch_out['mesh']

        with torch.no_grad():
            output = get_stitched_result(main_tensor_image, secondary_tensor_image, rigid_mesh, mesh)

        cv2.imwrite(image_root + '/' + "1234" + ".jpg", output['stitched'][0].cpu().detach().numpy().transpose(1, 2, 0))
        # cv2.imwrite(config['output_image_save_path'] + '/' + "iter_mesh.jpg", output['stitched_mesh'])
        # cv2.imwrite(config['output_image_save_path'] + '/' + 'warp1.jpg', output['warp1'][0].cpu().detach().numpy().transpose(1, 2, 0))
        # cv2.imwrite(config['output_image_save_path'] + '/' + 'warp2.jpg', output['warp2'][0].cpu().detach().numpy().transpose(1, 2, 0))
        # cv2.imwrite(config['output_image_save_path'] + '/' + 'mask1.jpg', output['mask1'][0].cpu().detach().numpy().transpose(1, 2, 0))
        # cv2.imwrite(config['output_image_save_path'] + '/' + 'mask2.jpg', output['mask2'][0].cpu().detach().numpy().transpose(1, 2, 0))


if __name__ == "__main__":

    main()