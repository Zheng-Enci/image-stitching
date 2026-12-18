import torch
import numpy

def transformer(
        u: torch.Tensor, theta: torch.Tensor, out_size: tuple
) -> torch.Tensor:

    def _repeat(x: torch.Tensor, n_repeats: int) -> torch.Tensor:
        rep = torch.ones([n_repeats]).unsqueeze(0)
        rep = rep.int()
        x = x.int()
        x = torch.matmul(x.reshape([-1, 1]), rep)
        return x.reshape([-1])

    def _gather_channel(im_flat: torch.Tensor, idx: torch.Tensor, num: int, ch: int) -> torch.Tensor:
        idx = idx.unsqueeze(-1).long()
        idx = idx.expand(num, ch)
        return torch.gather(im_flat, 0, idx)

    def _gather_multi_channel(im_flat: torch.Tensor, idx_list: list, num: int, ch: int) -> list:
        return [_gather_channel(im_flat, idx, num, ch) for idx in idx_list]

    def _weighted_sum(
            wa: torch.Tensor, ia: torch.Tensor, wb: torch.Tensor,
            ib: torch.Tensor, wc: torch.Tensor, ic: torch.Tensor, wd: torch.Tensor, id_val: torch.Tensor
    ) -> torch.Tensor:
        return wa * ia + wb * ib + wc * ic + wd * id_val

    def _clamp_indices(
            x0: torch.Tensor, x1: torch.Tensor, y0: torch.Tensor,
            y1: torch.Tensor, max_x: int, max_y: int
    ) -> tuple:
        zero = 0
        x0 = torch.clamp(x0, zero, max_x)
        x1 = torch.clamp(x1, zero, max_x)
        y0 = torch.clamp(y0, zero, max_y)
        y1 = torch.clamp(y1, zero, max_y)
        return x0, x1, y0, y1

    def calculate_base_y(base: torch.Tensor, y_int: torch.Tensor, dim2_val: torch.Tensor) -> torch.Tensor:
        return base + y_int * dim2_val

    def _calculate_indices(base_y0: torch.Tensor, base_y1: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor) -> tuple:
        idx_a = base_y0 + x0
        idx_b = base_y1 + x0
        idx_c = base_y0 + x1
        idx_d = base_y1 + x1
        return idx_a, idx_b, idx_c, idx_d

    def calculate_indices_and_flatten(
            im: torch.Tensor, base_y0: torch.Tensor, base_y1: torch.Tensor,
            x0: torch.Tensor, x1: torch.Tensor, num_channels: int
    ) -> tuple:
        idx_a, idx_b, idx_c, idx_d = _calculate_indices(base_y0, base_y1, x0, x1)
        im = im.permute(0, 2, 3, 1)
        im_flat = im.reshape([-1, num_channels]).float()
        return idx_a, idx_b, idx_c, idx_d, im_flat

    def _prepare_interpolation_params(x: torch.Tensor, y: torch.Tensor, width: int, height: int) -> tuple:
        max_y = height - 1
        max_x = width - 1
        x = (x + 1.0) * width / 2.0
        y = (y + 1.0) * height / 2.0
        x0 = torch.floor(x).int()
        x1 = x0 + 1
        y0 = torch.floor(y).int()
        y1 = y0 + 1
        x0, x1, y0, y1 = _clamp_indices(x0, x1, y0, y1, max_x, max_y)
        x0_f = x0.float()
        x1_f = x1.float()
        y0_f = y0.float()
        y1_f = y1.float()
        wa = torch.unsqueeze((x1_f - x) * (y1_f - y), 1)
        wb = torch.unsqueeze((x1_f - x) * (y - y0_f), 1)
        wc = torch.unsqueeze((x - x0_f) * (y1_f - y), 1)
        wd = torch.unsqueeze((x - x0_f) * (y - y0_f), 1)
        return x0_f, x1_f, y0_f, y1_f, x0, x1, y0, y1, wa, wb, wc, wd

    def _interpolate(im: torch.Tensor, x: torch.Tensor, y: torch.Tensor, out_shape: tuple) -> torch.Tensor:
        num_batch, num_channels, height, width = im.size()
        out_height, out_width = out_shape[0], out_shape[1]
        x0_f, x1_f, y0_f, y1_f, x0, x1, y0_int, y1_int, wa, wb, wc, wd = _prepare_interpolation_params(x, y, width, height)
        dim2_val = torch.from_numpy(numpy.array(width))
        base = _repeat(torch.arange(0, num_batch) * (width * height), out_height * out_width)
        if torch.cuda.is_available():
            dim2_val = dim2_val.cuda()
            y0_int = y0_int.cuda()
            y1_int = y1_int.cuda()
            x0 = x0.cuda()
            x1 = x1.cuda()
            base = base.cuda()
        base_y0 = calculate_base_y(base, y0_int, dim2_val)
        base_y1 = calculate_base_y(base, y1_int, dim2_val)
        idx_a, idx_b, idx_c, idx_d, im_flat = calculate_indices_and_flatten(im, base_y0, base_y1, x0, x1, num_channels)
        ia, ib, ic, id_val = _gather_multi_channel(
            im_flat, [idx_a, idx_b, idx_c, idx_d],
            out_height * out_width * num_batch, num_channels
        )
        output = _weighted_sum(wa, ia, wb, ib, wc, ic, wd, id_val)
        return output

    def _meshgrid(height: int, width: int) -> torch.Tensor:
        x_t = torch.matmul(torch.ones([height, 1]),
                               torch.transpose(torch.unsqueeze(torch.linspace(-1.0, 1.0, width), 1), 1, 0))
        y_t = torch.matmul(torch.unsqueeze(torch.linspace(-1.0, 1.0, height), 1),
                               torch.ones([1, width]))
        x_t_flat = x_t.reshape((1, -1)).float()
        y_t_flat = y_t.reshape((1, -1)).float()
        ones_val = torch.ones_like(x_t_flat)
        grid = torch.cat([x_t_flat, y_t_flat, ones_val], 0)
        if torch.cuda.is_available():
            grid = grid.cuda()
        return grid

    def _transform(theta_inner: torch.Tensor, input_dim: torch.Tensor, out_shape: tuple) -> torch.Tensor:
        num_batch, num_channels, height, width = input_dim.size()
        theta_inner = theta_inner.reshape([-1, 3, 3]).float()
        out_height, out_width = out_shape[0], out_shape[1]
        grid = _meshgrid(out_height, out_width)
        grid = grid.unsqueeze(0).reshape([1, -1])
        shape = grid.size()
        grid = grid.expand(num_batch, shape[1])
        grid = grid.reshape([num_batch, 3, -1])
        t_g = torch.matmul(theta_inner, grid)
        x_s = t_g[:, 0, :]
        y_s = t_g[:, 1, :]
        t_s = t_g[:, 2, :]
        t_s_flat = t_s.reshape([-1])
        small = 1e-7
        t_s_flat = t_s_flat + 1e-6 * (1.0 - torch.ge(torch.abs(t_s_flat), small).float())
        x_s_flat = x_s.reshape([-1]) / t_s_flat
        y_s_flat = y_s.reshape([-1]) / t_s_flat
        input_transformed = _interpolate(input_dim, x_s_flat, y_s_flat, out_shape)
        output = input_transformed.reshape([num_batch, out_height, out_width, num_channels])
        output = output.permute(0, 3, 1, 2)
        return output

    return _transform(theta, u, out_size)

