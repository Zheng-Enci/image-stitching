import torch
import numpy as np

def _repeat(x: torch.Tensor, n_repeats: int) -> torch.Tensor:
    rep = torch.ones([n_repeats]).unsqueeze(0)
    rep = rep.int()
    x = x.int()
    x = torch.matmul(x.reshape([-1, 1]), rep)
    return x.reshape([-1])

def _clamp_indices(x0: torch.Tensor, x1: torch.Tensor, y0: torch.Tensor, y1: torch.Tensor, max_x: int, max_y: int) -> tuple:
    zero = 0
    x0 = torch.clamp(x0, zero, max_x)
    x1 = torch.clamp(x1, zero, max_x)
    y0 = torch.clamp(y0, zero, max_y)
    y1 = torch.clamp(y1, zero, max_y)
    return x0, x1, y0, y1

def _gather(im_flat: torch.Tensor, idx: torch.Tensor, num: int, ch: int) -> torch.Tensor:
    idx = idx.unsqueeze(-1).long()
    idx = idx.expand(num, ch)
    return torch.gather(im_flat, 0, idx)

def _get_weights(x: torch.Tensor, y: torch.Tensor, x0_f: torch.Tensor, x1_f: torch.Tensor, y0_f: torch.Tensor, y1_f: torch.Tensor) -> tuple:
    wa = torch.unsqueeze((x1_f - x) * (y1_f - y), 1)
    wb = torch.unsqueeze((x1_f - x) * (y - y0_f), 1)
    wc = torch.unsqueeze((x - x0_f) * (y1_f - y), 1)
    wd = torch.unsqueeze((x - x0_f) * (y - y0_f), 1)
    return wa, wb, wc, wd

def transformer(u: torch.Tensor, src_pts: torch.Tensor, tgt_pts: torch.Tensor, out_size: tuple) -> torch.Tensor:
    def _interpolate(im: torch.Tensor, x: torch.Tensor, y: torch.Tensor, out_shape: tuple) -> torch.Tensor:
        num_batch, num_channels, height, width = im.size()
        out_height, out_width = out_shape[0], out_shape[1]
        x = (x + 1.0) * width / 2.0
        y = (y + 1.0) * height / 2.0
        x0 = torch.floor(x).int()
        x1 = x0 + 1
        y0 = torch.floor(y).int()
        y1 = y0 + 1
        x0, x1, y0, y1 = _clamp_indices(x0, x1, y0, y1, width - 1, height - 1)
        dim2 = torch.from_numpy(np.array(width))
        base = _repeat(torch.arange(0, num_batch) * (width * height), out_height * out_width)
        if torch.cuda.is_available():
            dim2 = dim2.cuda()
            y0 = y0.cuda()
            y1 = y1.cuda()
            x0 = x0.cuda()
            x1 = x1.cuda()
            base = base.cuda()
        base_y0 = base + y0 * dim2
        base_y1 = base + y1 * dim2
        idx_a = base_y0 + x0
        idx_b = base_y1 + x0
        idx_c = base_y0 + x1
        idx_d = base_y1 + x1
        im = im.permute(0, 2, 3, 1)
        im_flat = im.reshape([-1, num_channels]).float()
        num = out_height * out_width * num_batch
        ia = _gather(im_flat, idx_a, num, num_channels)
        ib = _gather(im_flat, idx_b, num, num_channels)
        ic = _gather(im_flat, idx_c, num, num_channels)
        id_val = _gather(im_flat, idx_d, num, num_channels)
        x0_f = x0.float()
        x1_f = x1.float()
        y0_f = y0.float()
        y1_f = y1.float()
        wa, wb, wc, wd = _get_weights(x, y, x0_f, x1_f, y0_f, y1_f)
        output = wa * ia + wb * ib + wc * ic + wd * id_val
        return output

    def _meshgrid(height: int, width: int, src: torch.Tensor) -> torch.Tensor:
        x_t = torch.matmul(torch.ones([height, 1]), torch.unsqueeze(torch.linspace(-1.0, 1.0, width), 0))
        y_t = torch.matmul(torch.unsqueeze(torch.linspace(-1.0, 1.0, height), 1), torch.ones([1, width]))
        if torch.cuda.is_available():
            x_t = x_t.cuda()
            y_t = y_t.cuda()
        x_t_flat = x_t.reshape([1, 1, -1])
        y_t_flat = y_t.reshape([1, 1, -1])
        num_batch = src.size()[0]
        px = torch.unsqueeze(src[:, :, 0], 2)
        py = torch.unsqueeze(src[:, :, 1], 2)
        if torch.cuda.is_available():
            px = px.cuda()
            py = py.cuda()
        d2 = torch.square(x_t_flat - px) + torch.square(y_t_flat - py)
        r = d2 * torch.log(d2 + 1e-6)
        x_t_flat_g = x_t_flat.expand(num_batch, -1, -1)
        y_t_flat_g = y_t_flat.expand(num_batch, -1, -1)
        ones = torch.ones_like(x_t_flat_g)
        if torch.cuda.is_available():
            ones = ones.cuda()
        grid = torch.cat((ones, x_t_flat_g, y_t_flat_g, r), 1)
        return grid

    def _transform(mat_tps: torch.Tensor, src: torch.Tensor, input_dim: torch.Tensor, out_shape: tuple) -> torch.Tensor:
        num_batch, num_channels, height, width = input_dim.size()
        out_height, out_width = out_shape[0], out_shape[1]
        grid = _meshgrid(out_height, out_width, src)
        t_g = torch.matmul(mat_tps, grid)
        x_s = t_g[:, 0, :]
        y_s = t_g[:, 1, :]
        x_s_flat = x_s.reshape([-1])
        y_s_flat = y_s.reshape([-1])
        input_transformed = _interpolate(input_dim, x_s_flat, y_s_flat, out_shape)
        output = input_transformed.reshape([num_batch, out_height, out_width, num_channels])
        output = output.permute(0, 3, 1, 2)
        return output

    def _solve_system(src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        num_batch = src.size()[0]
        num_point = src.size()[1]
        ones = torch.ones(num_batch, num_point, 1).float()
        if torch.cuda.is_available():
            ones = ones.cuda()
        p = torch.cat([ones, src], 2)
        p_1 = p.reshape([num_batch, -1, 1, 3])
        p_2 = p.reshape([num_batch, 1, -1, 3])
        d2 = torch.sum(torch.square(p_1 - p_2), 3)
        r = d2 * torch.log(d2 + 1e-6)
        zeros = torch.zeros(num_batch, 3, 3).float()
        if torch.cuda.is_available():
            zeros = zeros.cuda()
        w_0 = torch.cat((p, r), 2)
        w_1 = torch.cat((zeros, p.permute(0, 2, 1)), 2)
        w = torch.cat((w_0, w_1), 1)
        w_inv = torch.inverse(w.type(torch.float64))
        zeros2 = torch.zeros(num_batch, 3, 2)
        if torch.cuda.is_available():
            zeros2 = zeros2.cuda()
        tp = torch.cat((tgt, zeros2), 1)
        mat_tps = torch.matmul(w_inv, tp.type(torch.float64))
        mat_tps = mat_tps.permute(0, 2, 1)
        return mat_tps.type(torch.float32)

    result = _transform(_solve_system(src_pts, tgt_pts), src_pts, u, out_size)
    return result