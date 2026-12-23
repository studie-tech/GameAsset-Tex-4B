"""GameAsset-Tex-4B Multi-GPU DDP 1536px CC0 Foreground FLUX.2 VAE Decoder Trainer (L2 + L1 + Border + Edge + LPIPS)."""
import argparse, datetime, json, math, os, random, shutil, sys, time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import Compose, Normalize, ToTensor
from einops import rearrange
import lpips

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

LOCAL_ROOT = Path(os.environ.get('GAMEASSET_ROOT', '.'))
os.environ.setdefault('AE_MODEL_PATH', str(LOCAL_ROOT / 'models/flux2-vae.safetensors'))

from ultratex.backbones.flux2.util import load_ae
from ultratex.data.dataset import TEXVERSE_V2_EXCLUDED_IDS


class AlbedoTileDatasetV2(Dataset):
    def __init__(self, manifest_path: Path, resolution: int = 1536, kernel_pad: int = 2):
        data = json.loads(Path(manifest_path).read_text())
        self.items = [d for d in data if d.get('id') not in TEXVERSE_V2_EXCLUDED_IDS]
        self.res = int(resolution)
        self.kernel_pad = int(kernel_pad)
        self.transform = Compose([ToTensor(), Normalize([0.5], [0.5])])

    def __len__(self):
        return len(self.items) * 6

    def __getitem__(self, idx):
        n = len(self.items)
        for attempt in range(8):
            try:
                obj_idx = ((idx // 6) + attempt * 13) % n
                view_idx = (idx + attempt) % 6
                idir = self.items[obj_idx]['image_dir']
                p = os.path.join(idir, 'albedo', f'{view_idx:03d}.webp')
                img = Image.open(p).convert('RGBA')
                w_small = self.res // 16
                img_s = img.resize((w_small, w_small), Image.Resampling.BILINEAR)
                m_s = (np.array(img_s.split()[3]) > 0).astype(np.uint8)
                m_s = cv2.dilate(m_s, np.ones((self.kernel_pad, self.kernel_pad), np.uint8), iterations=1)
                if not m_s.any():
                    continue
                img_b = img.resize((self.res, self.res), Image.Resampling.BILINEAR)
                m_f = (np.array(img_b.split()[3]) > 0).astype(np.uint8)
                if m_f.sum() < 1024:
                    continue
                eroded = cv2.erode(m_f, np.ones((11, 11), np.uint8), iterations=1)
                border = (m_f > 0) & (eroded == 0)
                bg = Image.new('RGB', (self.res, self.res), (255, 255, 255))
                bg.paste(img_b, mask=img_b.split()[3])
                return (
                    self.transform(bg),
                    torch.from_numpy(m_s).bool(),
                    torch.from_numpy(m_f).bool(),
                    torch.from_numpy(border).bool(),
                )
            except Exception:
                continue
        raise RuntimeError(f"Failed loading tile at idx={idx}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--resolution', type=int, default=1536)
    ap.add_argument('--max-steps', type=int, default=3000)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--grad-accum', type=int, default=1)
    ap.add_argument('--num-workers', type=int, default=12)
    ap.add_argument('--lr', type=float, default=3e-5)
    ap.add_argument('--min-lr', type=float, default=3e-6)
    ap.add_argument('--warmup-steps', type=int, default=100)
    ap.add_argument('--lpips-weight', type=float, default=0.08)
    ap.add_argument('--edge-weight', type=float, default=0.15)
    ap.add_argument('--data-dir', default='./texverse')
    ap.add_argument('--models-dir', default='./models')
    ap.add_argument('--out', default='./models/gameasset_tex_4b_decoder.pt')
    args = ap.parse_args()

    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    rank = int(os.environ.get('RANK', '0'))
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    is_main = (rank == 0)

    torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{local_rank}')
    if world_size > 1:
        dist.init_process_group(backend='nccl', timeout=datetime.timedelta(minutes=30))

    random.seed(2026 + rank * 997)
    np.random.seed(2026 + rank * 997)
    torch.manual_seed(2026 + rank * 997)

    os.environ['AE_MODEL_PATH'] = str(Path(args.models_dir) / 'flux2-vae.safetensors')
    vae = load_ae('flux.2-klein-base-4b', device=device)
    vae.requires_grad_(False)
    vae.encoder.to(torch.bfloat16).eval()
    vae.bn.to(torch.float32).eval()
    vae.decoder.to(torch.float32).requires_grad_(True).train()

    dec_ddp = DDP(vae.decoder, device_ids=[local_rank], broadcast_buffers=False) if world_size > 1 else vae.decoder
    dec_raw = dec_ddp.module if world_size > 1 else dec_ddp

    lpips_fn = lpips.LPIPS(net='vgg').to(device).eval()
    lpips_fn.requires_grad_(False)

    tfm = Compose([ToTensor(), Normalize([0.5], [0.5])])
    black = tfm(Image.new('RGB', (args.resolution, args.resolution), (0, 0, 0))).unsqueeze(0).to(device, torch.bfloat16)
    with torch.no_grad():
        bg_lat = vae.encode(black).to(torch.bfloat16)

    opt = torch.optim.AdamW(dec_raw.parameters(), lr=args.lr, weight_decay=0.0, fused=True)
    ds = AlbedoTileDatasetV2(Path(args.data_dir) / 'train.json', resolution=args.resolution)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, persistent_workers=True, prefetch_factor=3, drop_last=True)
    it = iter(loader)
    if is_main:
        print(f"[decoder_v2] world={world_size} | res={args.resolution} | objs={len(ds)//6} | steps={args.max_steps} | global_tiles/step={world_size*args.batch_size*args.grad_accum}", flush=True)

    t0 = time.monotonic()
    losses = []
    for step in range(1, args.max_steps + 1):
        if step <= args.warmup_steps:
            lr = args.lr * (step / max(1, args.warmup_steps))
        else:
            prog = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
            lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg['lr'] = lr

        opt.zero_grad(set_to_none=True)
        sloss = 0.0
        for mi in range(args.grad_accum):
            try:
                img, m_s, m_f, border = next(it)
            except StopIteration:
                it = iter(loader)
                img, m_s, m_f, border = next(it)
            img = img.to(device, torch.bfloat16, non_blocking=True)
            m_s = m_s.to(device, non_blocking=True)[:, None]
            m_f = m_f.to(device, non_blocking=True)
            border = border.to(device, non_blocking=True)
            with torch.no_grad():
                z = vae.encode(img).to(torch.bfloat16)
                z_mix = torch.where(m_s, z, bg_lat)

            sync_ctx = (dec_ddp.no_sync() if (world_size > 1 and mi < args.grad_accum - 1) else torch.enable_grad())
            with sync_ctx:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    z_dec = vae.inv_normalize(z_mix)
                    z_dec = rearrange(z_dec, '... (c pi pj) i j -> ... c (i pi) (j pj)', pi=vae.ps[0], pj=vae.ps[1])
                    pred = dec_ddp(z_dec)

                p_fg = pred.permute(0, 2, 3, 1)[m_f].float()
                t_fg = img.permute(0, 2, 3, 1)[m_f].float()
                loss_fg = F.mse_loss(p_fg, t_fg) + 0.25 * F.l1_loss(p_fg, t_fg)

                if border.any():
                    p_bd = pred.permute(0, 2, 3, 1)[border].float()
                    t_bd = img.permute(0, 2, 3, 1)[border].float()
                    loss_bd = 0.5 * (F.mse_loss(p_bd, t_bd) + 0.25 * F.l1_loss(p_bd, t_bd))
                else:
                    loss_bd = 0.0

                # Foreground spatial edge loss
                loss_edge = 0.0
                if args.edge_weight > 0:
                    pf = pred.float()
                    tf = img.float()
                    vx = (m_f[:, :, 1:] & m_f[:, :, :-1]).unsqueeze(1).expand(-1, 3, -1, -1)
                    vy = (m_f[:, 1:, :] & m_f[:, :-1, :]).unsqueeze(1).expand(-1, 3, -1, -1)
                    if vx.any() and vy.any():
                        ex = F.l1_loss((pf[:, :, :, 1:] - pf[:, :, :, :-1])[vx], (tf[:, :, :, 1:] - tf[:, :, :, :-1])[vx])
                        ey = F.l1_loss((pf[:, :, 1:, :] - pf[:, :, :-1, :])[vy], (tf[:, :, 1:, :] - tf[:, :, :-1, :])[vy])
                        loss_edge = args.edge_weight * 0.5 * (ex + ey)

                # Foreground-masked 512x512 LPIPS crops around each item's foreground center
                loss_lp = 0.0
                if args.lpips_weight > 0:
                    pcs, tcs = [], []
                    crop = 512
                    for bi in range(img.shape[0]):
                        nz = m_f[bi].nonzero(as_tuple=False)
                        if nz.numel() > 0:
                            cy = int(nz[:, 0].float().mean().item())
                            cx = int(nz[:, 1].float().mean().item())
                            y0 = max(0, min(args.resolution - crop, cy - crop // 2))
                            x0 = max(0, min(args.resolution - crop, cx - crop // 2))
                            mc = m_f[bi:bi + 1, None, y0:y0 + crop, x0:x0 + crop]
                            p_sl = pred[bi:bi + 1, :, y0:y0 + crop, x0:x0 + crop].float()
                            t_sl = img[bi:bi + 1, :, y0:y0 + crop, x0:x0 + crop].float()
                            pcs.append(torch.where(mc, p_sl, torch.ones_like(p_sl)))
                            tcs.append(torch.where(mc, t_sl, torch.ones_like(t_sl)))
                    if pcs:
                        loss_lp = args.lpips_weight * lpips_fn(torch.cat(pcs, dim=0).clamp(-1, 1), torch.cat(tcs, dim=0).clamp(-1, 1)).mean()

                loss = (loss_fg + loss_bd + loss_edge + loss_lp) / args.grad_accum
                loss.backward()
                sloss += float(loss.detach().item())

        torch.nn.utils.clip_grad_norm_(dec_raw.parameters(), 1.0)
        opt.step()
        losses.append(sloss)

        if is_main and (step % 50 == 0 or step == 1):
            dt = time.monotonic() - t0
            print(f"[decoder_v2] step={step}/{args.max_steps} | loss={sum(losses)/len(losses):.6f} | lr={lr:.2e} | {dt/len(losses):.2f}s/step | vram={torch.cuda.max_memory_allocated()/1e9:.1f}G", flush=True)
            losses.clear()
            t0 = time.monotonic()

        if is_main and (step % 500 == 0 or step == args.max_steps):
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            sd = {k: v.detach().to(torch.bfloat16).cpu() for k, v in dec_raw.state_dict().items()}
            tmp = out_p.with_suffix('.pt.tmp')
            torch.save(sd, str(tmp))
            tmp.replace(out_p)
            print(f"[decoder_v2] saved {out_p} ({len(sd)} bf16 tensors, step={step})", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
