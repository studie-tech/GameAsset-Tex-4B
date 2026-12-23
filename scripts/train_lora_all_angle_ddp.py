"""GameAsset-Tex-4B Multi-GPU DDP All-Angle Dense LoRA Trainer (Apache-2.0 FLUX.2-klein-base-4B on CC0 TexVerse).

Features:
1. Multi-GPU DDP (torchrun) with fg_frac length-paired sampling for balanced GPU load.
2. Rank-256 LoRA across all 80 double+single block linears (369.6M trainable params,
   drop-in compatible with the FP8 split cache and ComfyUI LoRA loader).
3. Full dense cuDNN FlashAttention at both 1024px and 1536px (with optional grad ckpt),
   avoiding sparse-attention starvation of top/bottom/side/back views during training.
4. Per-view foreground-normalized all-angle weighted loss:
   front=0.70, left=1.30, back=1.40, right=1.30, top=1.60, bottom=1.10.
5. 2D spatial-gradient edge-sharpening loss on predicted clean latent x1_hat (t < 0.70).
6. Unimodal inference-matched noise schedule (mu=0.75), configurable front-view conditioning,
   optional richness-weighted sampling, and resumable checkpointing.
"""
import argparse, datetime, json, math, os, random, shutil, signal, sys, time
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
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.enable_cudnn_sdp(True)
torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(False)

LOCAL_ROOT = Path(os.environ.get('GAMEASSET_ROOT', '.'))
os.environ.setdefault('KLEIN_4B_BASE_MODEL_PATH', str(LOCAL_ROOT / 'models/flux-2-klein-base-4b.safetensors'))
os.environ.setdefault('AE_MODEL_PATH', str(LOCAL_ROOT / 'models/ae.safetensors'))

from ultratex.backbones.flux2.model import configure_sparse_attention
from ultratex.backbones.flux2.sampling import batched_prc_img
from ultratex.backbones.flux2.util import load_ae, load_flow_model
from ultratex.data.dataset import TEXVERSE_V2_EXCLUDED_IDS, degrade_single_render

# Exact UltraTex 2x3 grid layout:
# Row 0: [view 0 (front), view 1 (left),  view 3 (right)]
# Row 1: [view 2 (back),  view 4 (top),   view 5 (bottom)]
TILE_VIEW_IDS = ((0, 1, 3), (2, 4, 5))
VIEW_WEIGHTS = {
    0: 0.70,  # front (already strong; preserve crispness)
    1: 1.30,  # left
    2: 1.40,  # back
    3: 1.30,  # right
    4: 1.60,  # top (explicitly fixes top-of-head & top-of-shoulder hallucination)
    5: 1.10,  # bottom
}


def shifted_schedule(num_steps: int, mu: float) -> list[float]:
    ts = torch.linspace(1.0, 0.0, num_steps + 1)[1:-1]
    e_mu = math.exp(mu)
    return (e_mu / (e_mu + (1.0 / ts - 1.0))).tolist()


def build_view_id_grid(res: int, device: torch.device) -> torch.Tensor:
    """Return [2*s, 3*s] long tensor mapping each latent cell to its canonical view ID (0..5)."""
    s = res // 16
    grid = torch.empty((2 * s, 3 * s), dtype=torch.long, device=device)
    for r in range(2):
        for c in range(3):
            grid[r * s : (r + 1) * s, c * s : (c + 1) * s] = TILE_VIEW_IDS[r][c]
    return grid


class TexVerseFlagshipDataset(Dataset):
    def __init__(
        self,
        manifest_path: Path,
        resolution: int,
        refs_per_obj: int = 2,
        degrade_prob: float = 0.30,
        front_ref_prob: float = 0.40,
        min_richness: float = 0.0,
        richness_power: float = 0.0,
        kernel_pad: int = 2,
    ):
        self.manifest_path = Path(manifest_path)
        self.resolution = int(resolution)
        self.refs_per_obj = int(refs_per_obj)
        self.degrade_prob = float(degrade_prob)
        self.front_ref_prob = float(front_ref_prob)
        self.min_richness = float(min_richness)
        self.richness_power = float(richness_power)
        self.kernel_pad = int(kernel_pad)
        self.transform = Compose([ToTensor(), Normalize([0.5], [0.5])])
        self.items = []
        self.probs = None
        self.manifest_mtime = 0.0
        self.reload()

    def reload(self):
        try:
            mt = self.manifest_path.stat().st_mtime
        except OSError:
            return len(self.items)
        if self.items and mt <= self.manifest_mtime:
            return len(self.items)
        data = json.loads(self.manifest_path.read_text())
        items = [
            d for d in data
            if d.get('id') not in TEXVERSE_V2_EXCLUDED_IDS
            and float(d.get('richness', 0.5)) >= self.min_richness
        ]
        # Sort by foreground area fraction so adjacent pairs have near-identical token counts across DDP ranks!
        items.sort(key=lambda d: (float(d.get('fg_frac', 0.35)), d['id']))
        self.items = items
        self.manifest_mtime = mt
        if self.richness_power > 0.0 and items:
            w = np.array([max(0.1, float(d.get('richness', 0.5))) ** self.richness_power for d in items], dtype=np.float64)
            self.probs = w / w.sum()
        else:
            self.probs = None
        return len(self.items)

    def __len__(self):
        return max(1, len(self.items))

    def _load_grid(self, image_dir: str, subdir: str):
        res = self.resolution
        w_small = res // 16
        kernel = np.ones((self.kernel_pad, self.kernel_pad), np.uint8)
        imgs_big, masks_small = [], []
        for i in range(6):
            p = os.path.join(image_dir, subdir, f'{i:03d}.webp')
            img = Image.open(p).convert('RGBA')
            img_s = img.resize((w_small, w_small), Image.Resampling.BILINEAR)
            m_s = (np.array(img_s.split()[3]) > 0).astype(np.uint8)
            m_s = cv2.dilate(m_s, kernel, iterations=1)
            masks_small.append(m_s)
            img_b = img.resize((res, res), Image.Resampling.BILINEAR)
            bg = Image.new('RGB', (res, res), (255, 255, 255))
            bg.paste(img_b, mask=img_b.split()[3])
            imgs_big.append(np.array(bg))
        r1 = np.concatenate([imgs_big[0], imgs_big[1], imgs_big[3]], axis=1)
        r2 = np.concatenate([imgs_big[2], imgs_big[4], imgs_big[5]], axis=1)
        grid_img = Image.fromarray(np.concatenate([r1, r2], axis=0))
        m1 = np.concatenate([masks_small[0], masks_small[1], masks_small[3]], axis=1)
        m2 = np.concatenate([masks_small[2], masks_small[4], masks_small[5]], axis=1)
        grid_mask = np.concatenate([m1, m2], axis=0)
        return self.transform(grid_img), torch.from_numpy(grid_mask).bool()

    def _load_ref(self, image_dir: str, ref_group: int, force_angled: bool = False):
        res = self.resolution
        w_small = res // 16
        kernel = np.ones((self.kernel_pad, self.kernel_pad), np.uint8)
        front_p = os.path.join(image_dir, f'render_{ref_group}', '000.webp')
        use_front = (not force_angled) and (random.random() < self.front_ref_prob) and os.path.exists(front_p)
        if use_front:
            rpath = front_p
        else:
            cand = [os.path.join(image_dir, f'render_ref_{ref_group}', f'{j:03d}.webp') for j in range(4)]
            cand = [p for p in cand if os.path.exists(p)]
            rpath = random.choice(cand) if cand else front_p
        img = Image.open(rpath).convert('RGBA')
        if self.degrade_prob > 0 and random.random() < self.degrade_prob and res > 512:
            low_res = random.choice([512, 768, 1024]) if res >= 1536 else 512
            bg, alpha = degrade_single_render(img, low_resolution=low_res, output_resolution=res)
        else:
            img = img.resize((res, res), Image.Resampling.BILINEAR)
            alpha = img.getchannel('A')
            bg = Image.new('RGB', (res, res), (255, 255, 255))
            bg.paste(img, mask=alpha)
        a_s = np.array(alpha.resize((w_small, w_small), Image.Resampling.BILINEAR))
        m_s = cv2.dilate((a_s > 0).astype(np.uint8), kernel, iterations=1)
        return self.transform(bg), torch.from_numpy(m_s).bool()

    def __getitem__(self, idx):
        n = len(self.items)
        for attempt in range(10):
            try:
                sel = (idx + attempt * 17) % n
                d = self.items[sel]
                idir = d['image_dir']
                albedo, m_albedo = self._load_grid(idir, 'albedo')
                normal, m_normal = self._load_grid(idir, 'bump_normal_world')
                if not m_albedo.any() or not m_normal.any():
                    continue
                refs, m_refs = [], []
                groups = list(range(3))
                random.shuffle(groups)
                for k in range(self.refs_per_obj):
                    rg = groups[k % 3]
                    # For k=0 when refs_per_obj>=2, use front_ref_prob; for k=1 ensure angled diversity!
                    force_angled = (k > 0 and self.refs_per_obj >= 2 and random.random() < 0.75)
                    r_img, r_m = self._load_ref(idir, rg, force_angled=force_angled)
                    if not r_m.any():
                        r_m = torch.ones_like(r_m)
                    refs.append(r_img)
                    m_refs.append(r_m)
                return {
                    'id': d['id'],
                    'albedo': albedo,
                    'm_albedo': m_albedo,
                    'normal': normal,
                    'm_normal': m_normal,
                    'refs': torch.stack(refs, dim=0),
                    'm_refs': torch.stack(m_refs, dim=0),
                }
            except Exception:
                continue
        raise RuntimeError(f"Failed loading sample around idx={idx}")


@torch.no_grad()
def encode_all_tiles_bf16(albedo, normal, refs, ae, rows=2, cols=3):
    """Batched VAE encode; chunked to 4 tiles at >=1536px so peak VRAM stays ~75GB instead of 255GB."""
    a_tiles = rearrange(albedo, 'b c (r h) (w_n w) -> (b r w_n) c h w', r=rows, w_n=cols)
    n_tiles = rearrange(normal, 'b c (r h) (w_n w) -> (b r w_n) c h w', r=rows, w_n=cols)
    all_tiles = torch.cat([a_tiles, n_tiles, refs], dim=0)
    tile_h = all_tiles.shape[-2]
    chunk_sz = 4 if tile_h >= 1280 else all_tiles.shape[0]
    with torch.autocast('cuda', dtype=torch.bfloat16):
        if chunk_sz >= all_tiles.shape[0]:
            lat = ae.encode(all_tiles).to(torch.bfloat16)
        else:
            lat = torch.cat([ae.encode(all_tiles[i:i + chunk_sz]).to(torch.bfloat16) for i in range(0, all_tiles.shape[0], chunk_sz)], dim=0)
    a_grid = rearrange(lat[:6], '(b r w_n) c h w -> b c (r h) (w_n w)', b=1, r=rows, w_n=cols)
    n_grid = rearrange(lat[6:12], '(b r w_n) c h w -> b c (r h) (w_n w)', b=1, r=rows, w_n=cols)
    ref_grids = lat[12:]
    return a_grid, n_grid, ref_grids


def fg_idx(mask_2d, device):
    idx = torch.nonzero(mask_2d.reshape(-1), as_tuple=False).squeeze(-1)
    if idx.numel() == 0:
        idx = torch.zeros(1, dtype=torch.long)
    return idx.unsqueeze(0).to(device)


def gather_seq(seq, idx):
    return torch.gather(seq, 1, idx.unsqueeze(-1).expand(-1, -1, seq.shape[-1]))


def build_lora_targets(dit, include_txt_mlp: bool = True):
    targets = []
    for i in range(len(dit.double_blocks)):
        p = f'double_blocks.{i}'
        targets += [
            f'{p}.img_attn.qkv', f'{p}.img_attn.proj',
            f'{p}.txt_attn.qkv', f'{p}.txt_attn.proj',
            f'{p}.img_mlp.0', f'{p}.img_mlp.2',
        ]
        if include_txt_mlp:
            targets += [f'{p}.txt_mlp.0', f'{p}.txt_mlp.2']
    for i in range(len(dit.single_blocks)):
        p = f'single_blocks.{i}'
        targets += [f'{p}.linear1', f'{p}.linear2']
    return targets


def all_angle_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    x_t: torch.Tensor,
    x_1_fg: torch.Tensor,
    t_val: torch.Tensor,
    t_scalar: float,
    tgt_idx: torch.Tensor,
    mask_2d: torch.Tensor,
    view_id_flat: torch.Tensor,
    view_weights_t: torch.Tensor,
    res: int,
    edge_weight: float = 0.08,
):
    """Zero-sync GPU per-view foreground-normalized all-angle weighted MSE + 2D spatial edge loss."""
    sq_err = (pred.float() - target.float()).pow(2).mean(dim=-1)[0]  # [L_fg]
    tok_views = view_id_flat[tgt_idx[0]]  # [L_fg]

    # Pure GPU scatter_add_ for all 6 views (ZERO CPU-GPU syncs!)
    v_sum = torch.zeros(6, device=pred.device, dtype=torch.float32)
    v_cnt = torch.zeros(6, device=pred.device, dtype=torch.float32)
    v_sum.scatter_add_(0, tok_views, sq_err)
    v_cnt.scatter_add_(0, tok_views, torch.ones_like(sq_err))
    v_present = (v_cnt > 0).float()
    v_mse = v_sum / v_cnt.clamp_min(1.0)
    loss = (v_mse * view_weights_t * v_present).sum() / (view_weights_t * v_present).sum().clamp_min(1e-6)

    # 2D spatial-gradient edge-sharpening loss on predicted clean latent x1_hat (for t < 0.70, zero sync!)
    if edge_weight > 0.0 and t_scalar < 0.70:
        s = res // 16
        H, W = 2 * s, 3 * s
        C = pred.shape[-1]
        x1_hat_fg = x_t.float() - t_val.float() * pred.float()
        idx_exp = tgt_idx[0].unsqueeze(-1).expand(-1, C)
        hat_grid = torch.zeros((H * W, C), device=pred.device, dtype=torch.float32)
        gt_grid = torch.zeros((H * W, C), device=pred.device, dtype=torch.float32)
        hat_grid.scatter_(0, idx_exp, x1_hat_fg[0])
        gt_grid.scatter_(0, idx_exp, x_1_fg.float()[0])
        hat_grid = hat_grid.view(H, W, C)
        gt_grid = gt_grid.view(H, W, C)
        m2d = mask_2d.to(pred.device, non_blocking=True)

        valid_x = m2d[:, 1:] & m2d[:, :-1]
        valid_x[:, s - 1] = False
        valid_x[:, 2 * s - 1] = False
        valid_y = m2d[1:, :] & m2d[:-1, :]
        valid_y[s - 1, :] = False

        dx_err = (hat_grid[:, 1:, :] - hat_grid[:, :-1, :] - (gt_grid[:, 1:, :] - gt_grid[:, :-1, :])).abs().mean(dim=-1)
        dy_err = (hat_grid[1:, :, :] - hat_grid[:-1, :, :] - (gt_grid[1:, :, :] - gt_grid[:-1, :, :])).abs().mean(dim=-1)
        vx_f = valid_x.float()
        vy_f = valid_y.float()
        ex = (dx_err * vx_f).sum() / vx_f.sum().clamp_min(1.0)
        ey = (dy_err * vy_f).sum() / vy_f.sum().clamp_min(1.0)
        edge_l = 0.5 * (ex + ey)
        ew = edge_weight * (1.0 - t_scalar / 0.70)
        loss = loss + ew * edge_l

    return loss, v_mse.detach(), v_present.detach()


def save_checkpoint(dit_module, ema_state, opt, local_dir: Path, step: int, meta: dict):
    ckpt = local_dir / f'checkpoint-{step:06d}'
    ckpt.mkdir(parents=True, exist_ok=True)
    raw = {k: v.detach().to(torch.float32).cpu().contiguous() for k, v in dit_module.state_dict().items() if 'lora_' in k}
    save_file(raw, str(ckpt / 'dit_lora.safetensors'))
    if ema_state is not None:
        ema_save = {k: v.detach().to(torch.float32).cpu().contiguous() for k, v in ema_state.items()}
        save_file(ema_save, str(ckpt / 'dit_lora_ema.safetensors'))
    acfg = {
        'r': meta['rank'], 'lora_alpha': meta['rank'], 'model': 'flux.2-klein-base-4b',
        'license': 'Apache-2.0 / MIT / CC0-1.0 (zero BFL-9B data)',
        'step': step, **meta,
    }
    (ckpt / 'adapter_config.json').write_text(json.dumps(acfg, indent=2))
    torch.save({'step': step, 'optimizer': opt.state_dict()}, str(local_dir / 'latest_trainer_state.pt.tmp'))
    (local_dir / 'latest_trainer_state.pt.tmp').replace(local_dir / 'latest_trainer_state.pt')
    latest_info = {'checkpoint': str(ckpt), 'step': step, **meta}
    (local_dir / 'latest.json').write_text(json.dumps(latest_info, indent=2))
    print(f"[ckpt] saved persistent {ckpt}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True)
    ap.add_argument('--resolution', type=int, default=1024)
    ap.add_argument('--max-steps', type=int, default=5500)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--min-lr', type=float, default=1e-5)
    ap.add_argument('--warmup-steps', type=int, default=150)
    ap.add_argument('--rank', type=int, default=256)
    ap.add_argument('--refs-per-obj', type=int, default=2, help='Distinct reference views/lightings per object (amortizes decode+VAE 2x!)')
    ap.add_argument('--objs-per-step', type=int, default=4, help='Per-GPU objects per optimizer step')
    ap.add_argument('--degrade-prob', type=float, default=0.30)
    ap.add_argument('--front-ref-prob', type=float, default=0.40)
    ap.add_argument('--mu', type=float, default=0.75)
    ap.add_argument('--edge-weight', type=float, default=0.08)
    ap.add_argument('--min-richness', type=float, default=0.0)
    ap.add_argument('--richness-power', type=float, default=0.0)
    ap.add_argument('--sparse', action='store_true', help='Enable sparse attention (off by default on H100 = 100% dense FlashAttn2!)')
    ap.add_argument('--sparse-topk', type=float, default=0.35)
    ap.add_argument('--grad-ckpt', action='store_true')
    ap.add_argument('--compile', action='store_true', help='Enable torch.compile(dynamic=True) for Blackwell B300 fusion')
    ap.add_argument('--ema-decay', type=float, default=0.995)
    ap.add_argument('--warm-ema', action='store_true', help='Skip cold EMA ramp when initializing from an already-trained LoRA')
    ap.add_argument('--save-every', type=int, default=500)
    ap.add_argument('--log-every', type=int, default=25)
    ap.add_argument('--init-lora', type=str, default='')
    ap.add_argument('--resume-dir', type=str, default='')
    ap.add_argument('--out-dir', type=str, required=True)
    ap.add_argument('--data-dir', type=str, default='./texverse')
    ap.add_argument('--models-dir', type=str, default='./models')
    ap.add_argument('--num-workers', type=int, default=8)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--max-tokens', type=int, default=56000)
    args = ap.parse_args()

    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    rank = int(os.environ.get('RANK', '0'))
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    is_main = (rank == 0)

    torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{local_rank}')
    if world_size > 1:
        dist.init_process_group(backend='nccl', timeout=datetime.timedelta(minutes=30))

    seed = args.seed + rank * 10007
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    local_dir = Path(args.out_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    os.environ['KLEIN_4B_BASE_MODEL_PATH'] = str(Path(args.models_dir) / 'flux-2-klein-base-4b.safetensors')
    os.environ['AE_MODEL_PATH'] = str(Path(args.models_dir) / 'flux2-vae.safetensors')

    t0 = time.monotonic()
    dit = load_flow_model('flux.2-klein-base-4b', device=device).to(torch.bfloat16)
    ae = load_ae('flux.2-klein-base-4b', device=device).to(torch.bfloat16)
    ae.requires_grad_(False).eval()
    emp = torch.load(Path(args.models_dir) / 'empty_pos_4b.pt', map_location=device, weights_only=True)
    ctx, ctx_ids = emp['ctx'].to(torch.bfloat16), emp['ctx_ids'].to(device)

    sparse_cfg = configure_sparse_attention(enabled=args.sparse, head_dim=128, topk=args.sparse_topk, blkq=128, blkk=64)
    if is_main:
        print(f"[{args.stage}] world={world_size} | res={args.resolution} | rank={args.rank} | grad_ckpt={args.grad_ckpt} | mu={args.mu} | edge_w={args.edge_weight} | attn={sparse_cfg} | load={time.monotonic()-t0:.1f}s", flush=True)

    targets = build_lora_targets(dit, include_txt_mlp=True)
    dit.requires_grad_(False)
    dit = get_peft_model(dit, LoraConfig(r=args.rank, lora_alpha=args.rank, target_modules=targets, lora_dropout=0.0, bias='none'))
    dit.base_model.model.gradient_checkpointing = args.grad_ckpt
    if is_main:
        dit.print_trainable_parameters()

    start_step = 0
    resume_opt_path = None
    if args.resume_dir and (Path(args.resume_dir) / 'dit_lora.safetensors').is_file():
        sd = load_file(str(Path(args.resume_dir) / 'dit_lora.safetensors'))
        _, unexpected = dit.load_state_dict(sd, strict=False)
        assert not unexpected, f"Unexpected keys: {unexpected[:5]}"
        for cand in (Path(args.resume_dir) / 'trainer_state.pt', Path(args.resume_dir).parent / 'latest_trainer_state.pt'):
            if cand.is_file():
                resume_opt_path = cand
                break
        if resume_opt_path is not None:
            st = torch.load(str(resume_opt_path), map_location='cpu', weights_only=False)
            start_step = int(st['step'])
        else:
            ac = json.loads((Path(args.resume_dir) / 'adapter_config.json').read_text())
            start_step = int(ac.get('step', 0))
        if is_main:
            print(f"[{args.stage}] Resumed from {args.resume_dir} at step {start_step}", flush=True)
    elif args.init_lora and Path(args.init_lora).is_file():
        sd = load_file(args.init_lora)
        _, unexpected = dit.load_state_dict(sd, strict=False)
        assert not unexpected, f"Unexpected keys: {unexpected[:5]}"
        if is_main:
            print(f"[{args.stage}] Initialized LoRA from {args.init_lora}", flush=True)

    if args.compile:
        dit = torch.compile(dit, dynamic=True)
    dit_ddp = DDP(dit, device_ids=[local_rank], broadcast_buffers=False, find_unused_parameters=False) if world_size > 1 else dit
    dit_raw = dit_ddp.module if world_size > 1 else dit_ddp
    if hasattr(dit_raw, '_orig_mod'):
        dit_raw = dit_raw._orig_mod

    trainable = [(n, p) for n, p in dit_raw.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([p for _, p in trainable], lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01, fused=True)
    if resume_opt_path is not None:
        st = torch.load(str(resume_opt_path), map_location='cpu', weights_only=False)
        opt.load_state_dict(st['optimizer'])

    ema_state = None
    ema_params = None
    train_params = [p for _, p in trainable]
    if is_main:
        # Keep EMA on GPU 0 (1.48 GB out of 275 GB VRAM) so _foreach_ update takes <0.5ms instead of 1.5s CPU copy!
        ema_state = {n: p.detach().float().to(device).clone() for n, p in trainable}
        if args.resume_dir and (Path(args.resume_dir) / 'dit_lora_ema.safetensors').is_file():
            ema_sd = load_file(str(Path(args.resume_dir) / 'dit_lora_ema.safetensors'))
            for n in ema_state:
                if n in ema_sd:
                    ema_state[n] = ema_sd[n].float().to(device).clone()
        ema_params = [ema_state[n] for n, _ in trainable]

    def get_lr(step_i):
        if step_i < args.warmup_steps:
            return args.lr * float(step_i + 1) / float(max(1, args.warmup_steps))
        prog = min(1.0, float(step_i - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps)))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    manifest = Path(args.data_dir) / 'train.json'
    while not manifest.is_file():
        if is_main:
            print('[wait] Waiting for initial TexVerse shard manifest...', flush=True)
        time.sleep(5)

    ds = TexVerseFlagshipDataset(
        manifest, args.resolution,
        refs_per_obj=args.refs_per_obj,
        degrade_prob=args.degrade_prob,
        front_ref_prob=args.front_ref_prob,
        min_richness=args.min_richness,
        richness_power=args.richness_power,
    )
    if is_main:
        print(f"[{args.stage}] Dataset initial size: {len(ds)} CC0 objects | global batch={world_size * args.objs_per_step} objs x {args.refs_per_obj} refs = {world_size * args.objs_per_step * args.refs_per_obj} passes/step", flush=True)

    sched_ts_list = shifted_schedule(999, args.mu)
    sched_ts = torch.tensor(sched_ts_list, device=device)
    view_id_flat = build_view_id_grid(args.resolution, device).reshape(-1)
    view_weights_t = torch.tensor([VIEW_WEIGHTS[i] for i in range(6)], device=device, dtype=torch.float32)

    stop_flag = [False]
    def _sig(signum, frame):
        stop_flag[0] = True
    signal.signal(signal.SIGTERM, _sig)

    epoch_ctr = [0]
    def make_loader():
        """Length-paired distributed sampler: both ranks receive objects from the SAME fg_frac bucket every step!"""
        epoch_ctr[0] += 1
        n = len(ds)
        rng = np.random.RandomState(args.seed + epoch_ctr[0] * 1009 + step * 7)
        if ds.probs is not None:
            # Richness-weighted draw of n pairs, sorted into length buckets then paired
            draws = rng.choice(n, size=max(world_size, (n // world_size) * world_size), replace=True, p=ds.probs)
            draws.sort()  # ds.items is sorted by fg_frac, so sorting indices groups equal token lengths!
        else:
            draws = np.arange((n // world_size) * world_size, dtype=np.int64)
        if world_size > 1 and len(draws) >= world_size:
            pairs = draws.reshape(-1, world_size)
            perm = rng.permutation(len(pairs))
            pairs = pairs[perm]
            # Randomly swap rank assignment per pair so rank 0/1 aren't biased to slightly smaller/larger
            swaps = rng.randint(0, world_size, size=len(pairs))
            rank_indices = [int(pairs[i, (rank + swaps[i]) % world_size]) for i in range(len(pairs))]
        else:
            rank_indices = rng.permutation(n).tolist()
        return DataLoader(
            ds, batch_size=1, sampler=rank_indices, num_workers=args.num_workers,
            pin_memory=True, persistent_workers=args.num_workers > 0, prefetch_factor=4,
        )

    step = start_step
    last_reload = step
    loader = make_loader()
    it = iter(loader)

    def next_obj():
        nonlocal loader, it, last_reload
        if step - last_reload >= 50:
            old_n = len(ds)
            new_n = ds.reload()
            last_reload = step
            if new_n >= old_n + 1000:
                if is_main:
                    print(f"[{args.stage}] Hot-reloaded dataset: {old_n} -> {new_n} CC0 objects", flush=True)
                loader = make_loader()
                it = iter(loader)
        try:
            return next(it)
        except StopIteration:
            ds.reload()
            loader = make_loader()
            it = iter(loader)
            return next(it)

    loss_sum_gpu = torch.zeros((), device=device, dtype=torch.float32)
    loss_cnt = 0
    view_sum_gpu = torch.zeros(6, device=device, dtype=torch.float32)
    view_cnt_gpu = torch.zeros(6, device=device, dtype=torch.float32)
    t_win = time.monotonic()
    t_data_acc = 0.0
    t_vae_acc = 0.0
    t_dit_acc = 0.0
    t_opt_acc = 0.0

    while step < args.max_steps and not stop_flag[0]:
        lr_now = get_lr(step)
        for g in opt.param_groups:
            g['lr'] = lr_now
        opt.zero_grad(set_to_none=True)
        step_loss_gpu = torch.zeros((), device=device, dtype=torch.float32)
        max_toks = 0
        u_base = random.random()
        done_objs = 0

        micro_total = args.objs_per_step * args.refs_per_obj
        micro_idx = 0
        while done_objs < args.objs_per_step:
            td0 = time.monotonic()
            batch = next_obj()
            t_data_acc += time.monotonic() - td0
            tv0 = time.monotonic()
            with torch.no_grad():
                tgt_idx = fg_idx(batch['m_albedo'][0], device)
                n_idx = fg_idx(batch['m_normal'][0], device)
                rk_idx0 = fg_idx(batch['m_refs'][0, 0], device)
                est_toks = int(tgt_idx.shape[1] + n_idx.shape[1] + rk_idx0.shape[1])
                if est_toks > args.max_tokens:
                    continue

                albedo = batch['albedo'].to(device, non_blocking=True)
                normal = batch['normal'].to(device, non_blocking=True)
                refs = batch['refs'][0].to(device, non_blocking=True)

                x_1_grid, norm_grid, ref_grids = encode_all_tiles_bf16(albedo, normal, refs, ae)
                x_1, x_ids = batched_prc_img(x_1_grid)
                x_1_fg = gather_seq(x_1, tgt_idx)
                tgt_ids = gather_seq(x_ids, tgt_idx)

                n_tok, n_ids = batched_prc_img(norm_grid)
                n_ids = n_ids.clone()
                n_ids[..., 0] = 10
                n_fg = gather_seq(n_tok, n_idx)
                n_fg_ids = gather_seq(n_ids, n_idx)
            t_vae_acc += time.monotonic() - tv0

            k_refs = refs.shape[0]
            for k in range(k_refs):
                tf0 = time.monotonic()
                with torch.no_grad():
                    rk_idx = fg_idx(batch['m_refs'][0, k], device)
                    rk_tok, rk_ids = batched_prc_img(ref_grids[k:k + 1])
                    rk_ids = rk_ids.clone()
                    rk_ids[..., 0] = 20
                    rk_fg = gather_seq(rk_tok, rk_idx)
                    rk_fg_ids = gather_seq(rk_ids, rk_idx)

                    ref_tokens = torch.cat([n_fg, rk_fg], dim=1)
                    ref_ids = torch.cat([n_fg_ids, rk_fg_ids], dim=1)

                    u = (u_base + (micro_idx * world_size + rank) / float(micro_total * world_size)) % 1.0
                    t_idx = min(len(sched_ts_list) - 1, int(u * len(sched_ts_list)))
                    t_scalar = sched_ts_list[t_idx]
                    t_val = sched_ts[t_idx:t_idx + 1]

                    noise = torch.randn_like(x_1_fg)
                    x_t = (1.0 - t_val) * x_1_fg + t_val * noise
                    x_in = torch.cat([x_t, ref_tokens], dim=1)
                    ids_in = torch.cat([tgt_ids, ref_ids], dim=1)
                    max_toks = max(max_toks, x_in.shape[1])

                is_last_micro = (done_objs == args.objs_per_step - 1) and (k == k_refs - 1)
                sync_ctx = (dit_ddp.no_sync() if (world_size > 1 and not is_last_micro) else torch.enable_grad())
                with sync_ctx:
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        pred = dit_ddp(
                            x=x_in.to(torch.bfloat16),
                            x_ids=ids_in,
                            timesteps=t_val.to(torch.bfloat16),
                            ctx=ctx,
                            ctx_ids=ctx_ids,
                            guidance=None,
                        )[:, :x_1_fg.shape[1]]
                        loss_raw, v_mse_gpu, v_pres_gpu = all_angle_loss(
                            pred, noise - x_1_fg, x_t, x_1_fg, t_val, t_scalar,
                            tgt_idx, batch['m_albedo'][0], view_id_flat, view_weights_t,
                            args.resolution, edge_weight=args.edge_weight,
                        )
                        loss = loss_raw / micro_total
                    loss.backward()
                    step_loss_gpu.add_(loss.detach())
                    view_sum_gpu.add_(v_mse_gpu * v_pres_gpu)
                    view_cnt_gpu.add_(v_pres_gpu)
                t_dit_acc += time.monotonic() - tf0
                micro_idx += 1
            done_objs += 1

        to0 = time.monotonic()
        grad_norm = torch.nn.utils.clip_grad_norm_(train_params, 1.0).item()
        if math.isfinite(grad_norm) and grad_norm > 0.0:
            opt.step()
            if is_main:
                decay = args.ema_decay if args.warm_ema else min(args.ema_decay, (1 + step) / (10 + step))
                with torch.no_grad():
                    torch._foreach_mul_(ema_params, decay)
                    torch._foreach_add_(ema_params, [p.detach().float() for p in train_params], alpha=1.0 - decay)
        else:
            if is_main:
                print(f"[WARN] bad grad_norm={grad_norm} at step={step}", flush=True)
        t_opt_acc += time.monotonic() - to0

        step += 1
        loss_sum_gpu.add_(step_loss_gpu)
        loss_cnt += 1

        if is_main and (step % args.log_every == 0 or step == start_step + 1):
            dt = time.monotonic() - t_win
            n_win = max(1, loss_cnt)
            sps = dt / n_win
            avg_l = float((loss_sum_gpu / n_win).item())
            v_avgs = (view_sum_gpu / view_cnt_gpu.clamp_min(1.0)).tolist()
            vram = torch.cuda.max_memory_allocated() / 1e9
            v_str = ' '.join(
                f"{nm}={v_avgs[vi]:.3f}"
                for vi, nm in ((0, 'F'), (1, 'L'), (2, 'Bk'), (3, 'R'), (4, 'Top'), (5, 'Bot'))
            )
            objs_tot = step * args.objs_per_step * world_size
            objs_hr = (args.objs_per_step * world_size) * 3600.0 / max(sps, 1e-3)
            eta_h = (args.max_steps - step) * sps / 3600.0
            print(
                f"[{args.stage}] step={step}/{args.max_steps} | loss={avg_l:.4f} | {v_str} | grad={grad_norm:.3f} | lr={lr_now:.2e} | "
                f"{sps:.2f}s/step (d={t_data_acc/n_win:.2f} v={t_vae_acc/n_win:.2f} m={t_dit_acc/n_win:.2f} o={t_opt_acc/n_win:.2f}) "
                f"({objs_hr:.0f} obj/hr, ETA {eta_h:.2f}h) | objs={objs_tot} | ds={len(ds)} | tok={max_toks} | vram={vram:.1f}G",
                flush=True,
            )
            loss_sum_gpu.zero_()
            loss_cnt = 0
            view_sum_gpu.zero_()
            view_cnt_gpu.zero_()
            t_data_acc = t_vae_acc = t_dit_acc = t_opt_acc = 0.0
            t_win = time.monotonic()

        if is_main and (step % args.save_every == 0 or step == args.max_steps or stop_flag[0]):
            save_checkpoint(dit_raw, ema_state, opt, local_dir, step, {
                'stage': args.stage, 'resolution': args.resolution, 'rank': args.rank,
                'dataset_size': len(ds), 'objs_per_step': args.objs_per_step,
                'world_size': world_size, 'mu': args.mu, 'front_ref_prob': args.front_ref_prob,
                'edge_weight': args.edge_weight, 'view_weights': VIEW_WEIGHTS,
                'dense_attn': not args.sparse,
            })
        if world_size > 1 and (step % args.save_every == 0 or step == args.max_steps):
            dist.barrier()

    if is_main:
        print(f"[{args.stage}] Finished at step={step}", flush=True)
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
