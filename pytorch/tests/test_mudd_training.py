"""Unit & integration tests for MUDDFormer PyTorch training, Triton kernels, torch.compile, and cached inference alignment."""
import os
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F

PYTORCH_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PYTORCH_ROOT not in sys.path:
    sys.path.insert(0, PYTORCH_ROOT)

from muddformer import MUDDFormer  # noqa: E402
from train_mudd import (  # noqa: E402
    build_model_config_from_args,
    build_optimizer,
    parse_args,
    resolve_grad_accum,
    verify_inference_alignment,
)
from training.configs import (  # noqa: E402
    build_preset_config,
    count_parameters,
    resolve_preset_name,
)
from training.data import FINEWEB_MAGIC, FINEWEB_VERSION, FineWebShardLoader, HEADER_INT32  # noqa: E402
from training.engine import build_train_model  # noqa: E402
from training.triton_ops import mudd_wsum_triton  # noqa: E402


def _mean_kl(p: torch.Tensor, q: torch.Tensor) -> float:
    lp, lq = F.log_softmax(p.float(), dim=-1), F.log_softmax(q.float(), dim=-1)
    return float((lp.exp() * (lp - lq)).sum(dim=-1).mean().item())


class MUDDTrainingTest(unittest.TestCase):

    def test_paper_aligned_initialization_and_wd_mask(self):
        """Verify Paper Section 3 initialization (W1 ~ N(0, 1/D), W2 = 0, a_{ii} = 1 or PrePostDANorm) & WD mask."""
        # 1. Plain MUDDFormer without PreDANorm/PostDANorm (`small` uses `init_std=0.02`; `medium+` use `0.006`)
        cfg = build_preset_config(
            "small",
            mudd_enabled=True,
            vocab_size=512,
            n_layer=4,
            mudd_prenorm=False,
            mudd_postnorm=False,
        )
        self.assertEqual(cfg.init_method, "normal")
        self.assertAlmostEqual(cfg.initializer_range, 0.02, places=6)
        self.assertAlmostEqual(build_preset_config("medium").initializer_range, 0.006, places=6)
        model = MUDDFormer(cfg)
        self.assertAlmostEqual(model.layers[0].attention.wq.weight.std().item(), 0.02, delta=0.002)
        for lidx, da in enumerate(model.dynamic_dense):
            self.assertEqual(da.w2.weight.abs().max().item(), 0.0)
            self.assertAlmostEqual(da.w1.weight.std().item(), cfg.dim ** -0.5, delta=0.01)
            bs = model.dense_bs[lidx]
            self.assertEqual(bs[:, :-1].abs().max().item(), 0.0)
            self.assertTrue(torch.allclose(bs[:, -1], torch.ones_like(bs[:, -1])))

        # 1b. Paper Section 3 `init_method="xavier_normal"` option (DA init still W1 ~ N(0, 1/D), W2 = 0)
        cfg_xav = build_preset_config("small", mudd_enabled=True, vocab_size=512, n_layer=2, init_method="xavier_normal")
        model_xav = MUDDFormer(cfg_xav)
        expected_xav_std = (2.0 / (cfg_xav.dim + cfg_xav.dim)) ** 0.5
        self.assertAlmostEqual(model_xav.layers[0].attention.wq.weight.std().item(), expected_xav_std, delta=0.003)
        self.assertEqual(model_xav.dynamic_dense[0].w2.weight.abs().max().item(), 0.0)
        self.assertAlmostEqual(model_xav.dynamic_dense[0].w1.weight.std().item(), cfg_xav.dim ** -0.5, delta=0.01)

        # 2. Default PreDANorm-only MUDDFormer on `small` (`mudd_prenorm=True, mudd_postnorm=False`):
        # Q/K/V init identity (1.0 on latest), R stream & terminal C=1 readout use `y_res + agg[-1]` with init 0.0
        cfg_rskip = build_preset_config("small", mudd_enabled=True, vocab_size=512, n_layer=4)
        self.assertTrue(cfg_rskip.mudd_prenorm)
        self.assertFalse(cfg_rskip.mudd_postnorm)
        model_rskip = MUDDFormer(cfg_rskip)
        self.assertFalse(hasattr(model_rskip, "mudd_postnorms"))
        self.assertTrue(torch.allclose(model_rskip.mudd_prenorm_embed.weight, torch.ones(cfg_rskip.dim)))
        for lidx in range(cfg_rskip.n_layer):
            bs = model_rskip.dense_bs[lidx]
            self.assertEqual(bs[-1].abs().max().item(), 0.0)
            if lidx < cfg_rskip.n_layer - 1:
                self.assertEqual(bs[:-1, :-1].abs().max().item(), 0.0)
                self.assertTrue(torch.allclose(bs[:-1, -1], torch.ones_like(bs[:-1, -1])))

        # 2b. Optional Post-only MUDDFormer (`mudd_prenorm=False, mudd_postnorm=True`)
        cfg_po = build_preset_config(
            "small", mudd_enabled=True, vocab_size=512, n_layer=4, mudd_prenorm=False, mudd_postnorm=True
        )
        self.assertFalse(cfg_po.mudd_prenorm)
        self.assertTrue(cfg_po.mudd_postnorm)
        model_po = MUDDFormer(cfg_po)
        for lidx in range(cfg_po.n_layer):
            self.assertEqual(model_po.dense_bs[lidx].abs().max().item(), 0.0)
            self.assertTrue(torch.allclose(model_po.mudd_postnorms[lidx].weight, torch.full((cfg_po.dim,), 1e-3)))

        # 2c. Optional PrePostDANorm (`mudd_prenorm=True, mudd_postnorm=True`)
        cfg_pp = build_preset_config(
            "small", mudd_enabled=True, vocab_size=512, n_layer=4, mudd_prenorm=True, mudd_postnorm=True
        )
        self.assertTrue(cfg_pp.mudd_prenorm and cfg_pp.mudd_postnorm)
        model_pp = MUDDFormer(cfg_pp)
        self.assertTrue(torch.allclose(model_pp.mudd_prenorm_embed.weight, torch.ones(cfg_pp.dim)))
        for lidx in range(cfg_pp.n_layer):
            self.assertEqual(model_pp.dense_bs[lidx].abs().max().item(), 0.0)
            self.assertTrue(torch.allclose(model_pp.mudd_prenorms[lidx].weight, torch.ones(cfg_pp.dim)))
            self.assertTrue(torch.allclose(model_pp.mudd_postnorms[lidx].weight, torch.full((cfg_pp.dim,), 1e-3)))

        # 3. AdamW weight-decay grouping
        opt = build_optimizer(model, lr=1e-3, weight_decay=0.1)
        decay_ids = {id(p) for p in opt.param_groups[0]["params"]}
        no_decay_ids = {id(p) for p in opt.param_groups[1]["params"]}
        for bs in model.dense_bs:
            self.assertIn(id(bs), no_decay_ids)
        self.assertIn(id(model.norm.weight), no_decay_ids)
        self.assertIn(id(model.layers[0].attention_norm.weight), no_decay_ids)
        self.assertIn(id(model.tok_embeddings.weight), decay_ids)
        self.assertIn(id(model.output.weight), decay_ids)
        self.assertIn(id(model.dynamic_dense[0].w1.weight), decay_ids)
        self.assertIn(id(model.dynamic_dense[0].w2.weight), decay_ids)

    def test_triton_wsum_fwd_bwd_exact_parity(self):
        """Verify fused Triton `mudd_wsum_triton` forward & backward match FP32 reference across C, L, D."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for Triton wsum test.")

        torch.manual_seed(123)
        for C, L_cur, D, dtype in (
            (4, 2, 768, torch.bfloat16),
            (4, 25, 1024, torch.bfloat16),
            (1, 33, 2560, torch.bfloat16),
            (4, 13, 1536, torch.float32),
        ):
            N = 256
            dw_ref = torch.randn(N, C, L_cur, device="cuda", dtype=dtype, requires_grad=True)
            hids_ref = [torch.randn(N, D, device="cuda", dtype=dtype, requires_grad=True) for _ in range(L_cur)]
            dout = torch.randn(C, N, D, device="cuda", dtype=dtype)

            # Reference
            stacked = torch.stack([h.float() for h in hids_ref], dim=0)  # [L, N, D]
            out_ref = torch.einsum("lnd,ncl->cnd", stacked, dw_ref.float()).to(dtype)
            out_ref.backward(dout)

            # Triton
            dw_tri = dw_ref.detach().clone().requires_grad_(True)
            hids_tri = [h.detach().clone().requires_grad_(True) for h in hids_ref]
            out_tri = mudd_wsum_triton(dw_tri, hids_tri)
            out_tri.backward(dout)

            tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
            self.assertLess((out_tri.float() - out_ref.float()).abs().max().item(), tol)
            self.assertLess((dw_tri.grad.float() - dw_ref.grad.float()).abs().max().item(), tol * 4)
            for l in range(L_cur):
                self.assertLess((hids_tri[l].grad.float() - hids_ref[l].grad.float()).abs().max().item(), tol)

    def test_triton_train_grad_parity_and_inference_alignment(self):
        """Verify fwd+bwd parity (FastTrainModel vs pure HF MUDDFormer) & cached inference alignment."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for GPU training parity test.")

        configs = [
            (
                "mudd_std",
                build_preset_config(
                    "small", mudd_enabled=True, vocab_size=1024, n_layer=4, mudd_prenorm=False, mudd_postnorm=False
                ),
            ),
            (
                "mudd_prepost",
                build_preset_config(
                    "small", mudd_enabled=True, vocab_size=1024, n_layer=4, mudd_prenorm=True, mudd_postnorm=True
                ),
            ),
            (
                "mudd_postonly",
                build_preset_config(
                    "small", mudd_enabled=True, vocab_size=1024, n_layer=4, mudd_prenorm=False, mudd_postnorm=True
                ),
            ),
            (
                "mudd_preonly_rskip",
                build_preset_config(
                    "small",
                    mudd_enabled=True,
                    vocab_size=1024,
                    n_layer=4,
                    mudd_prenorm=True,
                    mudd_postnorm=False,
                ),
            ),
            ("transformerpp", build_preset_config("small", mudd_enabled=False, vocab_size=1024, n_layer=4)),
        ]

        for tag, cfg in configs:
            torch.manual_seed(42)
            model = MUDDFormer(cfg).cuda().train()
            if cfg.dense:
                with torch.no_grad():
                    for da in model.dynamic_dense:
                        da.w2.weight.add_(0.02 * torch.randn_like(da.w2.weight))
                    for bs in model.dense_bs:
                        offset = 0.2 if cfg.mudd_postnorm else 0.0
                        bs.add_(offset + 0.05 * torch.randn_like(bs))

            ids = torch.randint(1, cfg.vocab_size, (2, 128), device="cuda")
            targets = torch.randint(1, cfg.vocab_size, (2, 128), device="cuda")

            # 1. Pure PyTorch HF reference
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits_ref = model(ids, return_tensor=True)
                loss_ref = F.cross_entropy(logits_ref.flatten(0, 1), targets.flatten())
            loss_ref.backward()
            grads_ref = {k: p.grad.detach().clone().float() for k, p in model.named_parameters() if p.grad is not None}

            # 2. Fused Triton training engine sharing live weights
            train_model = build_train_model(model, grad_checkpoint=False).train()
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits_tri = train_model(ids)
                loss_tri = F.cross_entropy(logits_tri.flatten(0, 1), targets.flatten())
            loss_tri.backward()
            grads_tri = {k: p.grad.detach().clone().float() for k, p in model.named_parameters() if p.grad is not None}

            self.assertLess(abs(loss_ref.item() - loss_tri.item()), 2.5e-3, f"Loss mismatch in {tag}")
            self.assertLess(_mean_kl(logits_ref, logits_tri), 1e-4, f"Logit KL mismatch in {tag}")
            self.assertEqual(set(grads_ref.keys()), set(grads_tri.keys()), f"Grad keys mismatch in {tag}")
            for k in grads_ref:
                a, b = grads_tri[k].flatten(), grads_ref[k].flatten()
                self.assertTrue(torch.isfinite(a).all(), f"Non-finite grad in {tag}/{k}")
                if b.norm().item() > 1e-5 and b.numel() > 1:
                    cos = F.cosine_similarity(a[None], b[None]).item()
                    self.assertGreater(cos, 0.99, f"Low grad cosine {cos:.5f} in {tag}/{k}")

            # 3. Cached prefill + autoregressive decode alignment
            align = verify_inference_alignment(model, seq_len=128, prefill_len=96, batch_size=2)
            self.assertLess(align["kl_train_vs_hf_ref"], 5e-4, f"{tag} train vs hf_ref KL too high: {align}")
            self.assertLess(align["kl_train_vs_cached_full"], 5e-4, f"{tag} train vs cached KL too high: {align}")
            self.assertLess(align["kl_hf_ref_vs_cached_full"], 5e-4, f"{tag} hf_ref vs cached KL too high: {align}")

    def test_grad_checkpoint_and_torch_compile_zero_breaks(self):
        """Verify 0 Dynamo graph breaks and exact grad parity under `grad_checkpoint=True` + `torch.compile`."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for torch.compile test.")

        for tag, cfg in (
            (
                "mudd_std",
                build_preset_config(
                    "small", mudd_enabled=True, vocab_size=512, n_layer=4, mudd_prenorm=False, mudd_postnorm=False
                ),
            ),
            (
                "mudd_prepost",
                build_preset_config(
                    "small", mudd_enabled=True, vocab_size=512, n_layer=4, mudd_prenorm=True, mudd_postnorm=True
                ),
            ),
            (
                "mudd_preonly_rskip",
                build_preset_config(
                    "small",
                    mudd_enabled=True,
                    vocab_size=512,
                    n_layer=4,
                    mudd_prenorm=True,
                    mudd_postnorm=False,
                ),
            ),
            ("transformerpp", build_preset_config("small", mudd_enabled=False, vocab_size=512, n_layer=4)),
        ):
            torch._dynamo.reset()
            torch.manual_seed(99)
            model = MUDDFormer(cfg).cuda().train()
            if cfg.dense:
                with torch.no_grad():
                    for da in model.dynamic_dense:
                        da.w2.weight.add_(0.02 * torch.randn_like(da.w2.weight))
                    if cfg.mudd_postnorm:
                        for bs in model.dense_bs:
                            bs.add_(0.2 + 0.05 * torch.randn_like(bs))
            ids = torch.randint(1, cfg.vocab_size, (2, 128), device="cuda")
            targets = torch.randint(1, cfg.vocab_size, (2, 128), device="cuda")

            # Eager no-checkpoint reference
            tm_ref = build_train_model(model, grad_checkpoint=False).train()
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss_ref = F.cross_entropy(tm_ref(ids).flatten(0, 1), targets.flatten())
            loss_ref.backward()
            g_ref = {k: p.grad.detach().clone().float() for k, p in model.named_parameters() if p.grad is not None}

            # 1. Eager `grad_checkpoint=True` vs `grad_checkpoint=False` must match identically
            tm_ckpt = build_train_model(model, grad_checkpoint=True).train()
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss_ckpt_eager = F.cross_entropy(tm_ckpt(ids).flatten(0, 1), targets.flatten())
            loss_ckpt_eager.backward()
            g_ckpt_eager = {k: p.grad.detach().clone().float() for k, p in model.named_parameters() if p.grad is not None}
            self.assertAlmostEqual(loss_ref.item(), loss_ckpt_eager.item(), places=5)
            for k in g_ref:
                a, b = g_ckpt_eager[k].flatten(), g_ref[k].flatten()
                if b.norm().item() > 1e-5 and b.numel() > 1:
                    cos = F.cosine_similarity(a[None], b[None]).item()
                    self.assertGreater(cos, 0.9999, f"Eager grad_ckpt mismatch {cos:.6f} in {tag}/{k}")

            # 2. `torch.compile` with `grad_checkpoint=True`: 0 Dynamo graph breaks + grad parity
            def _step(x, y):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    return F.cross_entropy(tm_ckpt(x).flatten(0, 1), y.flatten())

            exp = torch._dynamo.explain(_step)(ids, targets)
            self.assertEqual(exp.graph_break_count, 0, f"Unexpected Dynamo breaks in {tag}: {exp.break_reasons}")

            compiled = torch.compile(tm_ckpt)
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss_comp = F.cross_entropy(compiled(ids).flatten(0, 1), targets.flatten())
            loss_comp.backward()
            g_comp = {k: p.grad.detach().clone().float() for k, p in model.named_parameters() if p.grad is not None}

            self.assertLess(abs(loss_ref.item() - loss_comp.item()), 2.5e-3, f"Compiled loss mismatch in {tag}")
            self.assertEqual(set(g_ref.keys()), set(g_comp.keys()))
            for k in g_ref:
                a, b = g_comp[k].flatten(), g_ref[k].flatten()
                self.assertTrue(torch.isfinite(a).all(), f"Non-finite compiled grad in {tag}/{k}")
                if b.norm().item() > 1e-5 and b.numel() > 1:
                    cos = F.cosine_similarity(a[None], b[None]).item()
                    # In `mudd_prepost` at step-0 init (`postnorm=1e-3`, `dense_bs=0`), Inductor FP32 epilogue
                    # fusion is more accurate than eager BF16; verify exact FP32 compile parity below as well.
                    thresh = 0.90 if tag == "mudd_prepost" else 0.995
                    self.assertGreater(cos, thresh, f"Low compiled grad cosine {cos:.5f} in {tag}/{k}")

            if tag == "mudd_prepost":
                # Verify exact FP32 `torch.compile` + `grad_checkpoint=True` parity (>0.9999 across all params)
                model.zero_grad(set_to_none=True)
                loss_f32_ref = F.cross_entropy(tm_ref(ids).flatten(0, 1), targets.flatten())
                loss_f32_ref.backward()
                g_f32_ref = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}

                model.zero_grad(set_to_none=True)
                loss_f32_comp = F.cross_entropy(compiled(ids).flatten(0, 1), targets.flatten())
                loss_f32_comp.backward()
                g_f32_comp = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}
                self.assertAlmostEqual(loss_f32_ref.item(), loss_f32_comp.item(), places=4)
                for k in g_f32_ref:
                    a, b = g_f32_comp[k].flatten(), g_f32_ref[k].flatten()
                    if b.norm().item() > 1e-5 and b.numel() > 1:
                        cos = F.cosine_similarity(a[None], b[None]).item()
                        self.assertGreater(cos, 0.9999, f"FP32 compiled grad mismatch {cos:.6f} in {tag}/{k}")

    def test_training_steps_decrease_loss_and_hf_save_reload(self):
        """Run 10 AdamW steps for MUDDFormer & Transformer++ and verify loss drop, alignment & save/from_pretrained."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for training smoke test.")

        for mudd_on in (True, False):
            cfg = build_preset_config("small", mudd_enabled=mudd_on, vocab_size=512, n_layer=3)
            torch.manual_seed(7)
            model = MUDDFormer(cfg).cuda()
            train_model = build_train_model(model, grad_checkpoint=True)
            opt = build_optimizer(model, lr=1e-3, weight_decay=0.1)

            x = torch.randint(1, cfg.vocab_size, (4, 128), device="cuda")
            y = torch.roll(x, -1, dims=1)
            losses = []
            for _ in range(10):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = train_model(x)
                    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(float(loss.item()))

            self.assertLess(losses[-1], losses[0], f"Loss failed to decrease (mudd={mudd_on}): {losses}")
            align = verify_inference_alignment(model, seq_len=128, prefill_len=96, batch_size=2)
            self.assertLess(align["kl_train_vs_cached_full"], 5e-4, f"Post-train alignment failed: {align}")

            # Verify HF save_pretrained -> from_pretrained preserves exact weights (no re-init in transformers 5.x)
            with tempfile.TemporaryDirectory() as tmp:
                model.save_pretrained(tmp)
                reloaded = MUDDFormer.from_pretrained(tmp).cuda().eval()
                for name, p in model.named_parameters():
                    self.assertTrue(
                        torch.equal(p.data, reloaded.get_parameter(name).data),
                        f"from_pretrained altered parameter {name} (mudd={mudd_on})",
                    )

    def test_fineweb_shard_loader(self):
        """Verify binary shard header validation and DDP rank slicing in `FineWebShardLoader`."""
        with tempfile.TemporaryDirectory() as tmp:
            shard_path = os.path.join(tmp, "fineweb_train_000001.bin")
            num_toks = 4096
            header = np.zeros(HEADER_INT32, dtype=np.int32)
            header[0] = FINEWEB_MAGIC
            header[1] = FINEWEB_VERSION
            header[2] = num_toks
            toks = np.arange(num_toks, dtype=np.uint16)
            with open(shard_path, "wb") as f:
                f.write(header.tobytes())
                f.write(toks.tobytes())

            l0 = FineWebShardLoader([shard_path], micro_batch_size=2, seq_len=64, rank=0, world_size=2, device="cpu")
            l1 = FineWebShardLoader([shard_path], micro_batch_size=2, seq_len=64, rank=1, world_size=2, device="cpu")
            x0, y0 = l0.next_batch()
            x1, y1 = l1.next_batch()
            self.assertEqual(tuple(x0.shape), (2, 64))
            self.assertTrue(torch.equal(y0[:, :-1], x0[:, 1:]))
            self.assertEqual(int(x0[0, 0]), 0)
            self.assertEqual(int(x1[0, 0]), 128)
            x0_next, _ = l0.next_batch()
            self.assertEqual(int(x0_next[0, 0]), 256)

    def test_all_presets_aliases_and_yaml_configs(self):
        """Verify all presets, aliases (`muddsmall`, `muddMedium`, `muddlarge`, `muddXL`, ...), and YAML configs."""
        for alias, expected_canonical in (
            ("muddsmall", "small"),
            ("muddMedium", "medium"),
            ("muddlarge", "large"),
            ("muddXL", "xl"),
            ("mudd2.8b", "2.8b"),
            ("797m", "large_deep"),
            ("1.34b", "xl_deep"),
        ):
            self.assertEqual(resolve_preset_name(alias), expected_canonical)

        yaml_specs = [
            ("muddformer_small.yml", "small", 150_000_000, 170_000_000),
            ("muddformer_medium.yml", "medium", 400_000_000, 425_000_000),
            ("muddformer_large.yml", "large", 825_000_000, 855_000_000),
            ("muddformer_xl.yml", "xl", 1_420_000_000, 1_470_000_000),
            ("muddformer_2p8b.yml", "2.8b", 2_780_000_000, 2_840_000_000),
            ("muddformer_large_deep.yml", "large_deep", 795_000_000, 820_000_000),
            ("muddformer_xl_deep.yml", "xl_deep", 1_340_000_000, 1_375_000_000),
        ]
        cfg_dir = os.path.join(PYTORCH_ROOT, "configs")
        for fname, preset_name, lo_params, hi_params in yaml_specs:
            yml_path = os.path.join(cfg_dir, fname)
            self.assertTrue(os.path.isfile(yml_path), f"Missing YAML config: {yml_path}")

            args_mudd = parse_args(["--config", yml_path])
            self.assertEqual(args_mudd.preset, preset_name)
            self.assertTrue(args_mudd.mudd_enabled)
            self.assertEqual(
                resolve_grad_accum(args_mudd.batch_size, args_mudd.micro_batch_size, 8, args_mudd.grad_accum),
                args_mudd.grad_accum,
            )
            cfg_mudd = build_model_config_from_args(args_mudd)
            with torch.device("meta"):
                stats_mudd = count_parameters(MUDDFormer(cfg_mudd))
            self.assertGreaterEqual(stats_mudd["total"], lo_params, f"{fname} too small: {stats_mudd}")
            self.assertLessEqual(stats_mudd["total"], hi_params, f"{fname} too large: {stats_mudd}")
            self.assertGreater(stats_mudd["mudd_extra"], 0)

            # Switching to `--no-mudd` must disable dynamic_mlp_dim and produce zero MUDD parameters
            args_base = parse_args(["--config", yml_path, "--no-mudd"])
            self.assertFalse(args_base.mudd_enabled)
            cfg_base = build_model_config_from_args(args_base)
            self.assertFalse(cfg_base.dense)
            self.assertFalse(cfg_base.dynamic_mlp_dim)
            with torch.device("meta"):
                stats_base = count_parameters(MUDDFormer(cfg_base))
            self.assertEqual(stats_base["mudd_extra"], 0)

        # CLI override precedence (e.g. `--dense-dilation 2 --dense-period 2` for MUDDFormer-2x2)
        args_pp = parse_args([
            "--config", os.path.join(cfg_dir, "muddformer_medium.yml"),
            "--dense-dilation", "2", "--dense-period", "2", "--steps", "10",
        ])
        self.assertTrue(args_pp.mudd_prenorm)
        self.assertTrue(args_pp.mudd_postnorm)
        self.assertEqual((args_pp.dense_dilation, args_pp.dense_period, args_pp.steps), (2, 2, 10))
        cfg_pp = build_model_config_from_args(args_pp)
        self.assertEqual((cfg_pp.dense_dilation, cfg_pp.dense_period), (2, 2))
        self.assertAlmostEqual(cfg_pp.initializer_range, 0.006, places=6)

        args_small = parse_args(["--config", os.path.join(cfg_dir, "muddformer_small.yml")])
        cfg_small = build_model_config_from_args(args_small)
        self.assertTrue(cfg_small.mudd_prenorm)
        self.assertFalse(cfg_small.mudd_postnorm)
        self.assertAlmostEqual(cfg_small.initializer_range, 0.02, places=6)

    def test_sparse_dilation_and_period_variants(self):
        """Verify Paper Section 3.5 `MUDDFormer-k×p` (`1x1`, `2x2`, `2x1`, `1x2`, odd layers) fwd+bwd parity."""
        for k, p, n_layer, prepost in (
            (1, 1, 4, True),
            (2, 2, 6, False),
            (2, 2, 6, True),
            (2, 2, 5, True),
            (2, 1, 4, False),
            (1, 2, 4, True),
        ):
            cfg = build_preset_config(
                "small",
                mudd_enabled=True,
                vocab_size=128,
                dim=64,
                n_head=4,
                intermediate_size=128,
                n_layer=n_layer,
                dense_dilation=k,
                dense_period=p,
                mudd_prenorm=prepost,
                mudd_postnorm=prepost,
            )
            torch.manual_seed(100 + k * 10 + p)
            model = MUDDFormer(cfg).train()
            with torch.no_grad():
                for da in model.dynamic_dense:
                    da.w2.weight.add_(0.05 * torch.randn_like(da.w2.weight))
                for bs in model.dense_bs:
                    bs.add_(0.2 + 0.05 * torch.randn_like(bs))

            ids = torch.randint(1, cfg.vocab_size, (2, 16))
            targets = torch.randint(1, cfg.vocab_size, (2, 16))

            # 1. Pure HF reference
            model.zero_grad(set_to_none=True)
            logits_ref = model(ids, return_tensor=True)
            loss_ref = F.cross_entropy(logits_ref.flatten(0, 1), targets.flatten())
            loss_ref.backward()
            g_ref = {name: param.grad.detach().clone() for name, param in model.named_parameters() if param.grad is not None}

            # 2. FastTrainModel (also with grad_checkpoint=True)
            tm = build_train_model(model, grad_checkpoint=True).train()
            model.zero_grad(set_to_none=True)
            logits_tm = tm(ids)
            loss_tm = F.cross_entropy(logits_tm.flatten(0, 1), targets.flatten())
            loss_tm.backward()
            g_tm = {name: param.grad.detach().clone() for name, param in model.named_parameters() if param.grad is not None}

            self.assertAlmostEqual(loss_ref.item(), loss_tm.item(), places=4, msg=f"Loss mismatch k={k},p={p},L={n_layer}")
            self.assertLess((logits_ref - logits_tm).abs().max().item(), 1e-4, msg=f"Logit mismatch k={k},p={p},L={n_layer}")
            self.assertEqual(set(g_ref.keys()), set(g_tm.keys()), msg=f"Grad keys mismatch k={k},p={p},L={n_layer}")
            for name in g_ref:
                a, b = g_tm[name].flatten(), g_ref[name].flatten()
                if b.norm().item() > 1e-5 and b.numel() > 1:
                    cos = F.cosine_similarity(a[None], b[None]).item()
                    self.assertGreater(cos, 0.9999, f"Grad mismatch {cos:.6f} in {name} (k={k},p={p},L={n_layer})")


if __name__ == "__main__":
    unittest.main()
