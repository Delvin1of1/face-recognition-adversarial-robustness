"""
Comprehensive tests for Phase 0, Phase 1 (FGSM), and Phase 2 (Denoiser).

Uses 5+5=10 pairs for fast CPU execution (<30s total).
Each test catches a specific bug class from Phase 0/1 development.
"""

import pytest
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image


# ============================================================
# Helper functions (same as notebooks — tested here directly)
# ============================================================

def get_embedding(image, model, xform, device):
    img_tensor = xform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        embedding = model(img_tensor)
    return embedding.cpu().numpy().flatten()


def cosine_similarity_np(emb1, emb2):
    return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))


def tensor_to_pil(tensor):
    tensor = torch.clamp(tensor * 0.5 + 0.5, 0, 1)
    img_array = (tensor.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    return Image.fromarray(img_array)


def fgsm_attack(model, img1_pil, img2_pil, label, epsilon, xform, device):
    """FGSM attack with corrected loss direction."""
    img1_tensor = xform(img1_pil).unsqueeze(0).to(device)
    with torch.no_grad():
        emb1 = model(img1_tensor)

    img2_tensor = xform(img2_pil).unsqueeze(0).to(device)
    img2_tensor.requires_grad = True

    emb2 = model(img2_tensor)
    cos_sim = F.cosine_similarity(emb1, emb2, dim=1)

    # Corrected direction: maximize this loss via gradient ascent
    if label == 1:
        loss = -cos_sim.mean()   # Same-person: decrease similarity
    else:
        loss = cos_sim.mean()    # Different-person: increase similarity

    model.zero_grad()
    loss.backward()

    grad_sign = img2_tensor.grad.sign()
    img2_adv_tensor = torch.clamp(
        img2_tensor + epsilon * grad_sign, -1.0, 1.0
    ).detach()

    with torch.no_grad():
        emb2_adv = model(img2_adv_tensor)
        adv_sim = F.cosine_similarity(emb1, emb2_adv, dim=1).item()

    img2_adv_pil = tensor_to_pil(img2_adv_tensor.squeeze(0))
    perturbation = (img2_adv_tensor - img2_tensor).detach().squeeze(0).cpu().numpy()

    return img2_adv_pil, perturbation, cos_sim.item(), adv_sim


# ============================================================
# PHASE 0: Data Loading & Baseline
# ============================================================

class TestPhase0DataLoading:
    """Prevents: data imbalance bug (only same-person pairs)."""

    def test_dataset_balance(self, small_balanced_dataset):
        _, targets = small_balanced_dataset
        num_same = (targets == 1).sum()
        num_diff = (targets == 0).sum()
        assert num_same == 5, f"Expected 5 same-person pairs, got {num_same}"
        assert num_diff == 5, f"Expected 5 different-person pairs, got {num_diff}"

    def test_dataset_total_count(self, small_balanced_dataset):
        pairs, targets = small_balanced_dataset
        assert len(pairs) == 10
        assert len(targets) == 10

    def test_pil_conversion(self, pil_pairs):
        for img1, img2, label in pil_pairs:
            assert isinstance(img1, Image.Image)
            assert isinstance(img2, Image.Image)
            assert img1.mode == 'RGB'
            assert img2.mode == 'RGB'


class TestPhase0Embeddings:
    """Prevents: tensor/numpy confusion, wrong embedding shape."""

    def test_embedding_dimension(self, facenet_model, face_transform, pil_pairs, device):
        img1, _, _ = pil_pairs[0]
        emb = get_embedding(img1, facenet_model, face_transform, device)
        assert emb.shape == (512,), f"Expected (512,), got {emb.shape}"

    def test_cosine_similarity_range(self, facenet_model, face_transform, pil_pairs, device):
        for img1, img2, _ in pil_pairs:
            emb1 = get_embedding(img1, facenet_model, face_transform, device)
            emb2 = get_embedding(img2, facenet_model, face_transform, device)
            sim = cosine_similarity_np(emb1, emb2)
            assert -1.0 <= sim <= 1.0, f"Similarity {sim} out of range"

    def test_same_person_higher_similarity(
        self, facenet_model, face_transform, pil_pairs, device
    ):
        same_sims, diff_sims = [], []
        for img1, img2, label in pil_pairs:
            emb1 = get_embedding(img1, facenet_model, face_transform, device)
            emb2 = get_embedding(img2, facenet_model, face_transform, device)
            sim = cosine_similarity_np(emb1, emb2)
            if label == 1:
                same_sims.append(sim)
            else:
                diff_sims.append(sim)
        assert np.mean(same_sims) > np.mean(diff_sims), (
            f"Same mean {np.mean(same_sims):.4f} should be > diff mean {np.mean(diff_sims):.4f}"
        )


# ============================================================
# PHASE 1: FGSM Attack
# ============================================================

class TestPhase1FGSMDirection:
    """Prevents: reversed FGSM loss direction (the #1 bug from Phase 1)."""

    def test_same_person_similarity_decreases(
        self, facenet_model, face_transform, pil_pairs, device
    ):
        eps = 0.1
        for img1, img2, label in pil_pairs:
            if label != 1:
                continue
            _, _, orig_sim, adv_sim = fgsm_attack(
                facenet_model, img1, img2, label, eps, face_transform, device
            )
            assert adv_sim < orig_sim, (
                f"Same-person: adv_sim ({adv_sim:.4f}) should be < orig_sim ({orig_sim:.4f})"
            )

    def test_different_person_similarity_increases(
        self, facenet_model, face_transform, pil_pairs, device
    ):
        eps = 0.1
        for img1, img2, label in pil_pairs:
            if label != 0:
                continue
            _, _, orig_sim, adv_sim = fgsm_attack(
                facenet_model, img1, img2, label, eps, face_transform, device
            )
            assert adv_sim > orig_sim, (
                f"Diff-person: adv_sim ({adv_sim:.4f}) should be > orig_sim ({orig_sim:.4f})"
            )


class TestPhase1FGSMBounds:
    """Prevents: missing .detach(), unbounded perturbation, invalid output."""

    def test_perturbation_bounded_by_epsilon(
        self, facenet_model, face_transform, pil_pairs, device
    ):
        eps = 0.05
        img1, img2, label = pil_pairs[0]
        _, perturbation, _, _ = fgsm_attack(
            facenet_model, img1, img2, label, eps, face_transform, device
        )
        max_pert = np.abs(perturbation).max()
        assert max_pert <= eps + 1e-6, (
            f"Max perturbation {max_pert:.6f} exceeds epsilon {eps}"
        )

    def test_adversarial_image_valid_pil(
        self, facenet_model, face_transform, pil_pairs, device
    ):
        img1, img2, label = pil_pairs[0]
        adv_pil, _, _, _ = fgsm_attack(
            facenet_model, img1, img2, label, 0.1, face_transform, device
        )
        assert isinstance(adv_pil, Image.Image)
        assert adv_pil.mode == 'RGB'
        assert adv_pil.size == (160, 160)

    def test_zero_epsilon_no_change(
        self, facenet_model, face_transform, pil_pairs, device
    ):
        img1, img2, label = pil_pairs[0]
        _, _, orig_sim, adv_sim = fgsm_attack(
            facenet_model, img1, img2, label, 0.0, face_transform, device
        )
        assert abs(orig_sim - adv_sim) < 1e-4, (
            f"At eps=0, sims should match: {orig_sim:.6f} vs {adv_sim:.6f}"
        )

    def test_adv_tensor_is_detached(
        self, facenet_model, face_transform, pil_pairs, device
    ):
        """Prevents: 'Can't call numpy() on Tensor that requires grad'."""
        img1, img2, label = pil_pairs[0]
        _, perturbation, _, _ = fgsm_attack(
            facenet_model, img1, img2, label, 0.1, face_transform, device
        )
        assert isinstance(perturbation, np.ndarray)
        _ = perturbation.copy()  # would fail if still a grad tensor


class TestPhase1ASR:
    """Prevents: empty result arrays, wrong ASR logic."""

    def test_asr_positive_for_nonzero_epsilon(
        self, facenet_model, face_transform, pil_pairs, optimal_threshold, device
    ):
        eps = 0.1
        successes = 0
        for img1, img2, label in pil_pairs:
            _, _, orig_sim, adv_sim = fgsm_attack(
                facenet_model, img1, img2, label, eps, face_transform, device
            )
            pred_clean = int(orig_sim > optimal_threshold)
            pred_adv = int(adv_sim > optimal_threshold)
            if label == 1 and pred_clean == 1 and pred_adv == 0:
                successes += 1
            elif label == 0 and pred_clean == 0 and pred_adv == 1:
                successes += 1
        asr = successes / len(pil_pairs)
        assert asr > 0.0, f"ASR should be > 0 at eps=0.1, got {asr}"


# ============================================================
# PHASE 2: Denoiser Architecture
# ============================================================

class TestPhase2DenoiserArchitecture:
    """Prevents: shape mismatches, output range violations, oversized model."""

    def test_denoiser_output_shape(self, device):
        from tests.denoiser import LightweightDenoiser
        model = LightweightDenoiser().to(device)
        x = torch.randn(2, 3, 160, 160).to(device)
        with torch.no_grad():
            y = model(x)
        assert y.shape == x.shape, f"Expected {x.shape}, got {y.shape}"

    def test_denoiser_output_range(self, device):
        from tests.denoiser import LightweightDenoiser
        model = LightweightDenoiser().to(device)
        x = torch.randn(2, 3, 160, 160).clamp(-1, 1).to(device)
        with torch.no_grad():
            y = model(x)
        assert y.min() >= -1.0 - 1e-6, f"Output min {y.min():.4f} below -1"
        assert y.max() <= 1.0 + 1e-6, f"Output max {y.max():.4f} above 1"

    def test_denoiser_parameter_count(self, device):
        from tests.denoiser import LightweightDenoiser
        model = LightweightDenoiser().to(device)
        n_params = sum(p.numel() for p in model.parameters())
        assert n_params < 1_000_000, (
            f"Denoiser has {n_params:,} params, should be < 1M for CPU training"
        )


# ============================================================
# PHASE 4: Attack Validation & Defense Baselines
# ============================================================

class TestPhase4AttackValidation:
    """Validates FGSM attack integrity: gradient flow and L_inf bounds."""

    def test_gradient_nonzero(
        self, facenet_model, face_transform, pil_pairs, device
    ):
        """FGSM gradient must be non-zero for all pairs."""
        eps = 0.05
        for img1, img2, label in pil_pairs:
            img2_tensor = face_transform(img2).unsqueeze(0).to(device)
            img2_tensor.requires_grad = True

            img1_tensor = face_transform(img1).unsqueeze(0).to(device)
            with torch.no_grad():
                emb1 = facenet_model(img1_tensor)

            emb2 = facenet_model(img2_tensor)
            cos_sim = F.cosine_similarity(emb1, emb2, dim=1)
            loss = -cos_sim.mean() if label == 1 else cos_sim.mean()
            facenet_model.zero_grad()
            loss.backward()

            assert img2_tensor.grad.abs().sum().item() > 0, (
                "Gradient is zero — FGSM has no signal"
            )

    def test_linf_within_budget(
        self, facenet_model, face_transform, pil_pairs, device
    ):
        """Perturbation L_inf norm must not exceed epsilon."""
        eps = 0.05
        img1, img2, label = pil_pairs[0]
        _, perturbation, _, _ = fgsm_attack(
            facenet_model, img1, img2, label, eps, face_transform, device
        )
        max_pert = np.abs(perturbation).max()
        assert max_pert <= eps + 1e-6, (
            f"L_inf norm {max_pert:.6f} exceeds budget {eps}"
        )

    def test_asr_increases_with_epsilon(
        self, facenet_model, face_transform, pil_pairs, optimal_threshold, device
    ):
        """ASR at eps=0.1 should be >= ASR at eps=0.01."""
        asr_values = {}
        for eps in [0.01, 0.1]:
            successes = 0
            eligible = 0
            for img1, img2, label in pil_pairs:
                _, _, orig_sim, adv_sim = fgsm_attack(
                    facenet_model, img1, img2, label, eps, face_transform, device
                )
                pred_clean = int(orig_sim > optimal_threshold)
                pred_adv = int(adv_sim > optimal_threshold)
                if label == 1 and pred_clean == 1:
                    eligible += 1
                    if pred_adv == 0:
                        successes += 1
                elif label == 0 and pred_clean == 0:
                    eligible += 1
                    if pred_adv == 1:
                        successes += 1
            asr_values[eps] = successes / eligible if eligible > 0 else 0.0

        assert asr_values[0.1] >= asr_values[0.01], (
            f"ASR should increase: eps=0.01 ({asr_values[0.01]:.2f}) "
            f"> eps=0.1 ({asr_values[0.1]:.2f})"
        )


class TestPhase4DefenseBaselines:
    """Validates all defense functions return valid PIL images."""

    def test_defense_returns_valid_pil(self, pil_pairs):
        """All 6 defense functions should return valid PIL images."""
        import io
        from PIL import ImageFilter

        img1, img2, label = pil_pairs[0]
        # Resize to 160x160 to match pipeline
        img2_resized = img2.resize((160, 160))

        defenses = {
            'no_defense': lambda img: img,
            'jpeg_75': lambda img: Image.open(
                io.BytesIO(
                    (buf := io.BytesIO(), img.save(buf, format='JPEG', quality=75),
                     buf.seek(0), buf)[-1].read()
                )
            ).convert('RGB'),
            'gaussian_blur': lambda img: img.filter(ImageFilter.GaussianBlur(radius=1.0)),
            'median_filter': lambda img: img.filter(ImageFilter.MedianFilter(size=3)),
            'bit_depth_4': lambda img: Image.fromarray(
                np.clip((np.array(img) // 16) * 16 + 8, 0, 255).astype(np.uint8)
            ),
        }

        for name, fn in defenses.items():
            result = fn(img2_resized)
            assert isinstance(result, Image.Image), f"{name} did not return PIL Image"
            assert result.mode == 'RGB', f"{name} did not return RGB image"

    def test_defense_preserves_image_size(self, pil_pairs):
        """Defense functions should not change image dimensions."""
        from PIL import ImageFilter

        img1, img2, label = pil_pairs[0]
        img2_resized = img2.resize((160, 160))
        original_size = img2_resized.size

        defenses = [
            lambda img: img.filter(ImageFilter.GaussianBlur(radius=1.0)),
            lambda img: img.filter(ImageFilter.MedianFilter(size=3)),
            lambda img: Image.fromarray(
                np.clip((np.array(img) // 16) * 16 + 8, 0, 255).astype(np.uint8)
            ),
        ]

        for fn in defenses:
            result = fn(img2_resized)
            assert result.size == original_size, (
                f"Defense changed size from {original_size} to {result.size}"
            )
