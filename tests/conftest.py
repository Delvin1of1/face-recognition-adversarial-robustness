"""
Shared pytest fixtures for UBRise adversarial face recognition tests.

Fixtures load FaceNet, LFW data, and common transforms ONCE per session.
Small pair counts (5+5=10) are used for fast CPU execution (<30s).

LFW loading uses a robust fallback chain:
  1. Cached LFW in project data/ dir (from notebook runs)
  2. Alternate cache dir from LFW_DATA_HOME env var
  3. Download from sklearn (creates cache for next time)
  4. Embedded tiny subset (10 real LFW pairs in tests/fixtures/lfw_tiny.npz)
"""

import os
import pytest
import torch
import numpy as np
from torchvision import transforms
from facenet_pytorch import InceptionResnetV1
from PIL import Image
from pathlib import Path
from types import SimpleNamespace

TEST_NUM_SAME = 5
TEST_NUM_DIFF = 5

FIXTURES_DIR = Path(__file__).parent / 'fixtures'


def _load_embedded_subset():
    """
    Load the embedded 10-pair LFW subset (5 same + 5 different).
    These are real face images saved as a compressed .npz (~800KB).
    Always available — no network needed.

    The embedded file only has 10 pairs (not the full 1000), so we
    construct a SimpleNamespace that mimics sklearn's full LFW structure:
    pairs[0:5] = same-person, pairs[5:10] = different-person.
    To work with the balanced indexing logic (indices 0-499 = same,
    500-999 = different), we pad the arrays so same-person pairs sit
    at indices 0-4 and different-person pairs sit at indices 500-504.
    """
    npz_path = FIXTURES_DIR / 'lfw_tiny.npz'
    data = np.load(str(npz_path))
    pairs = data['pairs']     # (10, 2, 125, 94, 3)
    targets = data['targets']  # (10,) — first 5 are 1, last 5 are 0

    # Pad to 1000 slots so index-based selection (0-499 same, 500-999 diff) works
    padded_pairs = np.zeros((1000, 2, 125, 94, 3), dtype=pairs.dtype)
    padded_targets = np.zeros(1000, dtype=targets.dtype)

    # Place same-person pairs at indices 0-4, different at 500-504
    same_mask = targets == 1
    diff_mask = targets == 0
    same_pairs = pairs[same_mask]
    diff_pairs = pairs[diff_mask]

    padded_pairs[:len(same_pairs)] = same_pairs
    padded_targets[:len(same_pairs)] = 1
    padded_pairs[500:500 + len(diff_pairs)] = diff_pairs
    padded_targets[500:500 + len(diff_pairs)] = 0

    return SimpleNamespace(
        pairs=padded_pairs,
        target=padded_targets,
        target_names=np.array([f"person_{i}" for i in range(1000)]),
    )


def _load_lfw_data():
    """
    Robust LFW loading with fallback chain.
    Returns (data, source_description) tuple.
    """
    from sklearn.datasets import fetch_lfw_pairs

    project_data = Path(__file__).parent.parent / 'data'

    # 1. Try cached LFW in project data/ dir
    try:
        data = fetch_lfw_pairs(
            subset='test', color=True, resize=1.0,
            data_home=str(project_data),
            download_if_missing=False
        )
        return data, f"cached in {project_data}"
    except Exception:
        pass

    # 2. Try LFW_DATA_HOME env var
    env_home = os.environ.get('LFW_DATA_HOME')
    if env_home:
        try:
            data = fetch_lfw_pairs(
                subset='test', color=True, resize=1.0,
                data_home=env_home,
                download_if_missing=False
            )
            return data, f"LFW_DATA_HOME={env_home}"
        except Exception:
            pass

    # 3. Try downloading (caches in project data/ for next time)
    try:
        data = fetch_lfw_pairs(
            subset='test', color=True, resize=1.0,
            data_home=str(project_data),
            download_if_missing=True
        )
        return data, "downloaded fresh"
    except Exception:
        pass

    # 4. Embedded tiny subset — real face images, always available
    try:
        data = _load_embedded_subset()
        return data, "embedded subset (tests/fixtures/lfw_tiny.npz)"
    except Exception as e:
        pytest.fail(f"All LFW loading strategies failed. Last error: {e}")


@pytest.fixture(scope="session")
def device():
    return torch.device('cpu')


@pytest.fixture(scope="session")
def facenet_model(device):
    """Load FaceNet model once per test session."""
    model = InceptionResnetV1(
        pretrained='vggface2',
        classify=False,
        device=device
    ).eval()
    for param in model.parameters():
        param.requires_grad = False
    return model


@pytest.fixture(scope="session")
def face_transform():
    return transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])


@pytest.fixture(scope="session")
def lfw_data():
    """Load LFW test set with robust fallback chain."""
    data, source = _load_lfw_data()
    print(f"\n[conftest] LFW source: {source}")
    print(f"[conftest] Pairs: {len(data.pairs)}, Targets: {len(data.target)}")
    return data


@pytest.fixture(scope="session")
def small_balanced_dataset(lfw_data):
    """5 same + 5 different = 10 balanced pairs for fast testing."""
    same_indices = np.arange(0, 500)[:TEST_NUM_SAME]
    diff_indices = np.arange(500, 1000)[:TEST_NUM_DIFF]
    balanced_indices = np.concatenate([same_indices, diff_indices])
    pairs = lfw_data.pairs[balanced_indices]
    targets = lfw_data.target[balanced_indices]
    return pairs, targets


@pytest.fixture(scope="session")
def pil_pairs(small_balanced_dataset):
    """Convert numpy pairs to (img1_pil, img2_pil, label) tuples."""
    pairs, targets = small_balanced_dataset
    result = []
    for i in range(len(pairs)):
        pair = pairs[i]
        label = targets[i]
        img1_data = pair[0]
        img2_data = pair[1]
        if img1_data.max() <= 1.0:
            img1_data = (img1_data * 255).astype(np.uint8)
            img2_data = (img2_data * 255).astype(np.uint8)
        else:
            img1_data = img1_data.astype(np.uint8)
            img2_data = img2_data.astype(np.uint8)
        result.append((Image.fromarray(img1_data), Image.fromarray(img2_data), label))
    return result


@pytest.fixture(scope="session")
def optimal_threshold():
    """Optimal threshold from Phase 1 corrected baseline."""
    return 0.4191
