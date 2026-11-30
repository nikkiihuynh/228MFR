"""Baseline embeddings: pretrained MaskInv IResNet-100 embedding extraction"""

# region: imports
import importlib.util
import pandas as pd

from sklearn.decomposition import PCA
from utils import *
# endregion

def load_maskinv(args) -> tuple[Any, dict]:
    """Import the requested repository's iresnet100 and strictly load its weights.

    No upstream training scripts are executed; the network is frozen. Evaluation
    on this dataset is a transfer baseline, not a reproduction of paper results.
    The model's own embedding size and checkpoint compatibility are validated.
    """
    
    if args.repo is None or args.checkpoint is None:
        raise ValueError("maskinv needs --repo and --checkpoint; see README for model downloads")
    
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install PyTorch to run the requested MaskInv baseline") from exc
    
    repo = args.repo.resolve()
    backbone_file = repo / "backbones" / "iresnet.py"
    
    if not backbone_file.is_file():
        raise ValueError(f"Expected upstream backbones/iresnet.py at {repo}")
    
    # Load only the backbone file: importing backbones/__init__ can pull unrelated deps.
    specification = importlib.util.spec_from_file_location("checkpoint_maskinv_iresnet", backbone_file)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    
    configure_torch(args.seed, args.torch_threads)
    
    model = module.iresnet100(num_features=512)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    
    if isinstance(state, dict):
        for key in ("state_dict", "backbone", "model"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    
    if not isinstance(state, dict):
        raise ValueError("Expected a tensor state dictionary; do not supply a serialized full module")
    
    state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval().to(args.device)
    
    #return model, {"method": "MaskInv frozen IResNet-100 + cosine similarity", "upstream": git_state(repo),
    return model, {"method": f"{getattr(args, 'model_name', 'MaskInv')} frozen IResNet-100 + cosine similarity",
                   "backbone_sha256": sha256_file(backbone_file), "checkpoint_sha256": sha256_file(args.checkpoint),
                   "checkpoint_name": args.checkpoint.name, "alignment": args.alignment,
                   "normalization": args.normalization, "channel_order": args.channel_order,
                   "flip_test": args.flip_test, "device": args.device,
                   "training": "none: pretrained model evaluation; threshold fitted on calibration identities"}


def normalize_embeddings(array: np.ndarray) -> np.ndarray:
    """Normalize robustly; zero/nonfinite embeddings are errors, never valid faces."""
    
    if not np.isfinite(array).all():
        raise ValueError("Embedding contains NaN or Infinity")
    
    lengths = np.linalg.norm(array, axis=1, keepdims=True)
    
    if (lengths < 1e-12).any():
        raise ValueError("Zero embedding encountered")
    
    return array / lengths


def torch_input(images: np.ndarray, normalization: str, channel_order: str) -> np.ndarray:
    """Explicit color/normalization contract; compare with your checkpoint evaluator.

    Standard ArcFace-style transform is (RGB/255 - .5)/.5. Legacy evaluators may
    use (RGB - 127.5)/128; both are selectable and recorded, never mixed silently.
    """
    array = images.astype(np.float32)
    
    if channel_order == "BGR":
        array = array[..., ::-1]
    
    array = array / 127.5 - 1.0 if normalization == "half" else (array - 127.5) / 128.0
    
    return np.ascontiguousarray(array.transpose(0, 3, 1, 2))


def maskinv_embeddings(frame: pd.DataFrame, out: Path, args) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Batch only calibration/test images to avoid needless 90k-image CNN inference."""
    
    model, provenance = load_maskinv(args)
    
    import torch
    
    selected = frame[frame.split.isin(["calibration", "test"])].reset_index(drop=True)
    vectors = []
    
    with torch.inference_mode():
    
        for start in range(0, len(selected), args.batch_size):
    
            batch = selected.iloc[start:start + args.batch_size]
            images = []
    
            for row in batch.itertuples():
    
                with Image.open(args.cache_root / row.processed_path) as image:
                    images.append(np.asarray(image.convert("RGB")))
    
            tensor = torch.from_numpy(torch_input(np.stack(images), args.normalization, args.channel_order)).to(args.device)
            embeddings = model(tensor)
    
            if args.flip_test:
                embeddings = embeddings + model(torch.flip(tensor, dims=[3]))
    
            vectors.append(embeddings.float().cpu().numpy())
            LOGGER.info("Embedded %d/%d verification images", min(start + args.batch_size, len(selected)), len(selected))
    
    return selected, normalize_embeddings(np.concatenate(vectors)), provenance


# PCA baseline in case low resources to run MaskInv
def pixel_pca_embeddings(frame: pd.DataFrame, out: Path, args) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Optional small sanity baseline; never presented as the requested KD model.

    Fit PCA only on retained training identities, cap memory through fixed-seed
    sampling, and transform held-out images. Gray 32x32 features need no external
    model weights, enabling an end-to-end pipeline check without a GPU.
    """
    
    train = frame[frame.split == "train"]
    
    if len(train) < 3:
        raise ValueError("Pixel/PCA sanity baseline needs >=3 retained training images")
    
    train = train.sample(min(len(train), args.pca_fit_cap), random_state=args.seed)
    selected = frame[frame.split.isin(["calibration", "test"])].reset_index(drop=True)
    
    def pixels(rows):
        result = []
    
        for row in rows.itertuples():
            with Image.open(args.cache_root / row.processed_path) as image:
                result.append(np.asarray(image.convert("L").resize((32, 32)), dtype=np.float32).ravel() / 255.0)
        
        return np.stack(result)
    
    x_train = pixels(train)
    components = min(args.pca_components, len(train) - 1, x_train.shape[1])
    
    pca = PCA(n_components=components, svd_solver="randomized", random_state=args.seed)
    pca.fit(x_train)
    
    embeddings = normalize_embeddings(pca.transform(pixels(selected)))
    np.savez_compressed(out / "pca_fit.npz", 
                        components=pca.components_, 
                        mean=pca.mean_, 
                        explained_variance_ratio=pca.explained_variance_ratio_)
    
    train[["sample_id", "identity"]].to_csv(out / "pca_training_sample.csv", index=False)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(np.arange(1, components + 1), cumulative, marker="o", markersize=3)
    ax.set(title="Train-only pixel PCA reduction", 
           xlabel="Principal components", 
           ylabel="Cumulative explained variance")
    save_figure(fig, 
                out / "figures", 
                "08_pca_variance", 
                "PCA is fitted only on retained training identities; the variance curve documents the optional pixel sanity baseline's reduction.")
    
    return selected, embeddings, {"method": "pixel-PCA sanity baseline (NOT MaskInv)", 
                                  "pca_components": components,
                                  "train_fit_images": len(train), 
                                  "train_identity_count": int(train.identity.nunique()),
                                  "training": "train-only unsupervised PCA; calibration-only threshold fitting"}


