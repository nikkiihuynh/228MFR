"""Image preprocessing: cropping and alignment"""

# region: imports
import numpy as np

from PIL import Image, ImageOps
# endregion

def make_aligner(mode: str, device: str):
    """Optional five-point MTCNN similarity alignment; no detection fallback.

    MTCNN detection alone is not alignment: eyes/nose/mouth landmarks are fitted
    to a standard 112x112 face template with a rotation+scale+translation.
    """
    
    if mode != "mtcnn":
        return None
    
    try:
        from facenet_pytorch import MTCNN
    except ImportError as exc:
        raise RuntimeError("MTCNN mode needs torch, torchvision and facenet-pytorch; see README") from exc
    
    return MTCNN(keep_all=True, device=device)


def similarity_align(image: Image.Image, landmarks: np.ndarray) -> Image.Image:
    """Fit an orientation-preserving similarity transform via SVD (Umeyama).

    Pillow needs the inverse output-to-input affine map. Reject degenerate
    landmark geometry instead of manufacturing an aligned crop.
    """
    
    source = np.asarray(landmarks, dtype=np.float64)
    target = np.array([[38.2946, 51.6963], 
                       [73.5318, 51.5014], 
                       [56.0252, 71.7366],
                       [41.5493, 92.3655], 
                       [70.7299, 92.2041]], 
                       dtype=np.float64)
    
    source_mean, target_mean = source.mean(0), target.mean(0)
    x = source - source_mean
    y = target - target_mean
    variance = float((x * x).sum() / len(x))
    
    if variance < 1e-10 or not np.isfinite(source).all():
        raise ValueError("degenerate_face_landmarks")
    
    u, singular, vt = np.linalg.svd(y.T @ x / len(x))
    
    correction = np.eye(2)
    correction[-1, -1] = np.linalg.det(u @ vt)
    rotation = u @ correction @ vt
    scale = float((singular * np.diag(correction)).sum() / variance)
    
    matrix = np.eye(3)
    matrix[:2, :2] = scale * rotation
    matrix[:2, 2] = target_mean - matrix[:2, :2] @ source_mean
    
    inverse = np.linalg.inv(matrix)
    
    return image.transform((112, 112), Image.Transform.AFFINE, tuple(inverse[:2].ravel()), Image.Resampling.BICUBIC)


def preprocess_image(image: Image.Image, mode: str, aligner, multiple_faces: str) -> tuple[Image.Image, dict]:
    """Return RGB 112x112 and auditable transformation metadata.

    pad: aspect-preserving letterbox, no alignment claim.
    prealigned: require 112x112 input and trust documented prior alignment.
    mtcnn: detect + five-point alignment; reject failures/multiple faces by default.
    """
    
    meta = {"face_count": None, 
            "face_confidence": None}
    
    # Prealigned: the images have already passed the alignment stage.

    if mode == "prealigned":
    
        if image.size != (112, 112):
            raise ValueError("prealigned_input_must_be_112x112")
    
        return image, meta
    
    # Pad: the images will only be padded, not aligned.

    if mode == "pad":
        return ImageOps.pad(image, (112, 112), method=Image.Resampling.LANCZOS, color=(0, 0, 0)), meta

    # MTCNN: the images will be aligned using MTCNN face detection and alignment.
    
    boxes, probs, landmarks = aligner.detect(image, landmarks=True)
    
    if boxes is None or len(boxes) == 0:
        raise ValueError("face_not_detected")
    
    if len(boxes) > 1 and multiple_faces == "reject":
        raise ValueError("multiple_faces_detected")
    
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    index = int(np.argmax(area))
    
    if not np.isfinite(probs[index]) or probs[index] < 0.9:
        raise ValueError("face_confidence_below_0.9")
    
    meta = {"face_count": int(len(boxes)), "face_confidence": float(probs[index])}
    
    return similarity_align(image, landmarks[index]), meta