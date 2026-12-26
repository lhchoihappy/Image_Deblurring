"""Aligners warp the sharp photo onto the blurred one. Injected into P100."""
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np


@dataclass
class Alignment:
    blurred: np.ndarray
    sharp: np.ndarray
    score: float  # correlation between the two images, 1.0 = perfect


class Aligner(Protocol):
    name: str

    def align(self, blurred: np.ndarray, sharp: np.ndarray) -> Alignment | None: ...


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / denom) if denom > 0 else 0.0


class IdentityAligner:
    name = "identity"

    def align(self, blurred, sharp):
        if blurred.shape != sharp.shape:
            return None
        return Alignment(blurred, sharp, correlation(blurred, sharp))


class OrbEccAligner:
    """ORB + RANSAC homography, refined with ECC, then crop and colour match."""

    name = "orb_ecc_homography"

    def align(self, blurred, sharp):
        gray_b, gray_s = _gray(blurred), _gray(sharp)
        h, w = gray_b.shape
        homography = self._coarse(gray_b, gray_s)
        if homography is None:
            return None
        warped = cv2.warpPerspective(sharp, homography, (w, h))
        valid = cv2.warpPerspective(np.ones(gray_s.shape, np.uint8), homography, (w, h),
                                    flags=cv2.INTER_NEAREST)
        warped, valid = self._refine(gray_b, warped, valid)

        valid = cv2.erode(valid, np.ones((3, 3), np.uint8))
        rect = _inner_rect(valid)
        if rect is None:
            return None
        y0, y1, x0, x1 = rect
        crop_b, crop_s = blurred[y0:y1, x0:x1], warped[y0:y1, x0:x1]
        crop_s = _match_colour(crop_s, crop_b)
        return Alignment(crop_b, crop_s, correlation(_gray(crop_b), _gray(crop_s)))

    def _coarse(self, gray_b, gray_s):
        orb = cv2.ORB_create(nfeatures=5000, fastThreshold=5)
        kp_s, des_s = orb.detectAndCompute(_u8(gray_s), None)
        kp_b, des_b = orb.detectAndCompute(_u8(gray_b), None)
        if des_s is None or des_b is None:
            return None
        matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(des_s, des_b)
        if len(matches) < 12:
            return None
        src = np.float32([kp_s[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst = np.float32([kp_b[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        cv2.setRNGSeed(0)
        homography, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        if homography is None or int(inliers.sum()) < 10:
            return None
        return homography

    def _refine(self, gray_b, warped, valid):
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
        try:
            _, matrix = cv2.findTransformECC(
                gray_b, _gray(warped), np.eye(3, dtype=np.float32),
                cv2.MOTION_HOMOGRAPHY, criteria, valid, 5)
        except cv2.error:
            return warped, valid  # keep the coarse result; the score will judge it
        h, w = gray_b.shape
        flags = cv2.WARP_INVERSE_MAP
        refined = cv2.warpPerspective(warped, matrix, (w, h), flags=cv2.INTER_LINEAR | flags)
        refined_valid = cv2.warpPerspective(valid, matrix, (w, h), flags=cv2.INTER_NEAREST | flags)
        before = correlation(gray_b, _gray(warped))
        after = correlation(gray_b, _gray(refined))
        return (refined, refined_valid) if after >= before else (warped, valid)


def _gray(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def _u8(image):
    return np.round(image * 255).astype(np.uint8)


def _inner_rect(valid):
    """Shrink from the worst edge until the rectangle has only valid pixels."""
    y0, x0 = 0, 0
    y1, x1 = valid.shape
    while y1 - y0 > 32 and x1 - x0 > 32:
        region = valid[y0:y1, x0:x1]
        edges = [region[0], region[-1], region[:, 0], region[:, -1]]
        bad = [1.0 - float(e.mean()) for e in edges]
        worst = int(np.argmax(bad))
        if bad[worst] == 0:
            return (y0, y1, x0, x1) if region.all() else None
        if worst == 0:
            y0 += 1
        elif worst == 1:
            y1 -= 1
        elif worst == 2:
            x0 += 1
        else:
            x1 -= 1
    return None


def _match_colour(source, target):
    mean_s, std_s = source.mean((0, 1)), source.std((0, 1))
    mean_t, std_t = target.mean((0, 1)), target.std((0, 1))
    gain = np.clip(std_t / np.maximum(std_s, 1e-6), 0.8, 1.25)
    return np.clip((source - mean_s) * gain + mean_t, 0, 1).astype(np.float32)
