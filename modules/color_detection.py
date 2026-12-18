import cv2
import numpy as np


class ColorDetector:

    colors = {
        "black": [0, 0, 0],
        "white": [255, 255, 255],
        "gray": [102, 102, 102],
        "maroon": [140, 0, 0],
        "red": [255, 0, 0],
        "orange": [255, 85, 0],
        "yellow": [255, 170, 0],
        "green": [0, 255, 0],
        "aqua": [0, 255, 242],
        "blue": [0, 85, 255],
        "purple": [102, 0, 255],
        "pink": [255, 0, 255],
        "brown": [139, 90, 43],
    }

    _ANIMAL_CLASSES = {
        "bird", "cat", "dog", "horse", "sheep", "cow", "elephant",
        "bear", "zebra", "giraffe",
    }

    @staticmethod
    def nearest_color(color):
        """
        Map an RGB triple to the nearest named palette color.
        """
        wrapper = np.uint8([[list(np.clip(color, 0, 255))]])
        hsv = cv2.cvtColor(wrapper, cv2.COLOR_RGB2HSV)[0, 0]
        h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
        chroma = int(np.max(color) - np.min(color))

        if v < 35:
            return ColorDetector.colors["black"]
        if chroma < 18 or s < 28:
            if v > 205:
                return ColorDetector.colors["white"]
            if v < 80:
                return ColorDetector.colors["black"]
            return ColorDetector.colors["gray"]
        if s < 55 and v < 110 and chroma < 40:
            return ColorDetector.colors["gray"]

        # Dusty warm neutrals (elephants, dirt-tinted animals).
        if 5 <= h <= 30 and s < 95 and v < 125 and chroma < 55:
            return ColorDetector.colors["brown"] if chroma >= 28 and s >= 55 else ColorDetector.colors["gray"]

        # Bright warm tones around OpenCV hue 3-20 are orange shirts / discs, not red.
        if h <= 2 or h >= 170:
            return ColorDetector.colors["maroon"] if v < 110 else ColorDetector.colors["red"]
        if h <= 22:
            if v < 90 and s > 100:
                return ColorDetector.colors["maroon"]
            return ColorDetector.colors["orange"]
        if h <= 34:
            return ColorDetector.colors["yellow"]
        if h <= 85:
            return ColorDetector.colors["green"]
        if h <= 100:
            return ColorDetector.colors["aqua"]
        if h <= 132:
            return ColorDetector.colors["blue"]
        if h <= 155:
            return ColorDetector.colors["purple"]
        return ColorDetector.colors["pink"]

    @staticmethod
    def _name_from_rgb(color):
        named = ColorDetector.nearest_color(color)
        for key, value in ColorDetector.colors.items():
            if np.array_equal(value, named):
                return key
        return "black"

    @staticmethod
    def _resize(image, max_side=160):
        height, width = image.shape[:2]
        if max(height, width) <= max_side:
            return image
        scale = max_side / float(max(height, width))
        return cv2.resize(
            image,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )

    @staticmethod
    def _focus_region(image, classname=None):
        height, width = image.shape[:2]
        if height < 8 or width < 8:
            return image
        name = (classname or "").lower()
        if name == "person":
            y0, y1 = int(height * 0.14), int(height * 0.46)
            x0, x1 = int(width * 0.20), int(width * 0.80)
        elif name in ColorDetector._ANIMAL_CLASSES:
            y0, y1 = int(height * 0.18), int(height * 0.78)
            x0, x1 = int(width * 0.18), int(width * 0.82)
        else:
            y0, y1 = int(height * 0.15), int(height * 0.85)
            x0, x1 = int(width * 0.15), int(width * 0.85)
        crop = image[max(0, y0):max(y0 + 1, y1), max(0, x0):max(x0 + 1, x1)]
        return crop if crop.size else image

    @staticmethod
    def _skin_mask(h, s, v):
        return ((h <= 25) | (h >= 170)) & (s >= 30) & (s <= 170) & (v >= 60) & (v <= 230)

    @staticmethod
    def _foliage_mask(h, s, v):
        grass = (h >= 35) & (h <= 90) & (s >= 35) & (v >= 35)
        leaves = (h >= 20) & (h <= 40) & (s >= 45) & (v >= 40) & (v <= 210)
        return grass | leaves

    @staticmethod
    def _ground_reference(image):
        height = image.shape[0]
        strip = image[int(height * 0.72):, :, :].reshape(-1, 3).astype(np.float32)
        if len(strip) == 0:
            return None
        return np.median(strip, axis=0)

    @staticmethod
    def _border_background(image):
        height, width = image.shape[:2]
        band = max(2, min(height, width) // 8)
        border = np.concatenate(
            [
                image[:band].reshape(-1, 3),
                image[-band:].reshape(-1, 3),
                image[:, :band].reshape(-1, 3),
                image[:, -band:].reshape(-1, 3),
            ],
            axis=0,
        ).astype(np.float32)
        return np.median(border, axis=0)

    @staticmethod
    def _filtered_pixels(image, classname=None):
        full = ColorDetector._resize(image)
        region = ColorDetector._focus_region(full, classname)
        pixels = region.reshape(-1, 3).astype(np.float32)
        hsv = cv2.cvtColor(region, cv2.COLOR_RGB2HSV).reshape(-1, 3)
        h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
        chroma = pixels.max(axis=1) - pixels.min(axis=1)
        name = (classname or "").lower()

        mask = v > 25
        if name == "person":
            mask &= ~ColorDetector._skin_mask(h, s, v)
            mask &= ~ColorDetector._foliage_mask(h, s, v)
            ground = ColorDetector._ground_reference(full)
            if ground is not None:
                dist = np.linalg.norm(pixels - ground, axis=1)
                mask &= dist >= max(16.0, float(np.percentile(dist, 30)))
        elif name in ColorDetector._ANIMAL_CLASSES:
            mask &= ~ColorDetector._foliage_mask(h, s, v)
            mask &= v < 215
            background = ColorDetector._border_background(full)
            dist = np.linalg.norm(pixels - background, axis=1)
            mask &= dist >= max(10.0, float(np.percentile(dist, 25)))
        else:
            background = ColorDetector._border_background(full)
            dist = np.linalg.norm(pixels - background, axis=1)
            mask &= dist >= max(12.0, float(np.percentile(dist, 30)))

        if int(mask.sum()) < 20:
            mask = v > 25
            if name == "person":
                mask &= ~ColorDetector._skin_mask(h, s, v)
                mask &= ~((h >= 35) & (h <= 85) & (s >= 40))

        return pixels[mask], hsv[mask], chroma[mask]

    @staticmethod
    def _vote_color(pixels, hsv, chroma, classname=None):
        if len(pixels) == 0:
            return "black"

        name = (classname or "").lower()
        votes = {key: 0.0 for key in ColorDetector.colors}
        for rgb, hsv_pix, chrom in zip(pixels, hsv, chroma):
            label = ColorDetector._name_from_rgb(rgb)
            sat = float(hsv_pix[1])
            val = float(hsv_pix[2])
            weight = 1.0

            if name == "person":
                if label in {"green", "yellow", "brown"}:
                    weight *= 0.05
                elif label in {"orange", "red", "blue", "purple", "pink", "aqua"}:
                    weight *= 1.0 + sat / 120.0
                elif label in {"white", "gray", "black"}:
                    # Clothing neutrals are common and should beat leftover foliage.
                    weight *= 1.35
                if chrom < 12 and label not in {"white", "gray", "black"}:
                    weight *= 0.2
            elif name in ColorDetector._ANIMAL_CLASSES:
                if label in {"green", "yellow"}:
                    weight *= 0.1
                elif label in {"gray", "black", "brown", "white"}:
                    weight *= 1.6
            else:
                # Equipment boxes are often tiny and filled with background wall/grass.
                if name in {"tennis racket", "baseball bat", "kite", "umbrella"} and label == "green":
                    weight *= 0.15
                elif label == "green" and sat > 40:
                    weight *= 1.0 + sat / 160.0
                else:
                    weight *= 1.0 + sat / 180.0
                if name in {"tennis racket", "baseball bat"} and label in {"black", "gray", "white"}:
                    weight *= 1.4

            if val < 30:
                weight *= 0.5
            votes[label] += weight

        return max(votes.items(), key=lambda item: item[1])[0]

    @staticmethod
    def find_color(image, classname=None):
        if image is None or image.size == 0:
            return "black"

        pixels, hsv, chroma = ColorDetector._filtered_pixels(image, classname)
        name = (classname or "").lower()

        if name in ColorDetector._ANIMAL_CLASSES and len(hsv):
            mean_sat = float(hsv[:, 1].mean())
            mean_chroma = float(chroma.mean()) if len(chroma) else 0.0
            mean_val = float(hsv[:, 2].mean())
            if mean_sat < 80 and mean_chroma < 50:
                return "black" if mean_val < 55 else "gray"
            if mean_sat < 100 and mean_chroma < 58 and mean_val < 125:
                return "gray"

        # Subsample for speed on large boxes.
        if len(pixels) > 2500:
            rng = np.random.default_rng(0)
            pick = rng.choice(len(pixels), 2500, replace=False)
            pixels = pixels[pick]
            hsv = hsv[pick]
            chroma = chroma[pick]

        return ColorDetector._vote_color(pixels, hsv, chroma, classname)
