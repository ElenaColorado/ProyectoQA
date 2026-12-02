import io
from PIL import Image, ImageStat


class DummyPredictor:
    """Predictor de mentira para probar la API. Decide por brillo promedio."""

    name = "dummy-brightness-v0"
    mode = "a"

    def predict(self, image_bytes: bytes) -> dict:
        img = Image.open(io.BytesIO(image_bytes))
        width, height = img.size
        brillo = ImageStat.Stat(img.convert("L")).mean[0]  # 0 a 255
        defecto = brillo < 100
        confianza = min(1.0, abs(brillo - 100) / 155 + 0.5)
        return {
            "verdict": "DEFECTO" if defecto else "OK",
            "confidence": round(confianza, 4),
            "mode": self.mode,
            "image_size": [width, height],
        }
    