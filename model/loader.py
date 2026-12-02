import os


def get_predictor():
    """Elige el predictor según la variable PREDICTOR del .env."""
    kind = os.environ.get("PREDICTOR", "dummy").lower()
    if kind == "dummy":
        from model.dummy import DummyPredictor
        return DummyPredictor()
    raise NotImplementedError(
        "PREDICTOR=real todavía no está conectado (lo entrega Elena)."
    )