"""Pruebas de src/utils/mejor_epoca.py (T26): queda la mejor época y no la última."""
import os

from src.utils.mejor_epoca import GuardarMejorEpoca


class ModeloFalso:
    """Los pesos son el número de época; guardar los escribe en disco."""
    pesos, fallos = 0, 0

    def get_weights(self):
        return self.pesos

    def set_weights(self, pesos):
        self.pesos = pesos

    def save(self, path):
        if self.fallos:
            self.fallos -= 1
            raise OSError("disco")
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "pesos"), "w") as f:
            f.write(str(self.pesos))


def entrenar(path, perdidas, fallos=0, **kw):
    cb = GuardarMejorEpoca(str(path), **kw)
    cb.model = ModeloFalso()
    cb.model.fallos = fallos
    for epoca, val_loss in enumerate(perdidas):
        cb.model.pesos = epoca + 1
        cb.on_epoch_end(epoca, {"val_loss": val_loss})
    cb.on_train_end()
    return cb


def test_queda_la_mejor_epoca_en_disco_y_en_memoria(tmp_path):
    cb = entrenar(tmp_path / "m", [5.0, 3.0, 4.0, float("nan"), 9.0])
    assert (tmp_path / "m" / "pesos").read_text() == "2"
    assert (cb.model.pesos, cb.mejor) == (2, 3.0)


def test_ajuste_fino_que_no_mejora_no_guarda(tmp_path):
    (tmp_path / "ft").mkdir()  # resto de una corrida interrumpida
    entrenar(tmp_path / "ft", [3.1, 3.5], mejor=3.0)
    assert not (tmp_path / "ft").exists()
    entrenar(tmp_path / "ft", [3.1, 2.9, 3.5], mejor=3.0)
    assert (tmp_path / "ft" / "pesos").read_text() == "2"


def test_si_falla_el_disco_se_reintenta_al_final(tmp_path):
    entrenar(tmp_path / "m", [3.0, 4.0], fallos=1)
    assert (tmp_path / "m" / "pesos").read_text() == "1"
