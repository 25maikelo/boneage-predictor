"""Guardado de la mejor época (T26). Antes quedaba siempre la última, aunque hubiera empeorado."""

import os
import shutil


class GuardarMejorEpoca:
    """Guarda el modelo en `path` solo cuando baja `val_loss` y, al terminar, le deja esos pesos en memoria.

    `mejor` es el valor a superar: el ajuste fino recibe el de la fusión, y si no lo mejora no guarda nada.
    Se combina con tf.keras.callbacks.Callback en 06_training.py; aquí no se importa TensorFlow.
    """

    def __init__(self, path, mejor=float("inf")):
        super().__init__()
        self.path, self.mejor = path, mejor
        self.pesos, self.pendiente = None, False
        if os.path.isdir(path):  # resto de una corrida interrumpida: no debe pasar por el mejor de esta
            shutil.rmtree(path)

    def on_epoch_end(self, epoch, logs=None):
        val_loss = logs["val_loss"]
        if not val_loss < self.mejor:
            return
        self.mejor, self.pesos = val_loss, self.model.get_weights()
        try:
            self.model.save(self.path)
            self.pendiente = False
            print(f"Modelo guardado en {self.path} (época {epoch + 1}, val_loss {val_loss:.4f})")
        except Exception as e:  # un fallo de disco no detiene el entrenamiento: se reintenta al final
            self.pendiente = True
            print(f"Error guardando modelo: {e}")

    def on_train_end(self, logs=None):
        if self.pesos is not None:
            self.model.set_weights(self.pesos)
        if self.pendiente:
            self.model.save(self.path)
