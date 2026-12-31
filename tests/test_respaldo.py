"""Pruebas de scripts/respaldo.py (T24) sobre un proyecto temporal y un Drive simulado."""
import datetime as dt
import os
import shutil
import sys
import zipfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import respaldo as rp  # noqa: E402

DENTRO = ["experiments/03/training_history/h.json", "experiments/27/models/m.keras", "experiments/101/models/m.keras", "experiments/103/models/m.keras",
          "experiments/57/base.keras",
          "models/hand-detector/hand-detector_00/models/s.keras",
          "models/hand-detector/hand-detector_34/models/s.keras", "data/training/t.csv", "data/validation/v.csv",
          "data/hand-detector/a.json", "presentaciones/p.pptx", "bibliografia/b.pdf"]
FUERA = ["experiments/03/models/x.json", "experiments/03/base.keras", "experiments/03/__pycache__/config.pyc",
         "models/hand-detector/hand-detector_01/s.keras", "src/a.py"]
MEX = "data/mex-validation/m.csv"
DIA = dt.datetime(2026, 12, 1)


@pytest.fixture
def root(tmp_path):
    for rel in [*DENTRO, *FUERA, MEX, "data/images/raw/1.png", "data/images/maestria_2026-06/1.png"]:
        os.makedirs(os.path.dirname(tmp_path / rel), exist_ok=True)
        (tmp_path / rel).write_text(rel)
    return str(tmp_path)


@pytest.fixture
def drive(tmp_path_factory, monkeypatch):
    """Carpeta que hace de Drive, con un archivo ajeno; `fallar` guarda las órdenes que deben fallar."""
    carpeta, fallar = tmp_path_factory.mktemp("drive"), set()
    (carpeta / "resultados_2020-01-01_000000.zip").write_text("ajeno")

    def falso(orden, *args):
        falso.ordenes.append(orden)
        if orden in fallar or fallar & {os.path.basename(str(a)) for a in args}:
            raise RuntimeError(f"rclone {orden}")
        if orden == "copyto":
            shutil.copy(args[0], carpeta / os.path.basename(args[1]))
        elif orden == "deletefile":
            if not (carpeta / os.path.basename(args[0])).exists():
                raise rp.NoExiste("rclone deletefile: no existe en Drive")
            os.remove(carpeta / os.path.basename(args[0]))
        elif orden == "check" and any(not (carpeta / args[i + 1].strip("/")).exists() for i, a in enumerate(args) if a == "--include"):
            raise RuntimeError("rclone check: falta en Drive")
        elif orden == "delete":
            for n in args[2::2]:
                (carpeta / n.strip("/")).unlink(missing_ok=True)

    falso.ordenes = []
    monkeypatch.setattr(rp, "rclone", falso)
    return carpeta, fallar


def cambiar(root, texto):
    with open(os.path.join(root, MEX), "w") as f:
        f.write(texto)


def test_cada_paquete_contiene_lo_suyo(root):
    contenido = {}
    for paquete in rp.PAQUETES:
        with zipfile.ZipFile(os.path.join(root, "respaldo", rp.armar(root, paquete))) as z:
            contenido[paquete] = sorted(set(z.namelist()) - {rp.MANIFIESTO})
    assert contenido["resultados"] == sorted(DENTRO)
    assert contenido["cohorte_mexicana"] == [MEX]
    assert contenido["base"] == ["data/images/maestria_2026-06/1.png", "data/images/raw/1.png"]


def test_un_paquete_alterado_no_pasa(root):
    ruta = os.path.join(root, "respaldo", rp.armar(root, "cohorte_mexicana"))
    assert list(rp.comprobar(ruta)["archivos"]) == [MEX]
    with zipfile.ZipFile(ruta) as z:
        manifiesto = z.read(rp.MANIFIESTO)
    with zipfile.ZipFile(ruta, "w") as z:
        z.writestr(MEX, "otro contenido")
        z.writestr(rp.MANIFIESTO, manifiesto)
    with pytest.raises(ValueError, match="SHA-256"):
        rp.comprobar(ruta)
    with open(ruta, "rb") as f, open(ruta + ".sha256", "w") as g:
        g.write(rp._sha256(f))
    with pytest.raises(ValueError, match="alterado"):
        rp.comprobar(ruta)


def test_sin_cambios_no_hay_otro_y_quedan_dos(root):
    nombres = []
    for i in range(3):
        cambiar(root, f"versión {i}")
        nombres.append(rp.armar(root, "cohorte_mexicana", DIA + dt.timedelta(days=i)))
        assert rp.armar(root, "cohorte_mexicana", DIA + dt.timedelta(days=i, hours=1)) == nombres[-1]
    assert rp.versiones(root, "cohorte_mexicana") == nombres[1:]


def test_un_fallo_a_medias_conserva_el_anterior(root, monkeypatch):
    bueno = rp.armar(root, "cohorte_mexicana", DIA)
    cambiar(root, "nuevo")

    def falla(_):
        raise ValueError("dañado")

    with monkeypatch.context() as m:
        m.setattr(rp, "comprobar", falla)
        with pytest.raises(ValueError):
            rp.armar(root, "cohorte_mexicana")
    assert sorted(os.listdir(os.path.join(root, "respaldo"))) == [bueno, bueno + ".sha256"]
    rp.comprobar(os.path.join(root, "respaldo", bueno))


def test_falta_una_carpeta_es_error(root):
    shutil.rmtree(os.path.join(root, "data/training"))
    with pytest.raises(FileNotFoundError):
        rp.armar(root, "resultados")


def test_drive_solo_borra_lo_propio_y_comprobado(root, drive):
    carpeta, fallar = drive
    estado, nombres = {}, []
    for i in range(4):
        cambiar(root, f"versión {i}")
        nombres.append(rp.armar(root, "cohorte_mexicana", DIA + dt.timedelta(days=i)))
        if i == 2:  # la comprobación falla: no se borra nada
            fallar.add("check")
            with pytest.raises(RuntimeError):
                rp.subir(root, "cohorte_mexicana", nombres[i], estado)
            assert {p.name for p in carpeta.glob("cohorte*.zip")} == set(nombres)
            fallar.clear()
        else:
            rp.subir(root, "cohorte_mexicana", nombres[i], estado)
    assert {p.name for p in carpeta.glob("*.zip")} == {nombres[1], nombres[3], "resultados_2020-01-01_000000.zip"}


def test_limpieza_a_medias_se_completa_en_la_siguiente(root, drive):
    """Como el 2026-12-20: se corta la red después de borrar el .sha256 viejo y antes de borrar su .zip (T27)."""
    carpeta, fallar = drive
    estado, nombres = {}, []
    for i in range(3):
        cambiar(root, f"versión {i}")
        nombres.append(rp.armar(root, "cohorte_mexicana", DIA + dt.timedelta(days=i)))
        if i < 2:
            rp.subir(root, "cohorte_mexicana", nombres[i], estado)
    fallar.add(nombres[0])  # un error de red, no "no existe": sigue siendo un fallo
    with pytest.raises(RuntimeError) as error:
        rp.subir(root, "cohorte_mexicana", nombres[2], estado)
    assert not isinstance(error.value, rp.NoExiste)
    assert (carpeta / nombres[0]).exists() and not (carpeta / f"{nombres[0]}.sha256").exists()
    fallar.clear()
    rp.rclone.ordenes.clear()
    rp.subir(root, "cohorte_mexicana", nombres[2], estado)  # la corrida siguiente, sin cambios
    assert "copyto" not in rp.rclone.ordenes
    assert {p.name for p in carpeta.glob("cohorte*")} == {n + s for n in nombres[1:] for s in ("", ".sha256")}
    assert sorted(estado["subidos"]["cohorte_mexicana"]) == nombres[1:]


def test_se_vuelve_a_subir_si_falta_en_drive(root, drive):
    carpeta, _ = drive
    estado = {}
    nombre = rp.armar(root, "cohorte_mexicana", DIA)
    rp.subir(root, "cohorte_mexicana", nombre, estado)
    rp.rclone.ordenes.clear()
    rp.subir(root, "cohorte_mexicana", nombre, estado)
    assert rp.rclone.ordenes == ["check"]
    (carpeta / nombre).unlink()
    rp.subir(root, "cohorte_mexicana", nombre, estado)
    assert (carpeta / nombre).exists() and "copyto" in rp.rclone.ordenes


def test_aviso(root, drive):
    _, fallar = drive
    assert rp.aviso(root) is None  # aquí no se hacen copias
    fallar.add("copyto")
    assert len(rp.copiar(root)) == 2 and "falló" in rp.aviso(root)
    fallar.clear()
    assert rp.copiar(root) == [] and rp.aviso(root) is None
    ahora = dt.datetime.now()
    assert rp.aviso(root, ahora + dt.timedelta(days=9)) is None
    assert "10 días" in rp.aviso(root, ahora + dt.timedelta(days=10, minutes=1))
