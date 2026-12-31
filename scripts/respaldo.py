"""Copia en Drive de lo que no está en GitHub (T24): arma, comprueba y sube paquetes .zip.

Un paquete se puede comprobar y descomprimir en cualquier computadora: aquí solo se usa Python estándar, y
rclone para subir. Las versiones quedan en respaldo/ (fuera de git) y en DESTINO, las dos últimas de cada una.

  python scripts/respaldo.py copiar [paquete ...] [--sin-subir]   sin paquetes: los AUTOMATICOS
  python scripts/respaldo.py comprobar <archivo.zip>
"""

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DESTINO = "gdrive:BoneAgePredictor/respaldo"
VERSIONES = 2
DIAS_AVISO = 9
MANIFIESTO = "MANIFIESTO.json"

PAQUETES = {
    "resultados": [
        "experiments",
        "models/hand-detector/hand-detector_00",
        "models/hand-detector/hand-detector_34",
        "data/training",
        "data/validation",
        "data/hand-detector",
        "presentaciones",
        "bibliografia",
    ],
    "cohorte_mexicana": ["data/mex-validation"],
    "base": ["data/images/raw", "data/images/maestria_2026-06"],
}
AUTOMATICOS = ("resultados", "cohorte_mexicana")
COMPLETOS = (
    "experiments/27/",
    "experiments/57/",
    "experiments/100/",
    "experiments/101/",
    "experiments/102/",
    "experiments/103/",
)  # el resto, sin pesos
PESOS = (".keras", ".h5", ".pb", ".index", ".data-00000-of-00001")


def _falla(error):
    raise error


def archivos(root, paquete):
    """Rutas relativas del paquete, ordenadas. Falla si falta una carpeta: una copia incompleta no sirve."""
    rutas = []
    for base in PAQUETES[paquete]:
        for carpeta, subs, nombres in os.walk(os.path.join(root, base), onerror=_falla):
            subs[:] = [s for s in subs if s != "__pycache__"]
            rutas += [os.path.relpath(os.path.join(carpeta, n), root) for n in nombres]
    return sorted(
        r
        for r in rutas
        if not r.startswith("experiments/") or r.startswith(COMPLETOS) or not (r.endswith(PESOS) or "/models/" in r)
    )


def _huella(root, rutas):
    """Resumen de rutas, tamaños y fechas: si no cambia, no hace falta un paquete nuevo."""
    h = hashlib.sha256()
    for r in rutas:
        st = os.stat(os.path.join(root, r))
        h.update(f"{r}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    return h.hexdigest()


def _sha256(origen, destino=None):
    h = hashlib.sha256()
    for bloque in iter(lambda: origen.read(1 << 20), b""):
        h.update(bloque)
        if destino:
            destino.write(bloque)
    return h.hexdigest()


def comprobar(ruta):
    """Compara la suma del .zip y la de cada archivo de adentro. Lanza ValueError si algo no coincide."""
    with open(ruta + ".sha256", encoding="utf-8") as f:
        suma = f.read().split()[0]
    with open(ruta, "rb") as f:
        if _sha256(f) != suma:
            raise ValueError(f"{os.path.basename(ruta)}: la suma SHA-256 no coincide")
    with zipfile.ZipFile(ruta) as z:
        manifiesto = json.loads(z.read(MANIFIESTO))
        if sorted(z.namelist()) != sorted([*manifiesto["archivos"], MANIFIESTO]):
            raise ValueError(f"{os.path.basename(ruta)}: el contenido no es el del manifiesto")
        for nombre, esperada in manifiesto["archivos"].items():
            with z.open(nombre) as f:
                if _sha256(f) != esperada:
                    raise ValueError(f"{os.path.basename(ruta)}: {nombre} está alterado")
    return manifiesto


def versiones(root, paquete):
    carpeta = os.path.join(root, "respaldo")
    nombres = os.listdir(carpeta) if os.path.isdir(carpeta) else []
    return sorted(n for n in nombres if n.startswith(paquete + "_2") and n.endswith(".zip"))


def armar(root, paquete, ahora=None):
    """Nombre del paquete vigente: el último si nada cambió, o uno nuevo ya comprobado."""
    carpeta, rutas = os.path.join(root, "respaldo"), archivos(root, paquete)
    os.makedirs(carpeta, mode=0o700, exist_ok=True)
    huella, previas = _huella(root, rutas), versiones(root, paquete)
    if previas:
        try:
            with zipfile.ZipFile(os.path.join(carpeta, previas[-1])) as z:
                if json.loads(z.read(MANIFIESTO))["huella"] == huella:
                    return previas[-1]
        except (zipfile.BadZipFile, KeyError):
            pass  # el último está dañado: se arma otro
    ahora = ahora or dt.datetime.now()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
    nombre = f"{paquete}_{ahora:%Y-%m-%d_%H%M%S}.zip"
    final, parcial = os.path.join(carpeta, nombre), os.path.join(carpeta, paquete + ".parcial")
    sumas = {}
    try:
        with zipfile.ZipFile(parcial, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for r in rutas:
                info = zipfile.ZipInfo.from_file(os.path.join(root, r), r, strict_timestamps=False)
                info.compress_type = zipfile.ZIP_DEFLATED
                with open(os.path.join(root, r), "rb") as f, z.open(info, "w", force_zip64=True) as g:
                    sumas[r] = _sha256(f, g)
            z.writestr(
                MANIFIESTO,
                json.dumps(
                    {
                        "paquete": paquete,
                        "fecha": ahora.isoformat(),
                        "commit": commit,
                        "huella": huella,
                        "archivos": sumas,
                    },
                    indent=1,
                    ensure_ascii=False,
                ),
            )
        with open(parcial, "rb") as f, open(parcial + ".sha256", "w", encoding="utf-8") as g:
            g.write(f"{_sha256(f)}  {nombre}\n")
        comprobar(parcial)
        os.replace(parcial + ".sha256", final + ".sha256")
        os.replace(parcial, final)
    finally:
        for sobra in (parcial, parcial + ".sha256"):
            if os.path.exists(sobra):
                os.remove(sobra)
    for vieja in versiones(root, paquete)[:-VERSIONES]:
        os.remove(os.path.join(carpeta, vieja))
        os.remove(os.path.join(carpeta, vieja + ".sha256"))
    return nombre


# ---- Drive ------------------------------------------------------------------------------------------


class NoExiste(RuntimeError):
    """rclone no encontró el archivo en Drive."""


def rclone(*args):
    ejecutable = shutil.which("rclone") or os.path.expanduser("~/.local/bin/rclone")  # cron no carga el PATH
    r = subprocess.run([ejecutable, *args], capture_output=True, text=True)
    if r.returncode:
        if "invalid_grant" in r.stderr:
            raise RuntimeError("venció el permiso de Drive; renuévalo con: rclone config reconnect gdrive:")
        if "object not found" in r.stderr:
            raise NoExiste(f"rclone {args[0]}: no existe en Drive")
        raise RuntimeError(f"rclone {args[0]}: {(r.stderr.strip().splitlines() or ['sin detalle'])[-1][:200]}")


def subir(root, paquete, nombre, estado):
    """Sube, comprueba en Drive y solo entonces borra ahí las versiones viejas que subió este script."""
    carpeta = os.path.join(root, "respaldo")
    subidos = estado.setdefault("subidos", {}).setdefault(paquete, {})  # {archivo: comprobado}
    subidos.setdefault(nombre, False)
    guardar_estado(root, estado)
    pareja = (nombre, nombre + ".sha256")
    comprobar_en_drive = ("check", carpeta, DESTINO, "--one-way", *(x for n in pareja for x in ("--include", "/" + n)))
    try:  # ya subido y comprobado en otra corrida (T27): no se vuelve a subir si sigue intacto en Drive
        if not subidos[nombre]:
            raise NoExiste("sin subir")
        rclone(*comprobar_en_drive)
    except RuntimeError:
        for n in pareja:
            rclone("copyto", os.path.join(carpeta, n), f"{DESTINO}/{n}")
        rclone(*comprobar_en_drive)
    subidos[nombre] = True
    conservar = sorted(n for n, comprobado in subidos.items() if comprobado)[-VERSIONES:]
    for viejo in sorted(set(subidos) - set(conservar)):
        if subidos[viejo]:
            for n in (viejo + ".sha256", viejo):
                with contextlib.suppress(NoExiste):  # T27: ya se borró en una corrida que falló a medias
                    rclone("deletefile", f"{DESTINO}/{n}")  # va a la papelera de Drive (30 días)
        else:  # subida a medias: puede no existir
            rclone("delete", DESTINO, "--include", f"/{viejo}", "--include", f"/{viejo}.sha256")
        del subidos[viejo]
    guardar_estado(root, estado)


# ---- Estado y aviso ---------------------------------------------------------------------------------


def leer_estado(root):
    try:
        with open(os.path.join(root, "respaldo", "estado.json"), encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def guardar_estado(root, estado):
    ruta = os.path.join(root, "respaldo", "estado.json")
    os.makedirs(os.path.dirname(ruta), mode=0o700, exist_ok=True)
    with open(ruta + ".tmp", "w", encoding="utf-8") as f:
        json.dump(estado, f, indent=1, ensure_ascii=False)
    os.replace(ruta + ".tmp", ruta)


def aviso(root, ahora=None):
    """Texto para el panel de fichas, o None si la copia va bien (o si aquí no se hacen copias)."""
    if not os.path.isdir(os.path.join(root, "respaldo")):
        return None
    estado = leer_estado(root)
    if estado.get("error"):
        return f"la última copia falló: {estado['error']}"
    if not estado.get("exito"):
        return "todavía no hay ninguna copia completa en Drive"
    dias = ((ahora or dt.datetime.now()) - dt.datetime.fromisoformat(estado["exito"])).days
    return f"hace {dias} días que no se completa una copia" if dias > DIAS_AVISO else None


def copiar(root, paquetes=AUTOMATICOS, con_subida=True):
    """Copia cada paquete por separado: si uno falla, los demás siguen. Devuelve los errores."""
    estado, errores = leer_estado(root), []
    for paquete in paquetes:
        try:
            nombre = armar(root, paquete)
            tam = os.path.getsize(os.path.join(root, "respaldo", nombre)) / 1e6
            print(f"{nombre}: {tam:.0f} MB, comprobado", flush=True)
            if con_subida:
                subir(root, paquete, nombre, estado)
                print(f"{nombre}: en Drive, comprobado", flush=True)
        except Exception as e:  # noqa: BLE001 (todo fallo debe llegar al panel)
            errores.append(f"{paquete}: {e}")
            print(f"ERROR {errores[-1]}", file=sys.stderr)
    if errores:
        estado["error"] = "; ".join(errores)
    elif con_subida and set(AUTOMATICOS) <= set(paquetes):
        estado.update(exito=dt.datetime.now().isoformat(timespec="seconds"), error=None)
    guardar_estado(root, estado)
    return errores


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Copia en Drive de lo que no está en GitHub")
    sub = ap.add_subparsers(dest="orden", required=True)
    p = sub.add_parser("copiar")
    p.add_argument("paquetes", nargs="*", metavar="paquete", help=", ".join(PAQUETES))
    p.add_argument("--sin-subir", action="store_true")
    sub.add_parser("comprobar").add_argument("archivo")
    a = ap.parse_args()
    if a.orden == "comprobar":
        m = comprobar(a.archivo)
        print(f"Correcto: {len(m['archivos'])} archivos, {m['fecha'][:10]}, commit {m['commit'][:7]}")
    else:
        if set(a.paquetes) - set(PAQUETES):
            ap.error(f"paquetes válidos: {', '.join(PAQUETES)}")
        sys.exit(1 if copiar(ROOT, a.paquetes or AUTOMATICOS, not a.sin_subir) else 0)
