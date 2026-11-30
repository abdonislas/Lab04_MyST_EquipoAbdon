"""Construye docs/reporte.pdf, docs/walkthrough.pdf y docs/presentacion.pdf.

    python docs/fuente/construir.py

Las cifras y tablas del texto se leen de artifacts/ (tablas.py) y se insertan donde el texto dice {{clave}} o
{{tabla:nombre}}; si falta alguna, se detiene. Requiere pandoc y XeLaTeX.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import tablas

FUENTE = Path(__file__).resolve().parent
DOCS = FUENTE.parent
GEN = FUENTE / "generado"


def sustituir(texto: str, cifras: dict[str, str], latex: bool = False) -> str:
    def reemplazo(m: re.Match) -> str:
        clave = m.group(1)
        if clave.startswith("tabla:"):
            return (GEN / f"{clave[6:]}.md").read_text()
        if clave not in cifras:
            raise KeyError(f"cifra desconocida: {clave}")
        valor = cifras[clave]
        return valor.replace("%", r"\%").replace("_", r"\_").replace("&", r"\&") if latex else valor
    return re.sub(r"\{\{([^{}]+)\}\}", reemplazo, texto)


def anchos_proporcionales(texto: str, tope: int = 60) -> str:
    """Reescribe la linea separadora de cada tabla pipe con guiones proporcionales al texto de cada columna
    (con tope), conservando la alineacion. Pandoc usa esos guiones como anchos relativos."""
    lineas = texto.split("\n")
    sep = re.compile(r"^\|(\s*:?-+:?\s*\|)+\s*$")
    i = 0
    while i < len(lineas) - 1:
        if lineas[i].startswith("|") and sep.match(lineas[i + 1]):
            j = i + 2
            while j < len(lineas) and lineas[j].startswith("|"):
                j += 1
            filas = [[c.strip() for c in l.strip().strip("|").split("|")] for l in [lineas[i], *lineas[i + 2:j]]]
            celdas_sep = [c.strip() for c in lineas[i + 1].strip().strip("|").split("|")]
            anchos = [min(tope, max(3, *(len(f[k]) for f in filas if k < len(f)))) for k in range(len(celdas_sep))]
            # con texto largo en alguna celda, la tabla debe partir lineas: se fuerza que la separadora pase de 180
            # caracteres para que pandoc use anchos relativos (ver --columns en pandoc())
            if max(len(c) for f in filas for c in f) > 45 and sum(anchos) <= 180:
                anchos = [int(a * 185 / sum(anchos)) + 1 for a in anchos]
            nuevo = []
            for c, ancho in zip(celdas_sep, anchos):
                izq, der = c.startswith(":"), c.endswith(":")
                nuevo.append((":" if izq else "") + "-" * (ancho - izq - der) + (":" if der else ""))
            lineas[i + 1] = "|" + "|".join(nuevo) + "|"
            i = j
        else:
            i += 1
    return "\n".join(lineas)


def pandoc(entrada: Path, salida: Path) -> None:
    # --columns=180: las tablas numericas (lineas de menos de 180 caracteres) toman su ancho natural sin partir celdas;
    # solo las de texto largo usan anchos relativos
    subprocess.run(["pandoc", str(entrada), "-o", str(salida), "--pdf-engine=xelatex", "--columns=180", "--resource-path",
                    f"{FUENTE}:{FUENTE.parents[1]}"], check=True, cwd=FUENTE)


def main() -> None:
    import figuras_presentacion
    figuras_presentacion.main()
    tablas.main()
    cifras = tablas.escribir_cifras()
    partes = ["reporte_encabezado.md", "reporte_parte1.md", "reporte_parte2.md", "reporte_parte3.md", "reporte_parte4.md"]
    reporte = "\n\n".join(sustituir((FUENTE / p).read_text(), cifras) for p in partes)
    (GEN / "reporte.md").write_text(anchos_proporcionales(reporte))
    pandoc(GEN / "reporte.md", DOCS / "reporte.pdf")
    (GEN / "walkthrough.md").write_text(anchos_proporcionales((FUENTE / "walkthrough.md").read_text()))
    pandoc(GEN / "walkthrough.md", DOCS / "walkthrough.pdf")
    tex = sustituir((FUENTE / "presentacion.tex").read_text(), cifras, latex=True)
    (GEN / "presentacion.tex").write_text(tex)
    for _ in range(2):
        subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", "presentacion.tex"], check=True,
                       cwd=GEN, stdout=subprocess.DEVNULL)
    shutil.copy(GEN / "presentacion.pdf", DOCS / "presentacion.pdf")
    print("docs/reporte.pdf, docs/walkthrough.pdf y docs/presentacion.pdf listos")


if __name__ == "__main__":
    main()
