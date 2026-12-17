# 05 · Segmentación regenerada (E20)

**Pregunta.** Con el recorte y la ecualización corregidos (etapa 04), ¿mejora la segmentación?

**Método.** Se segmentaron las 12,811 imágenes corregidas con la corrida 34 (job SLURM
566737, 2026-12-14). Se contaron las regiones vacías (sin ningún píxel detectado), se compararon con la
segmentación anterior y se revisaron a ojo 20 imágenes al azar (semilla 42).

**Resultado.**

| Región | Vacías antes | Vacías ahora |
|---|---|---|
| Meñique | 88 | 0 |
| Medio | 34 | 34 |
| Pulgar | 26 | 8 |
| Muñeca | 39 | 6 |
| **Imágenes con alguna región vacía** | **130** | **38** |

Todas las imágenes cargaron. En la revisión visual, 18 de 20 salieron limpias y 2 con la máscara
fragmentada (6515 y 11892). Una región fragmentada no cuenta como vacía, así que la tabla no la refleja.

**Conclusión.** Hay menos regiones vacías, pero también cambió el segmentador (antes, el del artículo; ahora,
la corrida 34), así que no se sabe cuánto se debe a las correcciones ([E21](../06_segmentador_del_articulo/informe.md)). El dedo medio no mejora y la causa no se ha
estudiado. Falta medir si esto baja el error de edad ósea (T5 y T6).
