# Troqueles Vicente 2.0

Motor CAD 2D/3D nativo en **Rust** acelerado por GPU (`eframe` + `egui` + `wgpu` + `rstar` R-Tree) para diseño, edición y plegado cinemático de troqueles de cartón, sin WebView ni JavaScript.

## Características principales

- **Rendimiento nativo GPU (`wgpu`):** `PresentMode::AutoNoVsync`, `desired_maximum_frame_latency = 1`, `PowerPreference::HighPerformance`, índice espacial `rstar` R-Tree y caché de reglas para latencia mínima.
- **23 herramientas CAD 2D:** Seleccionar (`S`), Mover (`G` / `G×2` extremo / `G×3` prolongar), Acotar, Línea (`L`), Pluma, Rectángulo (`R`, 4 lados independientes), Círculo, Asa, Trazo/Colores, Guía, Paralela (`P`), Espejo (`Space` H/V y ángulos), Array (rueda del ratón cambia copias, `Ctrl` 5°, `Shift` 1°), Agrupar (`Ctrl+G`), Trim (`T`), Intersección (`I`), Extender (`F`), Contraer, Chaflán, Radio, Escalar, Borrar (`B`), Borrado parcial.
- **Subdivisión planar automática:** Detección de caras cerradas, bisagras de hendido, selección interactiva de **BASE / Apoyo**, nombres de áreas y cotas automáticas (`Ocultas` / `Principales` / `Todas`).
- **Visor 3D cinemático en tiempo real:** Vista `2D` / `2D + 3D` / `3D`, plegado fluido con animación, selección de cartón (`Kraft`, `Blanco`, `Gris`) y grosor en milímetros.
- **Importación y exportación 1:1 mm:** Importar/Exportar **SVG** y **DXF (R12)**, guardar/abrir proyectos `.tv2.json`, y exportar modelos 3D en **`.glb` (glTF 2.0)** y **`.obj`**.

## Compilación

```bash
cargo test
cargo build --release
```
