# Entrenamiento nativo de SLMX en CUDA

El ejecutable en C comparte el BPE, la división del corpus, el muestreo, el CSV y los checkpoints entre CPU y CUDA. Los cálculos de CPU están en `cpu/`, la CLI y el acceso al corpus en `src/`, y el backend CUDA en `gpu/`. Los directorios `data/`, `models/` y `tests/` se usan desde la raíz.

## Compilar y entrenar

En Windows, instala el CUDA Toolkit y Visual Studio Build Tools con las herramientas de C++ para x64. La carpeta `bin` del Toolkit debe estar en `PATH`. El script de compilación localiza MSVC con `vswhere` y genera la DLL para la arquitectura Ada de la RTX 4050.

```powershell
make cuda
.\shakespeare.exe train -a slmx --device cuda -n tspre-x-cuda -c 64 -b 16 -s 10000 -i 100
.\shakespeare.exe generate models/tspre-x-cuda.bin -t 0.7 -k 20
```

`--device cpu` es el valor por defecto. En CPU, `-j` selecciona los trabajadores de OpenMP. En CUDA, `-b` controla las ventanas del lote. La ruta CUDA admite SLMX en FP32.

CUDA conserva pesos, gradientes y momentos de Adam en la VRAM durante la corrida. La CPU envía los IDs de un lote completo y recibe las pérdidas. cuBLAS ejecuta las proyecciones y las capas densas. Los kernels del proyecto implementan los embeddings, la atención causal, la normalización, ReLU, la entropía cruzada y Adam. La validación también se ejecuta en GPU durante el entrenamiento. Para guardar, se descargan los pesos y se reutiliza el escritor SLMX en C. El checkpoint guarda pesos y tokenizador, de modo que sirve para generar con la CLI. El formato actual no incluye el estado de Adam para reanudar una corrida.

## Reproducir la comparación

```powershell
make test
make cuda-test
.\test_cuda.exe --benchmark
```

La prueba de paridad compara logits iniciales, pérdida y pesos tras tres actualizaciones de Adam, y las pérdidas de validación tras descargar los pesos. El benchmark usa Tiny Shakespeare, el mismo BPE, la misma inicialización y las mismas ventanas en ambos dispositivos. Mide cinco lotes de 16 ventanas de 64 tokens tras un lote de calentamiento. La referencia de CPU usa seis trabajadores. La validación se mide aparte sobre 16 ventanas y el guardado queda fuera del cronómetro.

## Resultados en la RTX 4050 Laptop

Las pruebas de paridad midieron una diferencia máxima de `5,72 × 10⁻⁶` en los logits iniciales, `1,77 × 10⁻⁶` en la pérdida de un lote durante las tres primeras actualizaciones y `5,99 × 10⁻⁷` entre la validación en GPU y la validación en CPU de los mismos pesos descargados.

En una comparación inicial de tres lotes de 16 ventanas y contexto 64, se midieron **126 tokens/s en CPU** y **6 278 tokens/s en CUDA**, unas **50 veces más** que el backend C con OpenMP del proyecto. La validación de 16 ventanas tardó **6,52 s en CPU** y **0,13 s en CUDA**.

Una corrida separada de **100 lotes con CUDA**, con el mismo contexto y lote, tardó **4,42 s de entrenamiento** y **5,66 s en total**, incluida la preparación del corpus, la validación de 512 ventanas y el guardado. Son mediciones cortas en esa máquina. Las cifras varían en corridas largas y con otros lotes o contextos.
