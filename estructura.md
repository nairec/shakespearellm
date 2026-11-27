# Estructura

## Archivos

- `matrices.h` declara el tipo `matrix` (`rows`, `cols`, `float *data` en orden por filas) y las operaciones.
- `matrices.c` implementa creación, acceso, copia, aleatorio, impresión y álgebra. Las formas incompatibles terminan el proceso con `exit`.
- `activations.h` y `activations.c` aplican ReLU, su derivada y softmax estable sobre matrices ya creadas.
- `vocab.h` y `vocab.c` guardan el texto del corpus, el vocabulario de bytes y la ventana one-hot. Si `corpus_load` no puede leer el archivo, escribe el error y termina el proceso.
- `model.h` y `model.c` definen la red. `model_create` reserva un `Model` y cada matriz por valor: pesos, sesgos y caché. `model_free` libera los datos de cada matriz y después el modelo.
- `test_matrix.c`, `test_activations.c` y `test_vocab.c` comprueban esas piezas. `make test` las compila desde `src/`.
- `test_model.c` comprueba las formas del modelo, la pérdida del forward y el gradiente analítico contra diferencias finitas en `W1`, `W2`, `b1`, `b2` y `E`.
- `main.c` carga `models/tinyshakespeare.bin` y genera 200 caracteres desde el prompt `Let us`. El entrenamiento del corpus completo está comentado. `make run` lo ejecuta. No forma parte de `make test`.
- `generate` escribe el texto nuevo. La ventana se codifica y cada carácter se sustituye por su fila de `E` antes de `model_forward`. Si `model`, `corpus` o `prompt` son nulos, avisa y vuelve sin generar.
- `plan.md` es la guía de implementación del modelo, no forma parte del programa.

## Decisiones

- El modelo no es global. `model_create` devuelve un `Model *` y el resto de funciones lo reciben.
- Las matrices del modelo se copian por valor desde `matrix_create`. Se libera el envoltorio intermedio y `model_free` suelta solo `data`, porque esa cabecera vive dentro del `Model`.
- Cada cabecera lleva una guarda de inclusión. `model.c` incluye `model.h` y `activations.h`, y las dos tiran de `matrices.h`; la segunda vez el contenido se salta.
- `w1`, `w2` y la tabla `E` se rellenan con uniformes en `[-0.1, 0.1]`. Sesgos y caché quedan a cero. `model_step` obtiene `dx` con `dh` por `W1` transpuesta y suma cada tramo de 16 en la fila `dE` del carácter de esa posición.
- `model_save` escribe marca, dimensiones, caracteres y pesos. Devuelve 1 si todos los `fwrite` están completos y 0 si alguno se queda corto.
- `model_load` no devuelve el modelo: quien llama pasa un `Model *` vacío y la función lo rellena. También rellena el vocabulario del `corpus`, sin el texto original.
