# Plan: una LLM pequeña en C, como en el vídeo

Vídeo de referencia: [iVKCOAcnMDI](https://youtu.be/iVKCOAcnMDI).

El vídeo nombra cuatro piezas de una LLM: tokenizador, embedding, red y salida. Lo que realmente construye es más pequeño. No hay tokenizador de subpalabras y no hay atención. El modelo es una red con una entrada, una capa oculta y una salida. Mira unos pocos caracteres y predice el siguiente. El corpus es Tiny Shakespeare, de Andrej Karpathy.

Los subtítulos del vídeo son automáticos. La arquitectura y los números sí están claros: contexto 6 y luego 8, neuronas ocultas 32, luego 64, luego 128, entrenamientos de 100 mil, 200 mil y 500 mil pasos, pesos iniciales entre -0.1 y 0.1. El learning rate exacto no lo dice. Solo cuenta que el primero producía `NaN` y lo bajó diez veces.

Todo el código es C puro: `stdio.h`, `stdlib.h`, `string.h`, `math.h` y `time.h`. Sin PyTorch, sin NumPy y sin una librería de autograd. Las derivadas se escriben a mano.

En la raíz del repositorio ya existen [matrices.h](matrices.h) y [matrices.c](matrices.c), todavía vacíos. El resto de los archivos se crean al lado, con el mismo estilo de nombres. No hace falta una carpeta `src/`.

## Cómo usar este documento

Sigue los pasos en orden. Cada uno termina con una comprobación. No pases al siguiente si esa comprobación falla: el fallo de un paso posterior casi siempre es el anterior mal cerrado. El vídeo perdió horas justo en esas fronteras (dimensiones que no cuadran, `NaN`, una ventana que no se desplaza, elegir siempre el carácter más probable).

En cada paso tienes:

- qué archivo tocar
- qué funciones deben existir al terminar
- la idea, con la cuenta escrita
- cómo comprobarlo tú, con un número que puedes calcular a mano
- el fallo típico de ese punto

Cuando un paso esté hecho, marca la casilla. Al final, [estructura.md](estructura.md) recoge para qué sirve cada archivo y cómo se llaman entre sí.

## Qué va a hacer el programa

Dada una ventana de caracteres, el modelo devuelve una probabilidad para cada carácter del vocabulario. Entrenar es repetir eso con ventanas sacadas al azar del texto y mover los pesos para que suba la probabilidad del carácter que de verdad venía después. Generar es la misma pasada hacia adelante: se elige un carácter, se mete en la ventana y se repite.

```mermaid
flowchart LR
  texto[Texto] --> vocab[Vocabulario]
  vocab --> ventana[Ventana de C caracteres]
  ventana --> vector[Vector one-hot]
  vector --> oculta[Capa oculta ReLU]
  oculta --> logits[Logits]
  logits --> probs[Softmax]
  probs --> perdida[Error del caracter siguiente]
  perdida --> gradientes[Gradientes]
  gradientes --> pesos[Pesos y sesgos]
```

Con la configuración final del vídeo la cuenta cabe en la CPU. Tiny Shakespeare tiene cerca de 1,1 millones de caracteres y unos 65 distintos. Con contexto 8 y 128 neuronas ocultas, la entrada mide `8 * 65 = 520` números. Los pesos de la primera capa son `520 * 128`, los de la segunda `128 * 65`, más los sesgos. Unos 75 mil parámetros. Medio millón de pasos de una ventana cada vez es un bucle corto.

Hay tres modos, y se construyen en este orden porque cada uno demuestra el anterior:

1. `overfit`. Memoriza un texto minúsculo, `Hello, hello`, hasta que la pérdida baja casi a cero.
2. `train`. Entrena con Shakespeare y guarda los pesos.
3. `generate`. Carga esos pesos y escribe texto nuevo. No vuelve a entrenar.

## Las formas, fijas desde el principio

Una matriz es un bloque de `float` en orden por filas. El elemento de la fila `i` y la columna `j` vive en `data[i * cols + j]`. Una muestra es un vector fila. Esta convención no se cambia a mitad del proyecto.

- Entrada `x`: 1 fila y `C * V` columnas. `C` es el contexto, `V` el tamaño del vocabulario.
- Pesos `W1`: `C * V` filas y `H` columnas. Sesgo `b1`: `H` números. `H` es el tamaño de la capa oculta.
- Oculta `h`: `H` números, después de ReLU.
- Pesos `W2`: `H` filas y `V` columnas. Sesgo `b2`: `V` números.
- Logits `z2` y probabilidades `p`: `V` números.

`V` solo se conoce después de leer el texto, así que el modelo se crea después del vocabulario. Cambiar `C` o `H` cambia el tamaño de las matrices: un fichero de pesos viejo no sirve para la red nueva.

La pérdida de un modelo que todavía no ha aprendido nada, y reparte la probabilidad a partes iguales, vale `ln(V)`. Con 65 caracteres eso es aproximadamente 4,17. En el vídeo, la primera pasada daba error 20 y todas las salidas a cero: la multiplicación tenía las dimensiones mal. Cuando las cuadró, el error bajó a 4, que es exactamente “todavía no sé nada, pero la cuenta ya es una probabilidad”. Antes de entrenar, una sola pasada tiene que dar una pérdida finita y cercana a `ln(V)`, y las probabilidades tienen que sumar 1.

## Mapa de archivos

- [matrices.h](matrices.h), [matrices.c](matrices.c). Crear, liberar, rellenar, sumar, multiplicar. Aquí se caza el fallo de dimensiones.
- `activations.h`, `activations.c`. ReLU, su derivada y softmax estable.
- `vocab.h`, `vocab.c`. Leer el texto, lista de caracteres, codificar, decodificar, sacar una ventana y su objetivo, pasar la ventana a one-hot.
- `model.h`, `model.c`. Crear la red, pasada hacia adelante, pérdida, vuelta atrás, paso de descenso, guardar y cargar, chequeo de un gradiente.
- `generate.h`, `generate.c`. Buffer que se desplaza, elección avariciosa, muestreo y temperatura.
- `main.c`. Lee el modo y enchufa las piezas. No contiene matemáticas.
- `data/tinyshakespeare.txt`. El corpus.
- `Makefile`. Compila los tres modos desde PowerShell.
- `.gitignore`. Binarios, objetos y ficheros `.bin` de pesos.
- [estructura.md](estructura.md). Se escribe al final, cuando el programa ya corre.

## Paso 0. Dejar el proyecto compilable

Archivos: `Makefile`, `.gitignore`, y la carpeta `data/`.

- [x] `Makefile` compila los tests y `shakespeare` desde `src/`

El `Makefile` compila con `gcc -std=c11 -O2 -Wall -Wextra` y enlaza la librería matemática (`-lm`). El ejecutable se llama `shakespearelm`. Si en esta máquina no hay `gcc`, el mismo conjunto de fuentes vale para `clang` o para `cl`; anótalo en el Makefile como comentario, no hace falta mantener tres sistemas de build.

`.gitignore` ignora el ejecutable, los `.o`, los `.exe` y los `.bin` de pesos. El texto de Shakespeare es público y puede quedarse en el repositorio. No hay secretos en este proyecto; el ignore está para que los pesos regenerables y los binarios no se cuelen en git.

Descarga el corpus una sola vez a `data/tinyshakespeare.txt` desde:

`https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt`

Ábrelo y lee las primeras líneas. Empieza como una obra (`First Citizen:`). El salto de línea es un carácter del vocabulario, no un adorno: es lo que luego permite que el texto generado parta versos.

Comprobación: `gcc` (o el compilador que uses) responde a `--version`, el fichero de texto está en `data/` y pesa alrededor de 1 MB. Un `main` vacío que imprima `ok` compila y se ejecuta desde PowerShell.

Fallo típico: abrir el texto en modo que convierta finales de línea y luego contar caracteres distintos incluyendo un `\r` fantasma. Ábrelo como texto y quédate con lo que C te devuelve tras la traducción de finales de línea, o ábrelo en binario y quédate solo con `\n`. Elige una de las dos y no la mezcles.

## Paso 1. La matriz, sin multiplicar todavía

Archivos: [matrices.h](matrices.h), [matrices.c](matrices.c).

- [x] `src/matrices.c` crea, libera, rellena, copia y accede a una matriz por filas

Define un struct con `rows`, `cols` y un `float *data` asignado con `malloc`. El tamaño es `rows * cols`. Si `malloc` falla, el programa termina con un mensaje. No sigas con un puntero nulo.

Funciones de este paso:

- `matrix_create(rows, cols)` devuelve la matriz llena de ceros.
- `matrix_free` libera `data` y deja el puntero en nulo.
- `matrix_set` y `matrix_get` escriben y leen `(i, j)` comprobando que los índices caben. En la versión de entrenar se pueden quitar las comprobaciones si molestan al rendimiento, pero durante el aprendizaje déjalas: un índice fuera de rango aquí se disfraza luego de `NaN`.
- `matrix_fill` pone el mismo valor en todas las casillas.
- `matrix_copy` exige la misma forma y copia los floats.
- `matrix_rand_uniform(m, low, high)` rellena con valores uniformes en ese intervalo. Sirve para los pesos. Usa `rand()` de `stdlib.h`; la semilla se pone en `main`, no dentro de esta función, para que un experimento se pueda repetir.
- `matrix_print` imprime unas pocas filas y columnas. Es para depurar, no para Shakespeare entero.

Comprobación: crea una matriz de 2 por 3, escribe `matrix_set(m, 1, 2, 7.0f)` y lee ese elemento. Tiene que devolver 7. La casilla `(0, 0)` sigue a cero. Liberarla no revienta.

Fallo típico: reservar `rows * cols * sizeof(int)` o olvidar el `sizeof(float)`. El síntoma aparece lejos, cuando los números salen cortados.

## Paso 2. Multiplicar, sumar y transponer

Mismo par de archivos.

- [x] `matrix_add`, `matrix_scale`, `matrix_mul_elementwise`, `matrix_transpose` y `matrix_matmul` están en `src/matrices.c`

- `matrix_add(a, b, out)`. Las tres tienen la misma forma. `out[i] = a[i] + b[i]`.
- `matrix_scale(a, factor, out)`. Multiplica cada elemento por un escalar. Hace falta para el paso `peso = peso - lr * gradiente`.
- `matrix_mul_elementwise(a, b, out)`. Misma forma, producto casilla a casilla. Es la derivada de ReLU aplicada al gradiente.
- `matrix_transpose(a, out)`. `out` tiene las dimensiones giradas: `out(j, i) = a(i, j)`.
- `matrix_matmul(a, b, out)`. Exige `a->cols == b->rows` y `out` de forma `(a->rows, b->cols)`. Si no, imprime las tres formas y termina. Esta es la comprobación que al vídeo le faltó la primera vez.

La cuenta de una casilla:

`out(i, j) = suma_k a(i, k) * b(k, j)`

Prueba a mano, y luego en C, esta multiplicación. `A` es 2×3 y `B` es 3×2:

```
A = [ 1  2  3 ]      B = [  7   8 ]
    [ 4  5  6 ]          [  9  10 ]
                         [ 11  12 ]

A * B = [ 58   64 ]
        [ 139 154 ]
```

Porque `1*7 + 2*9 + 3*11 = 58` y `1*8 + 2*10 + 3*12 = 64`. La otra fila sale igual con 4, 5 y 6: 139 y 154.

Comprueba también el caso que debe morir: multiplicar 2×3 por 2×2. El programa tiene que negarse, no devolver ceros.

`matrix_add_row` o una suma con difusión: el sesgo es un vector de una fila (o de `H` columnas) y hay que sumarlo a cada fila del producto. Con una sola muestra, `x` tiene una fila, así que basta sumar el sesgo a esa fila. Escríbelo como función propia, `matrix_add_bias(dest, bias)`, para no esconder un bucle dentro de la pasada hacia adelante.

Fallo típico: escribir `data[i * rows + j]` en vez de `data[i * cols + j]`. Con matrices cuadradas el bug no se ve. La prueba de 2×3 lo delata.

## Paso 3. ReLU y softmax

Archivos nuevos: `activations.h`, `activations.c`.

- [x] `relu`, `relu_grad` y `activations_softmax` están en `src/activations.c`

ReLU, elemento a elemento:

`relu(z) = z si z > 0, y 0 si z <= 0`

Su derivada, que vas a necesitar en el paso 8, vale 1 donde `z > 0` y 0 en el resto. En cero puede valer 0. Guárdala en una función distinta, `relu_grad`, que escribe 0 o 1 en una matriz de la misma forma. No la metas dentro de `relu`: la ida y la vuelta son momentos distintos, y el vídeo se lió por mezclarlos.

Softmax convierte logits en probabilidades. La versión ingenua `exp(z_i) / suma exp(z_j)` desborda en cuanto un logit pasa de ~80. La versión estable resta el máximo antes de la exponencial:

```
m = max(z)
p_i = exp(z_i - m) / suma_j exp(z_j - m)
```

`activations_softmax(logits, out)` escribe en `out`. Después, la suma de `out` tiene que ser 1, con un margen de una milésima.

Prueba a mano con logits `[1, 2, 3]`. El máximo es 3. Los exponentes son `exp(-2)`, `exp(-1)` y `exp(0) = 1`. La suma es aproximadamente `0.1353 + 0.3679 + 1 = 1.5032`. Las probabilidades quedan cerca de `0.090`, `0.245` y `0.665`. La mayor cae en el logit mayor. Si tu función no da eso, el muestreo de más adelante elegirá caracteres al azar aunque el modelo haya aprendido.

Comprueba también logits enormes, por ejemplo `[1000, 1001, 1002]`. Tienen que dar probabilidades finitas, casi iguales a las de `[0, 1, 2]`, porque restar el máximo solo desplaza. Si aquí sale `NaN`, la resta del máximo no está aplicada.

Fallo típico: aplicar softmax sobre los logits ya divididos mal, o escribir el resultado encima de la entrada y luego necesitar los logits originales para la temperatura. Softmax no debe destruir los logits. La temperatura, en el paso 12, divide una copia.

## Paso 4. Leer el texto y construir el vocabulario

Archivos nuevos: `vocab.h`, `vocab.c`.

- [x] `corpus_load`, `corpus_build_vocab`, `vocab_encode_char` y `vocab_decode_char` están en `src/vocab.c`

Un corpus cabe en un struct:

- `char *text` y `size_t length`. El texto entero, incluido el `\0` final solo como cierre de cadena; `length` no lo cuenta.
- `unsigned char chars[256]` y `int vocab_size`. La lista ordenada de bytes que aparecen. 256 sobra: Shakespeare usa unos 65.
- `int stoi[256]`. Dado un byte, su índice en `chars`. Inicialízalo a -1 para detectar un carácter que no estaba en el entrenamiento.

Funciones:

- `corpus_load(path)` lee el fichero completo. Reserva `length + 1`.
- `corpus_build_vocab` recorre el texto una vez, marca los bytes presentes y compacta esa marca en `chars`, de menor a mayor, para que el orden no dependa de la suerte del recorrido. Rellena `stoi`.
- `vocab_encode_char(corpus, c)` devuelve `stoi[(unsigned char)c]`. Si vale -1, ese carácter no existe en el vocabulario: al generar, es un error del prompt, no un cero silencioso.
- `vocab_decode_char(corpus, id)` devuelve `chars[id]`.
- `vocab_encode` y `vocab_decode` hacen lo mismo con una cadena. Decodificar la codificación de un trozo devuelve el mismo trozo. Escríbelo como assert en un pequeño `main` de prueba o como una función `vocab_self_test`.

El identificador de un carácter es su posición en `chars`, no el código ASCII crudo. El vídeo dice las dos cosas: “uso el ASCII” y “meto los caracteres distintos en una matriz de vocabulario”. Quedarse con el ASCII crudo haría una salida de 256 casillas y una pérdida inicial de `ln(256) ≈ 5.55`. El vídeo, cuando la multiplicación ya funcionaba, veía un error de unos 4, que es `ln(65)`. Por eso el vocabulario es la lista de los que de verdad aparecen.

Imprime el vocabulario entre comillas visibles, con `\n` escrito como texto `\n`, para ver el salto de línea. Anota `vocab_size` en un comentario de tu prueba: tiene que rondar 65 en Tiny Shakespeare.

Comprobación: `vocab_decode(vocab_encode("First Citizen:"))` es `First Citizen:`. Un carácter que no está, si lo fuerzas, no devuelve el índice 0.

Fallo típico: usar `char` con signo. Un byte por encima de 127 se vuelve negativo y `stoi[c]` lee fuera del array. Indexa siempre con `(unsigned char)c`. Shakespeare es ASCII, pero el hábito evita el bug el día que metas otro texto.

## Paso 5. Ventanas de entrenamiento y el vector one-hot

Mismo par `vocab.h` / `vocab.c`.

- [x] `corpus_sample` y `vocab_window_to_one_hot` están en `src/vocab.c`

Muestrear para entrenar no es lo mismo que muestrear para generar. Aquí significa elegir un sitio del texto y recortar un ejemplo.

`corpus_sample(corpus, context, rng, input_ids, target_id)`:

- elige un índice `i` con `0 <= i <= length - context - 1`
- copia `text[i .. i+context-1]` ya codificados en `input_ids` (un array de `context` enteros)
- escribe en `target_id` el código de `text[i + context]`

El límite superior es inclusivo y se queda un carácter antes del final, porque el objetivo es el carácter siguiente. Un `<` donde iba un `<=`, o al revés, es el fallo que el vídeo encontró al pasar del juguete al texto largo: o lees fuera del array o nunca usas las últimas ventanas. Prueba con un texto de longitud conocida. Si `length = 10` y `context = 4`, los inicios válidos son 0, 1, 2, 3, 4 y 5. Seis ventanas, no cinco y no siete.

El embedding del vídeo, en esta red, es el one-hot. No hay una tercera matriz de pesos.

`vocab_window_to_one_hot(corpus, input_ids, context, out)`:

- `out` es una matriz de 1 fila y `context * vocab_size` columnas, a cero
- para la posición `t` de la ventana, si el identificador es `id`, pones un 1 en la columna `t * vocab_size + id`

Con texto `abca`, vocabulario ordenado `a, b, c` y contexto 2, la ventana `ab` (objetivo `c`) queda en un vector de 6 números: `[1, 0, 0,  0, 1, 0]`. La ventana `bc` (objetivo `a`) queda `[0, 1, 0,  0, 0, 1]`. Escríbela en un test y compárala a ojo. Si esta función está mal, toda la red aprende sobre entradas que no son las letras que tú crees.

Fallo típico: un solo bloque one-hot de tamaño `V` para toda la ventana, pisando el carácter anterior. La entrada tiene que medir `C * V`, no `V`. Con `C = 8` y `V = 65` son 520 columnas. Imprímelo una vez al crear el modelo.

## Paso 6. Crear la red

Archivos nuevos: `model.h`, `model.c`.

- [x] `model_create` y `model_free` reservan pesos, sesgos y caché en `src/model.c`

```c
typedef struct {
    int vocab_size;   /* V */
    int context;      /* C */
    int hidden;       /* H */
    Matrix w1;        /* (C*V, H) */
    Matrix b1;        /* (1, H) */
    Matrix w2;        /* (H, V) */
    Matrix b2;        /* (1, V) */
    /* caché de la última pasada, para la vuelta atrás */
    Matrix x;         /* (1, C*V) */
    Matrix z1;        /* (1, H) */
    Matrix h;         /* (1, H) */
    Matrix z2;        /* (1, V) */
    Matrix probs;     /* (1, V) */
} Model;
```

`model_create(V, C, H)` reserva todo y rellena `w1` y `w2` con uniformes entre -0.1 y 0.1. Los sesgos pueden ir a cero o al mismo intervalo; el vídeo acabó en ese rango estrecho después de probar -1 y 1, que era demasiado ancho y la red no aprendía. `model_free` libera cada matriz.

Imprime las formas al crear: entrada `C*V`, `W1` es `(C*V, H)`, `W2` es `(H, V)`. Míralas antes de entrenar. El primer bug del vídeo fue no mirarlas.

La caché empieza a cero. Se rellena en la pasada hacia adelante. No la reconstruyas en la vuelta atrás a partir de nada: si rehaces la ida con los pesos ya tocados, los gradientes no corresponden a la pérdida que acabas de ver.

Comprobación: con `V = 3`, `C = 2`, `H = 4`, `w1` tiene 6 filas y 4 columnas, `w2` tiene 4 filas y 3 columnas, y ningún peso cae fuera de `[-0.1, 0.1]`.

## Paso 7. La pasada hacia adelante y la pérdida

Mismo `model.c`.

- [x] `model_forward`, `model_loss` y `model_forward_loss` están en `src/model.c`

`model_forward(model, one_hot_x)` copia `one_hot_x` a la caché `x` y calcula:

1. `z1 = x * W1`, y luego súmale `b1`.
2. `h = ReLU(z1)`.
3. `z2 = h * W2`, y luego súmale `b2`. Estos son los logits: un número por carácter, todavía no una probabilidad.
4. `probs = softmax(z2)`.

Sin ReLU, las dos multiplicaciones se funden en una sola transformación lineal y la capa oculta no añade capacidad. ReLU es lo que permite a la red cambiar de comportamiento según el signo de `z1`.

`model_loss(model, target_id)` es la entropía cruzada de una muestra:

`L = -log(probs[target_id])`

Solo mira la probabilidad del carácter correcto. Las demás importan porque softmax obliga a que todas sumen uno: subir una baja las otras. Si `probs[target_id]` es 0, el log se va a `-inf`. En la práctica, si pasa antes de entrenar, la pasada está rota. Puedes sumar un epsilon minúsculo solo como red de seguridad al imprimir, no para esconder un softmax mal hecho.

`model_forward_loss` puede devolver la pérdida y dejar la caché llena. La vuelta atrás asume que esa caché es la de esta llamada.

Comprobación, con pesos recién creados y una ventana real de Shakespeare: la pérdida es un número finito, cerca de `ln(V)` (sobre 4 si `V` ronda 65), y la suma de `probs` es 1. Ejecútala varias veces. Tiene que moverse un poco alrededor de 4, no quedarse en 0 y no dispararse a 20. Un 20, como en el vídeo, significa que la probabilidad del carácter bueno es del orden de `exp(-20)`: la multiplicación no está haciendo lo que crees. Vuelve al paso 2.

Fallo típico: sumar el sesgo con una matriz de forma `(H, 1)` cuando `z1` es `(1, H)`. `matrix_matmul` debe negarse. Si en vez de negarse recorres mal la memoria, verás ceros o basura y una pérdida absurda.

## Paso 8. La vuelta atrás y el paso

Mismo `model.c`.

- [x] `model_step` escribe `p - y` en `dz2` y resta `lr` por el gradiente en `w1`, `b1` (vía `dh`), `w2` y `b2` (vía `dz2`)

La identidad que se implementa, y no se rederiva en cada paso, es la del par softmax + entropía cruzada. Si `y` es el one-hot del carácter correcto, el gradiente respecto de los logits es `p - y`. En código, sobre un vector de `V` casillas: copias `probs` y restas 1 en `target_id`. Separar a mano la derivada del logaritmo y la del softmax es fácil de equivocar y peor numéricamente.

A partir de ese vector `dz2`, con una sola muestra:

- `dW2` es el producto exterior de `h` y `dz2`. Como `h` es una fila de `H` y `dz2` es una fila de `V`, la forma `(H, V)` sale de multiplicar `h` transpuesta (`H × 1`) por `dz2` (`1 × V`). Tiene que coincidir con la forma de `W2`.
- `db2` es `dz2`.
- El gradiente que llega a la oculta, `dh`, es `dz2` multiplicado por `W2` transpuesta. Forma `(1, H)`.
- Se multiplica elemento a elemento por la derivada de ReLU de `z1`. Donde la neurona estaba apagada, el gradiente se corta.
- `dW1` es el producto exterior de `x` y ese gradiente ya enmascarado. Forma `(C*V, H)`, la de `W1`.
- `db1` es ese gradiente.

Puedes reservar las matrices de gradiente una vez en `model_create` y reutilizarlas, o crearlas y liberarlas en cada paso. Lo primero es más limpio cuando el bucle dé cientos de miles de vueltas. Lo segundo es más fácil de leer la primera vez. Elige una y no mezcles fugas: en un bucle de 500 mil, un `malloc` sin `free` tira el proceso.

`model_step(model, learning_rate)` aplica, en cada peso y cada sesgo:

`valor = valor - learning_rate * gradiente`

El learning rate es el tamaño del paso. Uno grande dispara los logits, softmax desborda y la pérdida pasa a `NaN`. Es la primera corrida del vídeo. Se empieza en `0.01`. Si aparece `NaN`, se divide por diez. Si tras unos miles de pasos del texto `Hello` la pérdida sigue pegada a `ln(V)`, se multiplica por diez. No hace falta Adam: el vídeo usa este paso fijo.

El orden dentro del paso es: calcular todos los gradientes con los pesos viejos, y solo entonces actualizar. Si actualizas `W2` antes de calcular `dh`, el gradiente de la primera capa usa pesos que ya no son los de la pasada hacia adelante.

Comprobación de este paso, todavía manual: después de un `model_step`, los pesos han cambiado. Si no cambian, el gradiente es cero o no se está restando. La comprobación seria es el paso 9. No entrenes Shakespeare todavía.

Fallo típico: transponer al revés y obtener un `dW2` de forma `(V, H)` en vez de `(H, V)`. `matrix_matmul` debe abortar al sumarlo o al restarlo de `W2`. Si has escrito un bucle propio que no mira la forma, el peso se actualiza con basura y el paso 9 no cuadra.

## Paso 9. Comprobar un gradiente con diferencias finitas

Mismo `model.c`, más un modo pequeño en `main` o una función `model_check_grad`.

- [x] `src/test_model.c` compara el gradiente analítico de `w1`, `w2`, `b1` y `b2` con diferencias finitas

Esto sustituye las dos horas de cuaderno del vídeo. Se hace con la red diminuta del paso 6 (`V = 3`, `C = 2`, `H = 4`) y una ventana fija, para que la pérdida sea repetible.

Elige un solo peso, por ejemplo `W1` en `(0, 0)`.

1. Calcula la pasada, la pérdida y el gradiente analítico. Anota `g = dW1(0, 0)`.
2. Restaura los pesos. Suma un `eps` pequeño, por ejemplo `1e-3`, a ese peso. Vuelve a calcular solo la pérdida. Llámala `L_plus`. Restaura.
3. Resta `eps` al mismo peso. Pérdida `L_minus`. Restaura el peso original.
4. La estimación numérica es `(L_plus - L_minus) / (2 * eps)`.

Tiene que parecerse a `g` en las primeras cifras, un error relativo por debajo de `1e-2` con `eps = 1e-3`, o más fino si bajas `eps` a `1e-4`. Prueba también un peso de `W2`, un sesgo `b1` y un sesgo `b2`. Cuatro comprobaciones, no hace falta recorrer los 75 mil parámetros.

Si no cuadra:

- revisa el `p - y` (el signo de la resta es el error más común)
- revisa que ReLU use `z1` de antes de la activación, no `h`
- revisa que la caché no se haya pisado al calcular `L_plus`

No sigas al bucle de entrenamiento con un gradiente que no pasa esta prueba. Entrenar solo va a producir `NaN` o texto basura, y el síntoma aparece muy lejos de la línea equivocada.

## Paso 10. El bucle, y memorizar “Hello”

Archivos: `model.c` para `model_train_steps`, y `main.c` para el modo `overfit`.

- [x] `model_train_steps` muestrea, construye el one-hot, llama a `model_forward_loss` y a `model_step`

`model_train_steps(model, corpus, steps, learning_rate, log_every)` repite:

1. `corpus_sample` de una ventana
2. one-hot de esa ventana
3. pasada hacia adelante y pérdida
4. vuelta atrás y `model_step`
5. cada `log_every` pasos, imprime la media de la pérdida desde el último log, no la de la última ventana sola, que salta mucho

Si la media es `NaN`, para. No tiene sentido seguir: baja el learning rate diez veces y repite.

El modo `overfit` no usa Shakespeare. Construye en memoria un corpus con unas pocas repeticiones de la frase del vídeo, incluyendo mayúscula, coma, espacio y salto de línea:

```
Hello, hello
Hello, hello
Hello, hello
Hello, hello
```

La frase que el vídeo acabó generando fue “Hello, hello H.”, así que el texto de juguete tiene que contener esa puntuación, no solo las letras `hello` en minúscula.

Hiperparámetros del juguete, pequeños a propósito: contexto 4 o 6, ocultas 32, learning rate 0.01, unos pocos miles de pasos. El vocabulario de este texto es diminuto (H, e, l, o, coma, espacio, salto de línea). La pérdida inicial ronda `ln(V)` de ese vocabulario, no 4.17. Tiene que bajar hasta cerca de cero. Eso es memorización. El vídeo la buscaba a propósito: si la red no es capaz de aprenderse cuatro líneas, no va a sonar a Shakespeare, y el fallo está en las mates o en la ventana.

Comprobación: la curva impresa baja de forma clara, por ejemplo de ~2 hacia menos de 0.05. Si se queda plana, sube el learning rate diez veces. Si se vuelve `NaN`, bájalo diez veces. Cuando llegue cerca de cero, pasa al paso 12 lo justo para generar desde `Hell` y ver si continúa `o, hello`. Puedes hacer el paso 11 (guardar) en medio: el orden de 11 y 12 es intercambiable, pero la generación del juguete es la prueba de que el entrenamiento sirvió.

Fallo típico: entrenar el juguete con el `V` de Shakespeare, o mezclar los dos corpus en el mismo modelo. El one-hot depende de `V`. Un modelo creado con un vocabulario no entiende los índices de otro.

## Paso 11. Guardar y cargar los pesos

Mismo `model.c`.

- [x] `model_save` y `model_load` escriben la marca `SLM1`, `V`, `C`, `H`, los caracteres y `w1`, `b1`, `w2`, `b2`

El vídeo se olvidó de esto y tenía que reentrenar en cada ejecución. El fichero es binario, con un encabezado y luego los floats en el orden en que los creaste.

Un encabezado razonable:

- 4 bytes de marca, por ejemplo `SLM1`, para no leer un fichero cualquiera
- `int32` de `V`, `C` y `H`
- `int32` de `vocab_size` otra vez no: ya va `V`. A continuación, `V` bytes con los caracteres, en el orden de `chars`

Después, en este orden y sin huecos: todos los floats de `W1`, luego `b1`, luego `W2`, luego `b2`.

`model_save(model, corpus, path)` escribe eso. `model_load(path)` lee la marca, crea un modelo con esas tres dimensiones, lee los caracteres a un corpus mínimo (basta el vocabulario, sin el texto original) y lee los pesos. Generar no vuelve a abrir Shakespeare.

Si la marca no coincide, o el número de floats leídos no es el esperado, termina con un mensaje. Es mejor un error claro que texto generado con los pesos interpretados al revés.

Comprobación: entrena el juguete unas centenas de pasos, guarda, carga en un modelo nuevo e imprime `W1(0, 0)` de los dos. Tiene que ser el mismo float. El corpus cargado decodifica los mismos índices.

Fallo típico: guardar las dimensiones en un `int` de la máquina y leerlas en otro orden, o escribir el struct entero de golpe. El struct tiene punteros: volcarlo con `fwrite(&model)` guarda direcciones, no pesos. Escribe campo a campo.

## Paso 12. Generar, con la ventana que se desplaza

Archivos nuevos: `generate.h`, `generate.c`. El modo `generate` de `main.c` entra aquí. También lo usa `overfit` para la frase de prueba.

- [x] `generate` en `src/generate.c` rellena el buffer, codifica, llama a `model_forward` y desplaza la ventana

La generación reutiliza `model_forward`. No usa la pérdida ni los gradientes.

`generate(model, corpus, prompt, n_chars, temperature, greedy)`:

- Crea un buffer de `C` caracteres. Si el prompt es más corto que `C`, rellena por la izquierda con espacios. Si es más largo, quédate con los últimos `C`. El vídeo arrancó el juguete con `HELL` y un contexto de 6, así que el prompt puede no llenar la ventana.
- Repite `n_chars` veces:
  1. Codifica el buffer a índices. Si algún carácter del prompt no está en el vocabulario, dilo y para.
  2. Pásalo a one-hot y haz la pasada hacia adelante.
  3. Elige el siguiente índice con una de las tres reglas de abajo.
  4. Decodifica ese índice a carácter, imprímelo y desplaza el buffer: todos un puesto a la izquierda, el nuevo carácter entra por la derecha.

Las tres reglas, en el orden en que el vídeo las fue necesitando:

- Avariciosa (`greedy`): el índice del logit mayor, o de la probabilidad mayor, es lo mismo. En el juguete ya memorizado, generar desde `Hell` tiene que seguir con algo muy parecido a `o, hello`. En Shakespeare esta regla tartamudea, porque el máximo se repite para siempre. El vídeo obtuvo un texto que no cambiaba.
- Muestreo: tira un número al azar en `[0, 1)` y recorre la probabilidad acumulada de `probs`. La primera casilla cuya acumulada supere el número es la elegida. Dos ejecuciones con la misma semilla de `srand` coinciden. Sin semilla fija, cambian. Fue lo que rompió el tartamudeo.
- Temperatura: copia los logits, divide cada uno por `T` y haz softmax sobre la copia. Luego muestrea. `T` cercano a 0 se parece a la regla avariciosa. `T = 1` es la distribución del modelo. `T` mayor aplana y mete signos raros, que es lo que el vídeo vio al subirla. Rechaza `T <= 0`.

Imprime el buffer en las primeras generaciones del juguete, una línea por carácter. Si el texto sale basura pero la pérdida del paso 10 era casi cero, el fallo está en este desplazamiento, no en la red. Fue la otra hora perdida del vídeo.

Comprobación doble:

- Juguete, avaricioso, prompt `Hell`: continúa la frase memorizada.
- El mismo modelo, semilla fija, dos ejecuciones de muestreo: el mismo texto. Cambias la semilla: cambia el texto.

Fallo típico: volver a codificar el prompt entero en cada paso, en vez del buffer ya desplazado. El modelo entonces no ve lo que acaba de escribir y repite la primera letra.

## Paso 13. Entrenar Shakespeare

`main.c`, modo `train`.

- [x] El entrenamiento de 500000 pasos está en `src/main.c`, comentado. El `main` que corre carga `models/tinyshakespeare.bin` y llama a `generate`

Cuando el juguete se memoriza y se regenera, el mismo binario entrena el corpus grande. No cambies matemáticas entre el paso 10 y este. Solo cambian el fichero, las dimensiones y el número de pasos.

Valores por defecto, los de la configuración final del vídeo:

- contexto `8`
- ocultas `128`
- pasos `500000`
- learning rate el que haya sobrevivido al juguete, de partida `0.01`
- guardar al terminar en `model.bin`, y también cada 100 mil pasos en `model-stepN.bin`, para no perder una corrida larga

Flags sencillos, leídos en `main` con `strcmp`, bastan: `--steps`, `--context`, `--hidden`, `--lr`, `--out`. Si no quieres un parser, tres argumentos posicionales también valen, siempre que el modo `overfit` siga pudiendo correr sin ellos.

Qué tienes que ver en la consola:

- al empezar, `V` cerca de 65 y pérdida cerca de 4
- a los pocos miles de pasos, una media por debajo de 3
- hacia el final, más baja todavía. El vídeo, con 128 ocultas y 500 mil pasos, vio el error más bajo de todas sus pruebas. No hay un número mágico que copiar: tiene que bajar respecto del 4 inicial y quedarse estable, sin `NaN`

El orden de experimentos del vídeo, por si quieres repetirlos y ver el efecto con tus ojos, una vez la corrida base funciona:

- pasos: 100 mil, luego 200 mil, luego 500 mil
- contexto: 6 y después 8. Cambiarlo obliga a entrenar otra red
- ocultas: 32, luego 64, luego 128. Cada subida bajó el error, y 128 dio el texto más reconocible

Genera al acabar, con temperatura 1 y un prompt como `ROMEO:`. El texto tiene que cambiar entre dos semillas. A trozos se parece a una obra: nombres seguidos de dos puntos, saltos de línea, palabras a medias. No va a ser Shakespeare de verdad. El propio vídeo dice que este tamaño se queda en el techo de lo que una sola capa oculta puede hacer.

Un segundo texto cualquiera, pasado por el mismo modo `train`, es el “dataset propio” del final del vídeo. El cargador ya acepta cualquier ruta. No hace falta Daily Dialogue para dar el sistema por cerrado.

Comprobación final de integración, en este orden:

1. La multiplicación 2×3 por 3×2 da `[[58, 64], [139, 154]]`, y la incompatible aborta.
2. Codificar y decodificar un fragmento de Shakespeare es la identidad, y `V` ronda 65.
3. Una pasada con pesos nuevos da pérdida cerca de `ln(V)` y probabilidades que suman 1.
4. El gradiente analítico de un peso de `W1`, de `W2`, de `b1` y de `b2` coincide con la diferencia finita.
5. `overfit` lleva “Hello, hello” cerca de pérdida 0, y generar desde `Hell` continúa la frase.
6. Guardar, cargar y generar con la misma semilla produce el mismo texto.
7. `train` sobre Shakespeare empieza cerca de 4 y baja. Con temperatura 1, dos semillas dan dos textos distintos.

## Paso 14. Dejar escrito cómo encaja

Archivo: [estructura.md](estructura.md).

- [x] `estructura.md` describe la red de una capa, el guardado y `generate`

Cuando el paso 13 esté comprobado, escribe ahí, en prosa corta:

- para qué existe cada archivo
- el orden de las llamadas en `train` y en `generate`
- las decisiones que ya no quieres volver a discutir: one-hot en vez de una tabla de embeddings aprendida, una ventana por paso, softmax con la resta del máximo, gradiente `p - y`, pesos iniciales en `[-0.1, 0.1]`, formato del `.bin`

No lo escribas antes. Si lo escribes a mitad, documentarás una forma de matriz que luego cambiaste.

## Segunda parte. Un chatbot que contesta en voz de personaje

Los pasos 0 a 14 construyen la red del vídeo y se quedan como están. Cuando esa red ya baja la pérdida de Shakespeare y el texto se reconoce, lo que el vídeo aparcó tiene sitio. El one-hot se sustituye por una tabla de embeddings sin tocar la vuelta atrás de `W2`. La capa oculta es el sitio donde entra un bloque de atención. El lote y Adam entran cuando esa red ya no cabe en un solo ejemplo y una tasa fija.

Sigue siendo C puro. Las derivadas se escriben a mano. Cada paso se comprueba con el juguete «Hello, hello» antes de gastar una corrida larga. Atención y Adam no se tocan hasta que el embedding y el lote tienen el gradiente bien. Un tokenizador BPE se queda fuera: el vocabulario sigue siendo el de bytes, unos 65 caracteres.

Entrenar solo con `data/tinyshakespeare.txt` enseña a continuar una obra, no a contestar a una persona. El corpus de diálogo se fabrica emparejando parlamentos consecutivos de ese mismo texto: una línea marcada `USER:` y la réplica del personaje (`ROMEO:`, `JULIET:`). El personaje fijo entra en el prompt. Así el modelo responde a la última intervención en vez de seguir escribiendo la obra.

El producto es un programa de consola. Escribes una línea y el personaje contesta con otra, hasta el salto de línea. Esa réplica vuelve al contexto. El contexto de esta segunda parte son unas pocas decenas de caracteres, así que recuerda un intercambio corto y olvida lo anterior. Con la misma semilla repite la respuesta. Con otra, el texto cambia.

El techo hay que tenerlo presente. Un transformer de dos o tres bloques, entrenado en CPU sobre cerca de un millón de caracteres, puede sostener ese intercambio con dicción de obra. Muchas respuestas parecerán el verso siguiente de una escena, no una contestación a lo que has preguntado. No entiende instrucciones modernas, no recuerda una conversación larga y no sabe nada que no esté en esas obras. «Serio» aquí significa la arquitectura de un chatbot y la voz de un personaje, no la fluidez de un modelo grande.

Los archivos nuevos viven en `src/`, al lado del código que ya corre. Un `.bin` de la primera parte no sirve: cambian las formas y el fichero gana la tabla de embeddings.

## Paso 15. La tabla de embeddings

Archivos: `src/model.h`, `src/model.c`, `src/vocab.c`, `src/generate.c`.

La entrada deja de ser un one-hot de `C * V` números, casi todos a cero. Hay una matriz `E` de `V` filas y `D` columnas. Cada fila es el vector de un carácter. `D = 16`. Se inicializa como `W1`, con uniformes en `[-0.1, 0.1]`.

Para una ventana de índices `id_0 ... id_{C-1}` la entrada `x` es la concatenación de esas filas:

```text
x = [ E[id_0] | E[id_1] | ... | E[id_{C-1}] ]
```

`x` mide `1` fila y `C * D` columnas. Con `C = 8` son 128 números, no 520. `W1` pasa de `(C * V, H)` a `(C * D, H)`. De `W1` en adelante la cuenta es la de siempre: `z1 = x W1 + b1`, ReLU, `z2 = h W2 + b2`, softmax, pérdida `-log(p[objetivo])`, gradiente de los logits `p - y`.

La vuelta atrás nueva es la de la tabla. El mismo camino que produce `dx` desde la oculta y `W1` transpuesta da un vector de `C * D`. Se parte en `C` trozos de `D`. El trozo `t` se suma en la fila `dE[id_t]`. Si el mismo carácter sale dos veces en la ventana, su fila recibe los dos trozos. El paso hace `E -= lr * dE`, igual que con `W1`.

`model_save` y `model_load` escriben y leen `E` junto a los demás pesos, después de los caracteres del vocabulario y antes de `W1`. Un fichero viejo, sin ese bloque, se rechaza.

`generate` deja de construir el one-hot. Codifica el buffer y copia las filas de `E` en `x`.

Cambios sobre el código de ahora. En `src/model.h` el campo `E` ocupa el sitio de `w1` y el comentario dice `(C*D, H)`. `src/model.c` sigue usando `model->w1`. Hay que separar las dos matrices.

- [x] Devolver `w1` a `Model` y declarar `E` y `dE` aparte, con forma `(V, 16)`. `w1`, `dw1` y `x` pasan de `C * V` columnas a `C * 16`. `model_create` inicializa `E` con `matrix_rand_uniform` en `[-0.1, 0.1]`.
- [x] Rellenar `x` copiando la fila `E[id_t]` en el tramo `t * 16`. `model_train_steps` deja de crear el one-hot y de llamar a `vocab_window_to_one_hot`.
- [x] Pasar `input_ids` a `model_step`. El vector que hoy sale de `dh * W1` transpuesta se parte en trozos de 16 y cada trozo se suma en `dE[id_t]`. El descenso resta `lr * dE`.
- [x] `model_save` y `model_load` escriben y leen `E` después de los caracteres y antes de `w1`. Un fichero sin ese bloque hace fallar `model_load`.
- [x] `generate` deja de llamar a `vocab_window_to_one_hot` y rellena `x` desde `E`.
- [x] `src/test_model.c` cambia la forma esperada de `w1` a `(C*D, H)` y añade la diferencia finita de un elemento de `E`.

Comprobación, en este orden:

1. Una pasada con pesos nuevos da pérdida cerca de `ln(V)` y probabilidades que suman 1.
2. La diferencia finita de un elemento de una fila de `E` coincide con el gradiente analítico, con el mismo criterio del paso 9 (error relativo por debajo de `1e-2`, y el analítico no es cero).
3. El juguete «Hello, hello» vuelve a pérdida cerca de 0, y generar desde `Hell` continúa la frase.

Fallo típico: sumar el trozo de `dx` en la columna `t` en vez de en la fila del carácter `id_t`. El gradiente de `E` entonces no coincide con la diferencia finita, y el juguete no memoriza.

## Paso 16. Un lote de ventanas

Archivos: `src/model.h`, `src/model.c`.

Hasta aquí cada paso mira una ventana, calcula el gradiente y mueve los pesos. Un lote mira `B` ventanas, suma los gradientes y divide por `B` antes de la única actualización. `B = 16` es el valor de partida.

La caché deja de ser una sola muestra. Activaciones, logits y los gradientes de una ventana no pueden pisar los de otra. Lo más simple en este código es repetir la pasada y la vuelta atrás `B` veces, acumulando en `dE`, `dW1`, `db1`, `dW2` y `db2`, y hacer el descenso al acabar el lote. No hace falta una matriz de `B` filas todavía.

- [ ] Separar en `model_step` el cálculo del gradiente y el descenso. Hoy la misma función pisa `dw1`, `dh`, `dw2` y `dz2` y resta `lr` antes de volver.
- [ ] `model_train_steps` repite muestreo, forward y gradiente `B` veces, acumula `dE`, `dw1`, `dh`, `dw2` y `dz2`, divide por `B` y entonces resta `lr`. El valor de partida es `B = 16`.
- [ ] Añadir en `src/test_model.c` el caso `B = 1`: el gradiente de `E`, `w1` y `w2` coincide con el de un paso suelto sobre la misma ventana.

Comprobación: con `B = 1`, el gradiente de `E`, de `W1` y de `W2` coincide con el de un paso suelto sobre la misma ventana y el mismo objetivo. El juguete sigue llegando cerca de pérdida 0.

Fallo típico: dividir por `B` y además hacer el descenso dentro del bucle. La tasa efectiva queda `B` veces más pequeña y el juguete baja mucho más despacio que en el paso 15.

## Paso 17. Un bloque de atención causal

Archivos nuevos: `src/attention.h`, `src/attention.c`. Se apoyan en las matrices que ya existen. `src/model.c` deja de usar la capa oculta única como única transformación de `x`.

La entrada del bloque es la secuencia de embeddings, `C` filas de `D` columnas, no el vector concatenado. Cada posición `t` produce un vector de salida de `D` números que solo puede mirar las posiciones `0 ... t`.

La cuenta, con una sola cabeza para poder comprobarla a mano:

- Tres matrices `Wq`, `Wk`, `Wv`, cada una `(D, D)`, y sus sesgos de `D` números.
- `q = x Wq + bq`, `k = x Wk + bk`, `v = x Wv + bv`. Cada una sale `(C, D)`.
- Puntuación entre `t` e `i`: el producto escalar de la fila `t` de `q` y la fila `i` de `k`, dividido por `sqrt(D)`. Si `i > t`, la puntuación es `-inf` y el softmax de esa fila queda a cero. Eso es la máscara causal.
- La salida de la posición `t` es la suma de las filas de `v`, pesada por ese softmax.
- Una proyección `Wo` de `(D, D)` mezcla el resultado.
- Residual: se suma la entrada del bloque. Normalización de capa: a cada fila se le resta su media y se divide por su desviación, con un `epsilon` de `1e-5`, y luego una escala y un sesgo aprendidos de `D` números.

`D = 16` se mantiene. Una cabeza basta en este paso. La salida del bloque alimenta el `W2` de siempre, posición a posición: el logit del siguiente carácter sale de la última posición, igual que antes salía de la ventana entera.

Las derivadas se escriben a mano. El softmax con máscara tiene el mismo gradiente que el softmax de la primera parte, puesto a cero donde la máscara cortó. El residual copia el gradiente hacia la entrada y lo suma al que vuelve de la proyección. La normalización de capa tiene derivada respecto de la fila, de la escala y del sesgo.

- [ ] Crear `src/attention.h` y `src/attention.c` con `Wq`, `Wk`, `Wv`, `Wo` de `(16, 16)`, sus sesgos, y la escala y el sesgo de la normalización.
- [ ] `attention_forward` calcula las puntuaciones, pone `-inf` donde `i > t` y solo entonces hace softmax. `attention_backward` escribe el gradiente del softmax enmascarado, del residual y de la normalización.
- [ ] `model_forward` deja de usar `x * w1` y ReLU como única transformación. Llama al bloque con la secuencia `(C, 16)` y saca el logit de la última fila con `w2`.
- [ ] Añadir `src/test_attention.c` al `Makefile`. Comprueba la máscara con 3 posiciones y la diferencia finita de un elemento de `Wq`.

Comprobación, con una secuencia de 3 posiciones y pesos fijos que puedas calcular a mano:

- La salida de la posición 0 no cambia si modificas la entrada de la posición 1 o de la 2.
- La salida de la posición 1 cambia si modificas la posición 0, y no cambia si modificas la posición 2.
- El gradiente analítico de un elemento de `Wq` coincide con la diferencia finita.

Fallo típico: aplicar la máscara después del softmax, poniéndola a cero y sin renormalizar. La posición 0 entonces sigue dependiendo del futuro, y la primera comprobación falla.

## Paso 18. Varias capas y Adam

Archivos: `src/attention.c`, `src/model.c`.

Se apilan 2 bloques como el del paso 17. Tres si el juguete sigue memorizando con dos. Cada bloque tiene sus propias `Wq`, `Wk`, `Wv`, `Wo`, sesgos, escala y sesgo de normalización. La salida de uno es la entrada del siguiente. El contexto sube de 8 a 64 caracteres. `D` sigue en 16. La cabeza sigue siendo una hasta que esta comprobación pase. Una segunda cabeza, partiendo `D` en dos mitades de 8, es una variante posterior, no un requisito de este paso.

Adam sustituye al descenso con tasa fija. Por cada peso `w` se guardan dos momentos, a cero al crear el modelo:

- `m = 0.9 * m + 0.1 * g`
- `v = 0.999 * v + 0.001 * g * g`
- la corrección de sesgo divide `m` por `1 - 0.9^t` y `v` por `1 - 0.999^t`, con `t` el número de actualización, empezando en 1
- `w -= lr * m_corregido / (sqrt(v_corregido) + 1e-8)`

`lr` de partida `0.001`. Los momentos se guardan en el `Model`, no en el `.bin`: al cargar, vuelven a cero.

- [ ] Guardar en `Model` un array de 2 bloques. La salida de uno es la entrada del siguiente. El contexto de partida pasa a 64 en la llamada de `main`, no dentro de `model_create`.
- [ ] Reservar `m` y `v`, a cero, por cada peso de `E`, de `w2` y de cada bloque. `model_load` los deja a cero y no los lee del fichero.
- [ ] Sustituir los bucles `w -= lr * g` de `model_step` por Adam, con `t` empezando en 1, `lr = 0.001` y `epsilon = 1e-8`.

Comprobación:

- Una pasada con pesos nuevos da pérdida cerca de `ln(V)`.
- El juguete baja y se queda estable, sin `NaN`, antes de lanzar Shakespeare.
- Con contexto 64 el programa corre un lote entero sin pedir una forma incompatible.

Fallo típico: usar `t = 0` en la corrección de sesgo. La división es por cero en la primera actualización y la pérdida pasa a `NaN` en el primer lote.

## Paso 19. El corpus de diálogo

Archivo nuevo: `src/dialogue.c`, con su cabecera. Lee `data/tinyshakespeare.txt` y escribe otro texto, `data/dialogue.txt`, que es el que entrenará el modo nuevo.

En la obra un parlamento empieza por un nombre en mayúsculas y dos puntos, en su propia línea (`ROMEO:`). El texto que sigue, hasta el próximo nombre, es lo que ese personaje dice. Se emparejan parlamentos consecutivos: el primero se marca como usuario y el segundo como la réplica.

Una muestra queda así, en bytes, con los saltos de línea del propio texto:

```text
USER:
<parlamento anterior>
ROMEO:
<réplica>
```

El nombre de la réplica es el del personaje que habla, no siempre Romeo. Cada muestra termina en esa réplica y en un salto de línea. Se descartan las parejas cuyo parlamento esté vacío. El vocabulario se construye sobre `dialogue.txt` con `corpus_build_vocab`. Tiene que seguir saliendo el mismo juego de bytes de la obra, porque no se ha añadido ningún carácter que el texto no tuviera ya: `U`, `S`, `E`, `R` y el espacio ya están en Tiny Shakespeare.

- [ ] Crear `src/dialogue.h` y `src/dialogue.c`. Un parlamento es una línea de nombre en mayúsculas terminada en `:`, más el texto hasta el siguiente nombre.
- [ ] Escribir `data/dialogue.txt` emparejando parlamentos consecutivos como `USER:` y el nombre real de la réplica. Saltar parejas vacías.
- [ ] Añadir el fichero al `Makefile` y un test que cargue una muestra con `corpus_load`, compruebe que termina en la réplica y que `corpus_build_vocab` deja `V` cerca de 65.

Comprobación: las primeras muestras del fichero terminan en la réplica, el nombre que precede a esa réplica es el del segundo parlamento, y codificar y decodificar una muestra es la identidad. `V` sigue cerca de 65.

Fallo típico: tratar cada línea como un parlamento. En la obra un parlamento ocupa varias líneas, y partir por línea mete `USER:` en medio de una frase.

## Paso 20. Entrenar y charlar

Archivos: `src/main.c`, `src/generate.c`.

El modo `train` de esta parte lee `data/dialogue.txt`, crea el modelo del paso 18 y entrena. Valores de partida: contexto `64`, `D = 16`, dos bloques, lote `16`, Adam con `lr = 0.001`, los pasos que hagan falta para ver la pérdida bajar desde `ln(V)` y estabilizarse. Se guarda en `models/dialogue.bin`, con la tabla `E` y los pesos de cada bloque. También cada cierto número de pasos, como en el paso 13, para no perder la corrida.

El modo `chat` carga ese fichero y no entrena. Pide el nombre del personaje, una sola vez. El prompt inicial es ese nombre seguido de dos puntos. En cada turno:

1. Lee una línea del usuario.
2. La añade al contexto como `USER:` y el texto, y abre la réplica con el nombre del personaje y dos puntos.
3. Genera con temperatura 1 hasta el salto de línea, o hasta `n` caracteres si la réplica no termina. `n = 200` basta.
4. Imprime la réplica y la deja en el contexto, para que el turno siguiente la vea.
5. Si el contexto supera los 64 caracteres, se queda con los últimos 64. Lo que no cabe se olvida. Es el límite dicho arriba, no un fallo.

- [ ] En `src/main.c`, un modo `train` carga `data/dialogue.txt`, crea el modelo del paso 18 y llama a `model_train_steps`. Guarda `models/dialogue.bin` al terminar y cada cierto número de pasos. Hoy `model_save` solo se llama una vez y ese entrenamiento está comentado.
- [ ] `generate` acepta parar al escribir `\n`, con un tope de 200 caracteres.
- [ ] El modo `chat` de `main` pide el personaje una vez, lee una línea, la añade al buffer como `USER:`, abre la réplica con el nombre y dos puntos, genera, y deja esa réplica en el buffer. Si el texto pasa de 64 caracteres, se queda con los últimos 64.

Comprobación:

- La misma semilla y la misma línea del usuario repiten la misma réplica.
- Dos líneas distintas no producen el mismo texto.
- Una réplica es una sola línea. No sigue escribiendo el parlamento del usuario.

Fallo típico: generar sin volver a meter la réplica en el buffer. El segundo turno no ve lo que el personaje acaba de decir y contesta como si el diálogo empezara de cero.

## Paso 21. Dejar escrito el chatbot

Archivo: [estructura.md](estructura.md).

Solo cuando el paso 20 esté comprobado. En prosa corta:

- [ ] Reescribir en `estructura.md` las viñetas que todavía describen la red de una capa, el one-hot y el `.bin` sin `E`.

- para qué existen `attention` y `dialogue`, y el orden de las llamadas en `train` y en `chat`
- las formas nuevas: `E` de `(V, 16)`, contexto 64, dos bloques, lote 16, Adam con momentos que no se guardan
- el formato del `.bin`, que ahora incluye `E` y los pesos de cada bloque
- el techo: un intercambio corto, dicción de obra, sin memoria más allá de la ventana

No lo escribas antes. El paso 14 documentó la red de una capa. Este paso documenta la que de verdad corre.
