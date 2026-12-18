# Modelos de regresión para ao5 en speecubing

![](cuberos.gif)

El speedcubing es la práctica y disciplina competitiva de resolver el cubo de Rubik y otros rompecabezas mecánicos relacionados en el menor tiempo posible. Quienes lo practican se llaman speedcubers y combinan agilidad mental, memoria, algoritmos y destreza motriz. La World Cube Association (Asociación Mundial del Cubo) es una organización sin fines de lucro que regula y organiza competiciones oficiales de speedcubing y rompecabezas mecánicos (como el cubo de Rubik) en todo el mundo.

## Objetivo

La categoría $3\times3$ es la modalidad principal y más popular del speedcubing, en la que se resuelve el cubo Rubik estándar (3 capas de alto, 3 de ancho y 3 de profundidad) usando ambas manos y a máxima velocidad.

El Ao5 (*Average of 5*) es el promedio de 5 resoluciones en los que se descartan el mejor y el peor tiempo, promediando únicamnete los 3 tiempos restantes. Es el formato estándar oficial de la WCA para determinar el ranking de esta categoría.

Los resultados oficiales de las competencias están subidos en [este link](https://www.worldcubeassociation.org/export/results). Este dataset contiene el historial de cada uno de los competidores, y un conjunto de información asociada como la fecha, los resultados y la localización del evento. Por simplicidad, se tendrá en cuenta los datos de una categoría en particular -3x3- y una sóla etapa del evento: la primera ronda.

Cada ronda cuenta con 5 intentos, a partir de los cuales se calcula el Ao5. El resultado de esta operación se utiliza para determinar si el competidor avanza a la próxima ronda, de acuerdo a si supera un threshold determinado previamente. El Ao5 de la última ronda es el que se utiliza para determinar el podio.

Cabe preguntarse si, dado el historial de un cubero en las primeras rondas de 3x3, se puede determinar cuál será su próximo Ao5 mediante tres algoritmos de *forecasting*;  ARMA, ARMA _pooled_ y una red neuronal recurrente.


## Preprocesamiento y filtrado(armado_dataset.ipynb)

La tabla original contenía 6.707.395 filas, de columnas : 'id', 'pos', 'best', 'average', 'competition_id', 'round_type_id', 'event_id', 'person_name', 'person_id', 'format_id', 'regional_single_record', 'regional_average_record', 'person_country_id'.

Nos quedamos sólamente con person_id, competition_id, result_id, attempt_number y value.

De esa tabla nos quedamos sólo con la primera ronda de 3x3, del tipo promedio de 5, de los participantes que hayan participado en al menos 6 competencias que no tengan NaN en Ao5. Esto significa que tenemos aproximadamente el 55% de la tabla original.

La tabla tiene una fila por combinación (competición, competidor). Le agregamos en la columna **t** el número de competencia de ese competidor; por ejemplo si fue su primera competencia, t=1. Esta columna es importante para la definición del target: si un competidor asistió a T competencias, el target es la competencia T. Para agregar claridad, se agrega la columa es_target que vale TRUE si t=T.

También agregamos una columna categórica "nivel" que corresponde al nivel del competidor. Esta convención no es estándar; fue elegida únicamente a partir de la cantidad de competencias del competidor, sin tener en cuenta su eficiencia de resolución.

Se agrega únicamente en términos de este trabajo práctico para modelar los distintos comportamientos de los participantes utilizando el modelo ARMA, que no acepta variables categóricas y por ello vamos a tener que tener tres modelos, uno para cada nivel.

Para remover estacionalidad, agregamos la columna "diff": la diferencia entre el resultado de una competencia y la anterior, que aproxima a la derivada de la señal.

Además, para remover estacionalidad ajustamos una *power transform* del tipo Yeo-Johnson. Esto introduce la necesidad de separar en conjuntos disjuntos los datos para evitar el *data leakeage*.

|   | Red neuronal | ARMA | ARMA pooled | Yeo-Johnson |
|---------------|---------------|---------------|---------------|---------------|
| Train | Entrenamiento de la red neuronal | No lo usa: no puede generalizar | No lo usa. | Aplicación sobre los datos, sin reajustar. |
| Dev | Búsqueda de hiperparámetros | Búsqueda de hiperparámetros | Búsqueda de hiperparámetros | Ajuste |
| Eval | Cálculo de métricas | Ajuste y cálculo de métricas. | Ajuste y cálculo de métricas. | Aplicación sobre los datos, sin reajustar. |

-   No hay un cubero que esté en dos subconjuntos a la vez. Todo su historial va a un único subconjunto, ya sea train, dev o eval.

-   La separación es estratificada por nivel de cubero, manteniendo la proporción original de cada uno (principiante/intermedio/avanzado)

    ![](images/clipboard-2471775323.png){width="208"}

Para poder reproducir el experimento aunque se descarguen versiones más recientes del dataset, el archivo dataset_master.csv registra la clave, la fuente original y la lista del experimento.

### Armar el dataset usando dataset_master.csv (dataset_loader.py)

La función `load_experiment_data` no vuelve a dividir los datos aleatoriamente, lee `dataset_master.csv` y selecciona las filas cuya columna `lista` coincide con los nombres solicitados. Tampoco vuelve a ajustar los transformadores.

Los transformadores Yeo-Johnson se ajustan una sola vez, por nivel, con el historial del conjunto `desarrollo`, excluyendo las filas `es_target`. Los mismos parámetros se aplican a `train`, `desarrollo` y `eval`.

Por ejemplo, si se quiere obtener el historial de los cuberos del conjunto de train que son principiantes, hacemos:\

`train = load_experiment_data([ "train_principiante", "train_intermedio", "train_avanzado"],transform= True)`

`principiantes=train[train["nivel"]=="principiante"]`

Para cargar solo algunos cuberos sin cargar y agrupar todas las filas del export de la WCA a la vez, se puede pasar `person_ids=["2013DIPI01"]`; el nivel se conserva a partir de la lista registrada en `dataset_master.csv`. Como el TSV no tiene índice por cubero, el archivo todavía debe recorrerse por bloques.

Todos los notebooks salvo armado_dataset.ipynb deben utilizar esta función.

Las columnas del dataset armado con load_experiment_data son:\
`person_id,``competition_id,result_id`: identificadores de la competición, el resultado y el cubero que lo hizo

`average:` Average of 5.

`nivel:` Si el *speedcuber* está en el 25% con menos competencias, es principiante. Si está en el 25% con más competencias, es intermedio. Todo lo que está en el medio es intermedio.

`diff` Cuanto mejoró/empeoró un resultado con respecto al anterior. Es esencialmente la resta entre los dos.

`es_target`: TRUE si es la última competencia en la que participó.

`lista:` a qué subconjunto pertenece ese dato, de entre

-   `train_principiante`, `train_intermedio`, `train_avanzado`

-   `desarrollo_principiante`, `desarrollo_intermedio`, `desarrollo_avanzado`

-   `eval_principiante`, `eval_intermedio`, `eval_avanzado`

`diff_transformado (si transform=True):` Transformación de Yeo-Johnson aplicada a diff.\

## Análisis exploratorio (EDA.ipynb)

![](images/clipboard-429147160.png)

Se estudia la distribución de los datos, separando por nivel de cubero.

Se calcula el test de Dickey-Fulley para testear estacionariedad. Es importante porque los modelos ARMA tienen como precondición que la serie sea estacionaria.

Serie estacionaria

:   Serie de tiempo cuyas propiedades estadísticas básicas (media, varianza y autocavarianza) se mantienen constantes a lo largo del tiempo, sin tendencias ni patrones que cambien según el momento en que se observe.

Se calcula la autocorrelación total y parcial para un único cubero.

## Modelos utilizados

### 1)Baseline (baseline.ipynb)

Para tener un piso de rendimiento, se prueban dos modelos ingenuos:

B1: El promedio de los cinco Ao5 previos al target. $\hat{y_n}=\frac{\sum_{i=1}^{i=6}y_{n-i}}{5}$

B2: El Ao5 justo anterior al target. $\hat{y_n}=y_{n-1}$.

### 2)ARMA

ARMA(p,q) estima el target $y_t$ de la serie mediante una combinación lineal de p términos previos, sumados a una combinación lineal de q errores de predicción. 
$$
\hat{y_t}=\hat{\mu} + \sum_{i=t-1}^{t-p}\hat{\phi_{-(i-t)}} y_{i}  + \sum_{i=t-1}^{t-q}\hat{\theta_{-(i-t)}} \epsilon_{i}\tag{3}
$$
$$
\epsilon_t=y_t-\hat{y_t}
$$

### 3)ARMA pooled

Trata todos los datos como una sola gran serie de tiempo. Asume que los coeficientes son iguales para todos los individuos o grupos\
Ignora las diferencias para cada sujeto u objeto de estudio.\
Ideal si se cree que no existen diferencias importantes entre los grupos analizados.\
**Qué significa pooled** Se le dice *pooled* porque apila datos de muchos individuos (en este caso, cuberos) observados sobre el mismo periodo( en este caso, su t-ésimo torneo individual) en un sólo dataset grande.
- **Parámetros compartidos**: En vez de ajustar un modelo por cada cubero, un pooled ARMA asume que todas las entidades comparten los mismos parámetros AR(p) y MA (q).\
- **Eficiencia** Este aproach aumenta la cantidad de cuberos que tenemos disponibles para trabajar (ver ejemplo más adelante) y es más estable cuando las series individuales son cortas o ruidosas.  
Los requerimientos para este algoritmo son **estacionaridad** y **homogeneidad entre grupos** (principiantes, intermedios, avanzados).



### 4)Red neuronal recurrente con celdas LSTM

## Evaluacion (evaluacion.ipynb)

Se realiza bootstrap pareado para generar intervalos de confianza del rmse en cada modelo.

Si bien los modelos predicen diferencias, convertimos las predicciones a la escala original (invertir yeo-johnson y sumar el último average histórico) para poder comparar e interpretar los resultados.

### Trazabilidad de ejecuciones

Cada carpeta `resultados/run_*` contiene un `dataset_manifest.json` con los lambdas de Yeo-Johnson, la configuración del modelo y los parámetros seleccionados. Los archivos `dataset_master` y `transformers` se archivan con nombres basados en SHA-256 en `resultados/artifacts`; los datos procesados exactos se guardan comprimidos en `resultados/datasets` y se reutilizan entre ejecuciones con el mismo contenido. Para recuperar una corrida, se deben conservar juntos `resultados`, `resultados/artifacts` y `resultados/datasets`. Estas carpetas están excluidas de Git, por lo que necesitan respaldo independiente.
