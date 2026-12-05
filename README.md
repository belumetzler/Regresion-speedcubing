# Modelos de regresión para ao5 en speecubing

![](cuberos.gif){width="490"}

El speedcubing es la práctica y disciplina competitiva de resolver el cubo de Rubik y otros rompecabezas mecánicos relacionados en el menor tiempo posible. Quienes lo practican se llaman speedcubers y combinan agilidad mental, memoria, algoritmos y destreza motriz. La World Cube Association (Asociación Mundial del Cubo) es una organización sin fines de lucro que regula y organiza competiciones oficiales de speedcubing y rompecabezas mecánicos (como el cubo de Rubik) en todo el mundo.

## Objetivo

La categoría $3\times3$ es la modalidad principal y más popular del speedcubing, en la que se resuelve el cubo Rubik estándar (3 capas de alto, 3 de ancho y 3 de profundidad) usando ambas manos y a máxima velocidad.

El Ao5 (*Average of 5*) es el promedio de 5 resoluciones en los que se descartan el mejor y el peor tiempo, promediando únicamnete los 3 tiempos restantes. Es el formato estándar oficial de la WCA para determinar el ranking de esta categoría.

Los resultados oficiales de las competencias están subidos en [este link](https://www.worldcubeassociation.org/export/results). Este dataset contiene el historial de cada uno de los competidores, y un conjunto de información asociada como la fecha, los resultados y la localización del evento. Por simplicidad, se tendrá en cuenta los datos de una categoría en particular -3x3- y una sóla etapa del evento: la primera ronda.

Cada ronda cuenta con 5 intentos, a partir de los cuales se calcula el Ao5. El resultado de esta operación se utiliza para determinar si el competidor avanza a la próxima ronda, de acuerdo a si supera un threshold determinado previamente. El Ao5 de la última ronda es el que se utiliza para determinar el podio.

Cabe preguntarse si, dado el historial de un cubero en las primeras rondas de 3x3, se puede determinar cuál será su próximo Ao5 mediante distintos algoritmos de *forecasting*.

## Armado del dataset (armado_dataset.ipynb)

La tabla original contenía 6.707.395 filas, de columnas : 'id', 'pos', 'best', 'average', 'competition_id', 'round_type_id', 'event_id', 'person_name', 'person_id', 'format_id', 'regional_single_record', 'regional_average_record', 'person_country_id'.

Nos quedamos sólamente con person_id, competition_id, result_id, attempt_number y value.

De esa tabla nos quedamos sólo con la primera ronda de 3x3, del tipo promedio de 5, de los participantes que hayan participado en al menos 6 competencias que no tengan NaN en Ao5. Esto significa que tenemos aproximadamente el 55% de la tabla original.

La tabla tiene una fila por combinación (competición, competidor). Le agregamos en la columna **t** el número de competencia de ese competidor; por ejemplo si fue su primera competencia, t=1. Esta columna es importante para la definición del target: si un competidor asistió a T competencias, el target es la competencia T. Para agregar claridad, se agrega la columa es_target que vale TRUE si t=T.

También agregamos una columna categórica "nivel" que corresponde al nivel del competidor. Esta convención no es estándar; fue elegida únicamente a partir de la cantidad de competencias del competidor, sin tener en cuenta su eficiencia de resolución.

Se agrega únicamente en términos de este trabajo práctico para modelar los distintos comportamientos de los participantes utilizando el modelo ARMA, que no acepta variables categóricas y por ello vamos a tener que tener tres modelos, uno para cada nivel.

Para remover estacionalidad, agregamos la columna "diff": la diferencia entre el resultado de una competencia y la anterior, que aproxima a la derivada de la señal.

Además, para remover estacionalidad ajustamos una *power transform* del tipo Yeo-Johnson. Esto introduce la necesidad de separar en conjuntos disjuntos los datos para evitar el *data leakeage*.

|   | Red neuronal | ARMA | ARMA pooled | Yeo-Johnson |
|----|----|----|----|----|
| Train | Entrenamiento de la red neuronal | No lo usa: no puede generalizar | No lo usa. | Ajuste. |
| Dev | Búsqueda de hiperparámetros | Búsqueda de hiperparámetros | Búsqueda de hiperparámetros |  |
| Eval | Cálculo de métricas | Ajuste y cálculo de métricas. | Ajuste y cálculo de métricas. |  |

-   No hay un cubero que esté en dos subconjuntos a la vez. Todo su historial va a un único subconjunto, ya sea train, dev o eval.

-   La separación es estratificada por nivel de cubero, manteniendo la proporción original de cada uno (principiante/intermedio/avanzado)

Para poder reproducir el experimento aunque se descarguen versiones más recientes del dataset, el archivo dataset_master.csv registra la clave, la fuente original y la lista del experimento.

## Análisis exploratorio (EDA.ipynb)

## Preprocesamiento

## Modelos utilizados

### Baseline

### ARMA

### ARMA pooled

### Red neuronal recurrente con celdas LSTM

## Evaluacion.ipynb

Se realiza bootstrap pareado para generar intervalos de confianza del rmse en cada modelo.

Si bien los modelos predicen diferencias, convertimos las predicciones a la escala original (invertir yeo-johnson y sumar el último average histórico) para poder comparar e interpretar los resultados.
