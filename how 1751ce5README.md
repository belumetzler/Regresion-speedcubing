[33mcommit db7bff4b42aba72eed527d2fbaca1ab3ecf79271[m
Author: Belén Metzler <metzlerbelen@gmail.com>
Date:   Sat Dec 5 13:19:29 2026 -0300

    update readme

[1mdiff --git a/README.md b/README.md[m
[1mindex 55337a3..785af38 100644[m
[1m--- a/README.md[m
[1m+++ b/README.md[m
[36m@@ -10,11 +10,43 @@[m [mLa categoría $3\times3$ es la modalidad principal y más popular del speedcubin[m
 [m
 El Ao5 (*Average of 5*) es el promedio de 5 resoluciones en los que se descartan el mejor y el peor tiempo, promediando únicamnete los 3 tiempos restantes. Es el formato estándar oficial de la WCA para determinar el ranking de esta categoría.[m
 [m
[31m-Los resultados oficiales de las competencias están subidas a la [página oficial](https://www.worldcubeassociation.org/){.uri} de la WCA.[m
[32m+[m[32mLos resultados oficiales de las competencias están subidos en [este link](https://www.worldcubeassociation.org/export/results). Este dataset contiene el historial de cada uno de los competidores, y un conjunto de información asociada como la fecha, los resultados y la localización del evento. Por simplicidad, se tendrá en cuenta los datos de una categoría en particular -3x3- y una sóla etapa del evento: la primera ronda.[m
 [m
[31m-Cabe preguntarse si, a partir del historial (de Ao5's) de un determinado competidor en la categoría $3 \times 3$, se puede predecir el siguiente Ao5. En este repositorio se exploran algunas formas de abarcar este problema.[m
[32m+[m[32mCada ronda cuenta con 5 intentos, a partir de los cuales se calcula el Ao5. El resultado de esta operación se utiliza para determinar si el competidor avanza a la próxima ronda, de acuerdo a si supera un threshold determinado previamente. El Ao5 de la última ronda es el que se utiliza para determinar el podio.[m
 [m
[31m-## EDA.ipynb [m
[32m+[m[32mCabe preguntarse si, dado el historial de un cubero en las primeras rondas de 3x3, se puede determinar cuál será su próximo Ao5 mediante distintos algoritmos de *forecasting*.[m
[32m+[m
[32m+[m[32m## Armado del dataset (armado_dataset.ipynb)[m
[32m+[m
[32m+[m[32mLa tabla original contenía 6.707.395 filas, de columnas : 'id', 'pos', 'best', 'average', 'competition_id', 'round_type_id', 'event_id', 'person_name', 'person_id', 'format_id', 'regional_single_record', 'regional_average_record', 'person_country_id'.[m
[32m+[m
[32m+[m[32mNos quedamos sólamente con person_id, competition_id, result_id, attempt_number y value.[m
[32m+[m
[32m+[m[32mDe esa tabla nos quedamos sólo con la primera ronda de 3x3, del tipo promedio de 5, de los participantes que hayan participado en al menos 6 competencias que no tengan NaN en Ao5. Esto significa que tenemos aproximadamente el 55% de la tabla original.[m
[32m+[m
[32m+[m[32mLa tabla tiene una fila por combinación (competición, competidor). Le agregamos en la columna **t** el número de competencia de ese competidor; por ejemplo si fue su primera competencia, t=1. Esta columna es importante para la definición del target: si un competidor asistió a T competencias, el target es la competencia T. Para agregar claridad, se agrega la columa es_target que vale TRUE si t=T.[m
[32m+[m
[32m+[m[32mTambién agregamos una columna categórica "nivel" que corresponde al nivel del competidor. Esta convención no es estándar; fue elegida únicamente a partir de la cantidad de competencias del competidor, sin tener en cuenta su eficiencia de resolución.[m
[32m+[m
[32m+[m[32mSe agrega únicamente en términos de este trabajo práctico para modelar los distintos comportamientos de los participantes utilizando el modelo ARMA, que no acepta variables categóricas y por ello vamos a tener que tener tres modelos, uno para cada nivel.[m
[32m+[m
[32m+[m[32mPara remover estacionalidad, agregamos la columna "diff": la diferencia entre el resultado de una competencia y la anterior, que aproxima a la derivada de la señal.[m
[32m+[m
[32m+[m[32mAdemás, para remover estacionalidad ajustamos una *power transform* del tipo Yeo-Johnson. Esto introduce la necesidad de separar en conjuntos disjuntos los datos para evitar el *data leakeage*.[m
[32m+[m
[32m+[m[32m|   | Red neuronal | ARMA | ARMA pooled | Yeo-Johnson |[m
[32m+[m[32m|----|----|----|----|----|[m
[32m+[m[32m| Train | Entrenamiento de la red neuronal | No lo usa: no puede generalizar | No lo usa. | Ajuste. |[m
[32m+[m[32m| Dev | Búsqueda de hiperparámetros | Búsqueda de hiperparámetros | Búsqueda de hiperparámetros |  |[m
[32m+[m[32m| Eval | Cálculo de métricas | Ajuste y cálculo de métricas. | Ajuste y cálculo de métricas. |  |[m
[32m+[m
[32m+[m[32m-   No hay un cubero que esté en dos subconjuntos a la vez. Todo su historial va a un único subconjunto, ya sea train, dev o eval.[m
[32m+[m
[32m+[m[32m-   La separación es estratificada por nivel de cubero, manteniendo la proporción original de cada uno (principiante/intermedio/avanzado)[m
[32m+[m
[32m+[m[32mPara poder reproducir el experimento aunque se descarguen versiones más recientes del dataset, el archivo dataset_master.csv registra la clave, la fuente original y la lista del experimento.[m
[32m+[m
[32m+[m[32m## Análisis exploratorio (EDA.ipynb)[m
 [m
 ## Preprocesamiento[m
 [m
