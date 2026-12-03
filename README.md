# Modelos de regresión para ao5 en speecubing

![](cuberos.gif){width="490"}

El speedcubing es la práctica y disciplina competitiva de resolver el cubo de Rubik y otros rompecabezas mecánicos relacionados en el menor tiempo posible. Quienes lo practican se llaman speedcubers y combinan agilidad mental, memoria, algoritmos y destreza motriz. La World Cube Association (Asociación Mundial del Cubo) es una organización sin fines de lucro que regula y organiza competiciones oficiales de speedcubing y rompecabezas mecánicos (como el cubo de Rubik) en todo el mundo.

## Objetivo

La categoría $3\times3$ es la modalidad principal y más popular del speedcubing, en la que se resuelve el cubo Rubik estándar (3 capas de alto, 3 de ancho y 3 de profundidad) usando ambas manos y a máxima velocidad.

El Ao5 (*Average of 5*) es el promedio de 5 resoluciones en los que se descartan el mejor y el peor tiempo, promediando únicamnete los 3 tiempos restantes. Es el formato estándar oficial de la WCA para determinar el ranking de esta categoría.

Los resultados oficiales de las competencias están subidas a la [página oficial](https://www.worldcubeassociation.org/){.uri} de la WCA.

Cabe preguntarse si, a partir del historial (de Ao5's) de un determinado competidor en la categoría $3 \times 3$, se puede predecir el siguiente Ao5. En este repositorio se exploran algunas formas de abarcar este problema.

## EDA.ipynb 

## Preprocesamiento

## Modelos utilizados

### Baseline

### ARMA

### ARMA pooled

### Red neuronal recurrente con celdas LSTM

## Evaluacion.ipynb

Se realiza bootstrap pareado para generar intervalos de confianza del rmse en cada modelo.

Si bien los modelos predicen diferencias, convertimos las predicciones a la escala original (invertir yeo-johnson y sumar el último average histórico) para poder comparar e interpretar los resultados.
