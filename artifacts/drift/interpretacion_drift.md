# Informe de monitorización y Data Drift

        ## 1. Objetivo

        Analizar posibles cambios en la distribución de las variables
        del dataset Heart Disease mediante Evidently.

        Este análisis es académico y no tiene finalidad diagnóstica.

        ## 2. Datos utilizados

        - Referencia: 242 registros de entrenamiento.
        - Actual: 61 registros reservados.
        - Partición: 80/20 estratificada.
        - Semilla: 42.
        - Variables analizadas: 13.

        El lote actual se ha generado a partir de una copia de los
        datos reservados, sin modificar el dataset original.

        ## 3. Cambio controlado

        Se ha incrementado la variable age en 15 años,
        estableciendo un máximo de 100 años.

        Edad media de referencia: 54.55 años.
        Edad media actual: 69.00 años.

        El cambio se ha introducido exclusivamente para simular
        un desplazamiento en la distribución de los datos.

        ## 4. Método de detección

        Se ha utilizado Evidently 0.7.23 mediante DataDriftPreset.

        Evidently compara las distribuciones de referencia y actuales
        utilizando pruebas estadísticas según el tipo de variable.

        Entre las pruebas observadas se encuentran:

        - Kolmogorov-Smirnov.
        - Chi-cuadrado.
        - Z-test.

        En esta ejecución, las variables señaladas presentan
        valores p inferiores a 0.05.

        Un valor p bajo indica evidencia estadística de diferencias
        entre distribuciones, pero no mide su impacto predictivo.

        ## 5. Resultados

        Se ha detectado drift en 5 de las 13 variables (38.46%).

        Variables detectadas:

        - age: cambio controlado, p-value mostrado aproximadamente 0.
        - ca: p-value 0.012691.
        - restecg: p-value mostrado aproximadamente 0.
        - chol: p-value 0.044617.
        - thal: p-value 0.030977.

        La detección en age es coherente con el cambio artificial
        introducido.

        Las otras variables no se modificaron deliberadamente.
        Sus diferencias pueden estar relacionadas con el muestreo
        y el tamaño reducido del lote actual.

        ## 6. Interpretación

        El análisis confirma que Evidently detecta el desplazamiento
        introducido artificialmente en la edad.

        Sin embargo, detectar drift no significa necesariamente
        que el modelo haya perdido rendimiento.

        Sin etiquetas reales del lote actual modificado no podemos
        calcular su rendimiento predictivo sobre ese lote.

        ## 7. Limitaciones

        El dataset contiene únicamente 303 registros.

        La referencia utiliza 242 registros y el lote actual 61.

        Este tamaño reducido limita la estabilidad de las
        comparaciones estadísticas.

        Además, se analizan 13 variables, por lo que algunas
        alertas pueden aparecer por variaciones de muestreo.

        El lote actual es una simulación y no representa
        necesariamente datos clínicos futuros.

        ## 8. Actuación recomendada

        1. Comprobar la calidad y procedencia de los datos.
        2. Investigar las variables con drift detectado.
        3. Repetir el análisis con nuevos lotes.
        4. Evaluar el rendimiento cuando existan etiquetas.
        5. Considerar el reentrenamiento únicamente si existe
        evidencia suficiente de degradación.

        No se recomienda reentrenar automáticamente ante
        una alerta aislada de drift.

        ## 9. Conclusión

        Se ha implementado un procedimiento reproducible
        de monitorización mediante Evidently.

        El cambio controlado en age ha sido detectado.

        El análisis demuestra cómo identificar desplazamientos
        en las distribuciones, interpretar sus limitaciones
        y proponer actuaciones sin asumir automáticamente
        una pérdida de rendimiento.
        