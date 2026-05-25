"""
Nombre del Alumno: [Reynaldo Oziel Estudillo Dominguez]
Matrícula: [UX25II004]
Fecha: [25/05/2026]
Examen Segundo Parcial - Programación Estructurada
"""
# ==========================================
# 1. IMPORTACIÓN DE BIBLIOTECAS ESTÁNDAR
# ==========================================
import datetime as dt
import math
import random as rd
import statistics as st
import sys
# ==========================================
# 2. DEFINICIÓN DE CONSTANTES
# ==========================================
MAX_EPOCHS = 10
UMBRAL_ERROR_CRITICO = 0.95
# ==========================================
# 3. FUNCIONES DEFINIDAS POR EL USUARIO
# ==========================================
def obtener_info_sistema():
    """
    Usa la biblioteca 'sys' para validar el entorno de ejecución.
    Requisitos: Realizar 3 llamadas distintas a la biblioteca 'sys'.
    """
    # 1. sys.platform: Obtiene la plataforma del sistema operativo
    plataforma = sys.platform
    
    # 2. sys.version: Obtiene la versión actual de Python
    version_python = sys.version
    
    # 3. sys.executable: Muestra la ruta del intérprete de Python
    ruta_interprete = sys.executable
    
    print("--- Información del Sistema ---")
    print(f"Plataforma: {plataforma}")
    print(f"Versión de Python: {version_python.split()[0]}")
    print(f"Ruta del ejecutable: {ruta_interprete}\n")

def simular_metricas_entrenamiento(cantidad_epochs):
    """
    Usa las bibliotecas 'random' y 'datetime' para simular los datos de entrenamiento.
    Requisitos: 3 llamadas a 'random' y 3 llamadas a 'datetime'.
    """
    # 1era llamada datetime: Obtener fecha y hora actual de inicio
    tiempo_inicio = dt.datetime.now()
    
    # 2da llamada datetime: Formatear fecha en formato legible en español
    fecha_formateada = tiempo_inicio.strftime("%d/%m/%Y %H:%M:%S")
    print(f"Inicio de la simulación: {fecha_formateada}\n")
    
    lista_loss = []
    lista_latencias = []
    predicciones = []
    reales = []
    
    # Lista de eventos para usar en random
    eventos_log = ["Epoch exitoso", "Gradiente inestable", "Actualización de pesos"]
    
    for epoch in range(1, cantidad_epochs + 1):
        # 1era llamada random: Probabilidad estocástica (0.0 a 1.0)
        probabilidad_exito = rd.random()
        
        # Validamos si la iteración es exitosa (ej. 80% de éxito)
        if probabilidad_exito > 0.2:
            # 2da llamada random: Generar decimal aleatorio para el loss (0.1 a 1.2)
            loss_actual = rd.uniform(0.1, 1.2)
            latencia = rd.uniform(10.0, 150.0) # ms
            
            # 3era llamada random: Selección aleatoria de un string
            evento = rd.choice(eventos_log)
            
            # Guardamos las métricas
            lista_loss.append(loss_actual)
            lista_latencias.append(latencia)
            
            # Simulamos valores para RMSE (entre 0 y 100)
            predicciones.append(rd.uniform(0, 100))
            reales.append(rd.uniform(0, 100))
            
            print(f"Epoch {epoch}: {evento} | Loss: {loss_actual:.4f}")
        else:
            print(f"Epoch {epoch}: Error de convergencia. Iteración omitida.")
            
    # 3era llamada datetime: Calcular diferencia de tiempo (operación que genera un timedelta)
    tiempo_fin = dt.datetime.now()
    diferencia_tiempo = tiempo_fin - tiempo_inicio
    
    print(f"\nFin de la simulación. Tiempo total: {diferencia_tiempo.total_seconds():.4f} segundos\n")
    
    return lista_loss, lista_latencias, predicciones, reales

def analizar_rendimiento(lista_loss, lista_latencias):
    """
    Usa la biblioteca 'statistics' para analizar el comportamiento del entrenamiento.
    Requisitos: 3 llamadas distintas a la biblioteca 'statistics'.
    Nota: Se agregó lista_latencias como parámetro para cumplir el requisito.
    """
    # Validación clásica (if) para evitar errores matemáticos si la lista es pequeña
    if len(lista_loss) < 2 or len(lista_latencias) == 0:
        print("No hay suficientes datos válidos para el análisis estadístico.")
        return 0, 0, 0
        
    # 1era llamada statistics: Calcular la media
    media_loss = st.mean(lista_loss)
    
    # 2da llamada statistics: Calcular la desviación estándar
    desviacion_loss = st.stdev(lista_loss)
    
    # 3era llamada statistics: Obtener la mediana
    mediana_latencia = st.median(lista_latencias)
    
    return media_loss, desviacion_loss, mediana_latencia

def calcular_rmse(predicciones, reales):
    """
    Usa la biblioteca 'math' para calcular el Root Mean Squared Error (RMSE).
    Requisitos: 3 llamadas distintas a la biblioteca 'math'.
    """
    # Validación clásica (if) en lugar de try-except
    if len(predicciones) == 0 or len(predicciones) != len(reales):
        print("Error: Las listas de predicciones y valores reales están vacías o no coinciden.")
        return 0.0
        
    suma_errores_cuadrados = 0.0
    
    for i in range(len(predicciones)):
        # 1era llamada math: valor absoluto (por seguridad, aunque el cuadrado lo elimina)
        diferencia = math.fabs(predicciones[i] - reales[i])
        
        # 2da llamada math: potencia al cuadrado
        error_cuadrado = math.pow(diferencia, 2)
        suma_errores_cuadrados += error_cuadrado
        
    mse = suma_errores_cuadrados / len(predicciones)
    
    # 3era llamada math: raíz cuadrada
    rmse = math.sqrt(mse)
    
    return rmse
# ==========================================
# 4. PROGRAMA PRINCIPAL (PUNTO DE ENTRADA)
# ==========================================
if __name__ == "__main__":
    print("=== INICIANDO SIMULADOR DE AGENTES DE IA ===\n")
    
    obtener_info_sistema()
    
    # Simulación de datos
    loss_vals, latencias_vals, preds, reals = simular_metricas_entrenamiento(MAX_EPOCHS)
    
    # Condicional para forzar salida limpia si el último loss es crítico
    if len(loss_vals) > 0:
        ultimo_loss = loss_vals[-1]
        if ultimo_loss > UMBRAL_ERROR_CRITICO:
            print(f"¡ALERTA! El último loss ({ultimo_loss:.4f}) superó el umbral crítico ({UMBRAL_ERROR_CRITICO}).")
            print("Abortando proceso por seguridad...")
            # 4ta llamada a sys: sys.exit para forzar salida limpia sin lanzar excepciones
            sys.exit(1) 
    
    # Análisis estadístico
    media, stdev, mediana_lat = analizar_rendimiento(loss_vals, latencias_vals)
    print("--- Resultados del Análisis Estadístico ---")
    print(f"Media de Loss: {media:.4f}")
    print(f"Desviación Estándar de Loss (Estabilidad): {stdev:.4f}")
    print(f"Mediana de Latencia: {mediana_lat:.4f} ms\n")
    
    # Cálculo RMSE
    if len(preds) > 0:
        rmse_final = calcular_rmse(preds, reals)
        # 4ta llamada math (extra para el requisito): Redondeo hacia arriba
        rmse_redondeado = math.ceil(rmse_final)
        print("--- Métricas de Error ---")
        print(f"RMSE Calculado: {rmse_final:.4f}")
        print(f"RMSE Penalizado (Redondeo arriba de los epochs de error): {rmse_redondeado}\n")
    
    print("=== SIMULACIÓN FINALIZADA CON ÉXITO ===")
# ==========================================
# 5. Cuestionario
# ==========================================
"""
1. Uso de Objetos y Métodos: En tu código, al usar datetime.datetime.now(),
¿cuál es el objeto/clase y cuál es el método que estás llamando? Explica
cómo se relaciona esto con el concepto de biblioteca externa.

Respuesta: 
En `datetime.datetime.now()`, el primer `datetime` es el módulo (biblioteca), el segundo `datetime` es la clase, y `now()` es el método de esa clase. Esto se relaciona con las bibliotecas externas porque estas agrupan clases y funciones complejas (como leer el reloj del procesador) que podemos instanciar y usar directamente en nuestro script sin tener que programar su funcionamiento interno desde cero.
"""

"""
2. Diferenciación Técnica: ¿Qué diferencia existe en la sintaxis de tu código
al importar un módulo completo (ej: import math) versus importar un método
específico (ej: from math import sqrt) al momento de invocar sus funciones?

Respuesta: 
Al usar `import math`, se importa el espacio de nombres completo, por lo que para usar una función debemos precederla con el nombre del módulo (ej. `math.sqrt()`). En cambio, si usamos `from math import sqrt`, la función se incorpora directamente a nuestro entorno local, permitiéndonos llamarla simplemente como `sqrt()`, sin el prefijo `math.`.
"""

"""
3. Flujo y Lógica: Describe brevemente la secuencia lógica de pasos que
implementaste para conectar los datos generados por tu función de
simulación con la función que calcula el error (RMSE).

Respuesta: 
1. La función `simular_metricas_entrenamiento` inicializa dos listas vacías (`predicciones` y `reales`).
2. Durante el ciclo `for`, en cada iteración exitosa, se generan valores aleatorios usando `rd.uniform()` que simulan los datos y se agregan (append) a dichas listas.
3. La función retorna esas listas hacia el bloque principal (`__main__`).
4. Las listas devueltas se guardan en las variables `preds` y `reals`, las cuales se pasan como argumentos exactos al invocar la función `calcular_rmse(preds, reals)`.
"""

"""
4. Mapeo de Tipos de Datos: Identifica al menos dos tipos de datos
complejos (colecciones) que utilizaste para organizar los resultados de tus
análisis y justifica por qué elegiste esa estructura en lugar de variables
simples.

Respuesta: 
1. Listas (ej. `lista_loss`, `predicciones`): Elegidas porque son colecciones mutables y ordenadas, lo que permite almacenar dinámicamente un número variable de datos en cada epoch usando `.append()`, e iterarlos por índice posteriormente.
2. Cadenas de texto estructuradas (Strings) dentro de una lista (ej. `eventos_log`): Agrupan el pool de eventos. Es preferible iterar y extraer datos de una lista de eventos que crear múltiples condicionales y variables de texto individuales.
"""

"""
5. Autoevaluación de Abstracción: Al utilizar las funciones de la biblioteca
statistics, ¿tuviste que programar la fórmula matemática matemática de la
desviación estándar? Relaciona esto con el concepto de Abstracción visto
en clase.

Respuesta: 
No fue necesario programar la fórmula matemática (calcular la media, restar a cada elemento, elevar al cuadrado, sumar y dividir). Esto ejemplifica el concepto de Abstracción: ocultar los detalles complejos de la implementación interna y exponer únicamente una interfaz sencilla de usar (la función `st.stdev()`). Así nos enfocamos en "qué" hace el código en lugar de "cómo" lo hace internamente.
"""
