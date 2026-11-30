"""Resultados del GPT copiados del README del repositorio GPT-2-Categorizaci-n (sección 7).

AVISO: el código que los produjo (gpt.py, train.py, bayes.py) no está en GitHub, así que estos
números no se pueden reproducir todavía. Además se evaluaron en OTRO conjunto de 2.000 ejemplos
de prueba, así que la comparación con ALCOVE es aproximada. La KL es la medida más comparable.
"""

FIELDS = ["F1", "F2", "F3", "F4", "F5", "F6", "Y1", "Y2"]

# Por campo: (pérdida GPT, pérdida Bayes, KL(Bayes || GPT)) en objetos de prueba.
GPT_3000 = {
    "F1": (0.306, 0.302, 0.0005), "F2": (0.342, 0.343, 0.0007),
    "F3": (0.693, 0.693, 0.0032), "F4": (0.542, 0.541, 0.0032),
    "F5": (0.542, 0.501, 0.0550), "F6": (0.695, 0.693, 0.0012),
    "Y1": (0.502, 0.398, 0.1155), "Y2": (0.533, 0.310, 0.2194),
    "Total": (0.519, 0.461, 0.0613),
}
GPT_12000 = {
    "F1": (0.303, 0.302, 0.0004), "F2": (0.343, 0.343, 0.0005),
    "F3": (0.690, 0.693, 0.0037), "F4": (0.539, 0.541, 0.0029),
    "F5": (0.516, 0.501, 0.0304), "F6": (0.693, 0.693, 0.0005),
    "Y1": (0.476, 0.398, 0.0884), "Y2": (0.415, 0.310, 0.0978),
    "Total": (0.491, 0.461, 0.0344),
}

# Curvas de pérdida total en prueba: {paso: pérdida}.
CURVE_3000 = {0: 3.076, 250: 0.598, 500: 0.593, 750: 0.573, 1000: 0.535,
              1500: 0.534, 2000: 0.533, 2500: 0.522, 3000: 0.521}
CURVE_12000 = {0: 3.076, 2000: 0.591, 4000: 0.501, 8000: 0.499, 12000: 0.494}