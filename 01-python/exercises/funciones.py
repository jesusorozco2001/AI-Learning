def calcular_coste(consumo, precio):
    return consumo * precio

def clasificar_consumo(consumo, limite):
    if consumo > limite:
        return "Elevado"
    return "Normal"