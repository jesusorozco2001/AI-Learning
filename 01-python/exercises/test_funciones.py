from funciones import calcular_coste

assert calcular_coste(1000, 0.16) == 160
assert calcular_coste(0, 0.16) == 0
assert calcular_coste(500, 0.2) == 100

print("Todas las pruebas han pasado.")
