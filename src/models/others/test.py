# python -m src.models.others.test

from src.properties.torch_flash_model import calculate_viscosity

T = 373.15  # 100°C
P = 1e7  # 10 MPa

mu = calculate_viscosity(P, T)

print(f"Temperatura: {T} K")
print(f"Pressão: {P/1e6} MPa")
print(f"Viscosidade: {mu:.10e} Pa.s")
