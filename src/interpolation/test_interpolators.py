
# src/interpolation/test_interpolators.py

import numpy as np

from src.interpolation.interpolators import load_interpolators
from src.properties.torch_flash_model import calculate_Z


def test_interpolators():

    # Carrega os interpoladores
    Z_interp, rho_interp, mu_interp = load_interpolators()

    # Carrega as tabelas
    P = np.load("data/tables/P.npy")
    T = np.load("data/tables/T.npy")
    Z = np.load("data/tables/Z.npy")

    # -----------------------------------------
    # TESTE 1: Comparação com pontos da tabela
    # -----------------------------------------

    print("\nTESTE 1 - Consistência com a tabela")

    i = 10
    j = 5

    P_test = P[i]
    T_test = T[j]

    Z_table = Z[i, j]
    Z_interp_val = float(Z_interp([[P_test, T_test]])[0])

    print("Tabela:", Z_table)
    print("Interpolado:", Z_interp_val)
    print("Diferença:", abs(Z_table - Z_interp_val))

    # -----------------------------------------
    # TESTE 2: Comparação com Torch-Flash
    # -----------------------------------------

    print("\nTESTE 2 - Comparação com Torch-Flash")

    T_test = 300.0
    P_values = [1e7, 1.5e7, 2e7]

    for P_test in P_values:

        Z_direct = calculate_Z(P_test, T_test)
        Z_interpolated = float(Z_interp([[P_test, T_test]])[0])

        error_abs = abs(Z_direct - Z_interpolated)
        error_rel = error_abs / abs(Z_direct) * 100

        print(f"\nPressão: {P_test:.2e} Pa")
        print(f"Z direto:      {Z_direct:.10f}")
        print(f"Z interpolado: {Z_interpolated:.10f}")
        print(f"Erro absoluto: {error_abs:.3e}")
        print(f"Erro relativo: {error_rel:.6f}%")


if __name__ == "__main__":
    test_interpolators()
