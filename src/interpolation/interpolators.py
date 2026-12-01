# interpolators.py

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from firedrake import Constant, conditional

def load_interpolators():
    P = np.load("data/tables/P.npy")
    T = np.load("data/tables/T.npy")

    Z = np.load("data/tables/Z.npy")
    rho = np.load("data/tables/rho.npy")
    mu = np.load("data/tables/mu.npy")

    Z_interp = RegularGridInterpolator((P, T), Z)  # Cria um interpolador para Z
    rho_interp = RegularGridInterpolator((P, T), rho)
    mu_interp = RegularGridInterpolator((P, T), mu)

    return Z_interp, rho_interp, mu_interp

def build_Z_expression(P, p_c, T_a):
    """
    Constrói uma expressão UFL para Z(P,T_a),
    utilizando interpolação linear por trechos.
    """

    Z_interp, _, _ = load_interpolators()

    P_table = np.load("data/tables/P.npy")

    points = np.column_stack((
        P_table,
        np.full(len(P_table), T_a)
    ))

    Z_table = Z_interp(points)

    P_physical = p_c * P

    z_expr = Constant(float(Z_table[-1]))

    for i in reversed(range(len(P_table) - 1)):

        slope = (
            (Z_table[i + 1] - Z_table[i])
            / (P_table[i + 1] - P_table[i])
        )

        z_segment = (
            Constant(float(Z_table[i]))
            + Constant(float(slope))
            * (P_physical - Constant(float(P_table[i])))
        )

        z_expr = conditional(
            P_physical <= P_table[i + 1],
            z_segment,
            z_expr
        )

    return z_expr


def fp(P, p_c, T_a):
    """
    Termo não linear da pressão: P/Z(P,T_a).
    """

    return P / build_Z_expression(P, p_c, T_a)