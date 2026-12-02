import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

# ---------- Параметри варіанта ----------
n_var = 2                    # номер у журналі
N = 100 * n_var              # межі інтегрування [-N, N]
K_MAX = 40                   # кількість гармонік k = 0..K_MAX
PERIODS = [4, 8, 16, 32, 64, 128]


def f(t, n=n_var):
    """Сигнал. Для n=1..10: t^(2n); для 11,12,14,...: t^(2n+1)/3; для 13,16,...: t^(2n+1)/7."""
    if 1 <= n <= 10:
        return t ** (2 * n)
    if n in (11, 12, 14, 15, 17, 18, 20, 21, 23, 24):
        return t ** (2 * n + 1) / 3
    if n in (13, 16, 19, 22):
        return t ** (2 * n + 1) / 7
    raise ValueError("Невірний номер варіанта")


# ---------- 1. k-й член інтегралу Фур'є ----------
def fourier_integral(k, T, N=N):
    """
    F(w_k) = ∫_{-N}^{N} f(t) e^{-j w_k t} dt = Re F + j Im F,
    w_k = 2πk / T.
    Re F = ∫ f(t) cos(w t) dt,  Im F = -∫ f(t) sin(w t) dt
    """
    w = 2 * np.pi * k / T
    if k == 0:
        re, _ = quad(f, -N, N, limit=500)
        return re, 0.0
    re, _ = quad(f, -N, N, weight='cos', wvar=w, limit=1000)
    im_int, _ = quad(f, -N, N, weight='sin', wvar=w, limit=1000)
    return re, -im_int


# ---------- 2. Спектр амплітуд ----------
def amplitude_spectrum(re, im):
    return np.sqrt(re ** 2 + im ** 2)


def compute_spectrum(T, k_max=K_MAX):
    ks = np.arange(0, k_max + 1)
    re = np.zeros(len(ks))
    im = np.zeros(len(ks))
    for i, k in enumerate(ks):
        re[i], im[i] = fourier_integral(k, T)
    return 2 * np.pi * ks / T, re, im, amplitude_spectrum(re, im)


# ---------- 3. Графіки для T = 4, 8, ..., 128 ----------
def main():
    fig_re, axes_re = plt.subplots(2, 3, figsize=(15, 8))
    fig_abs, axes_abs = plt.subplots(2, 3, figsize=(15, 8))

    for T, ax_re, ax_abs in zip(PERIODS, axes_re.ravel(), axes_abs.ravel()):
        w, re, im, amp = compute_spectrum(T)

        ax_re.plot(w, re, 'o-', ms=3)
        ax_re.set_title(f'Re F(w_k),  T = {T}')
        ax_re.set_xlabel('w_k, рад/с')
        ax_re.grid(True)

        ax_abs.plot(w, amp, 'o-', ms=3, color='tab:red')
        ax_abs.set_yscale('log')
        ax_abs.set_title(f'|F(w_k)|,  T = {T}')
        ax_abs.set_xlabel('w_k, рад/с')
        ax_abs.grid(True)

        print(f'T = {T:3d}: Re F(0) = {re[0]:.6e}, max|Im F| = {np.max(np.abs(im)):.3e}')

        for k in range(len(w)):
            print(f'  k={k:2d}  w={w[k]:8.4f}  ReF={re[k]: .6e}  ImF={im[k]: .3e}  |F|={amp[k]:.6e}')
        print()

    fig_re.suptitle(f'Дійсна частина Re F(w_k), f(t) = t^{2*n_var}, N = {N}')
    fig_abs.suptitle(f'Спектр амплітуд |F(w_k)|, f(t) = t^{2*n_var}, N = {N}')
    fig_re.tight_layout()
    fig_abs.tight_layout()
    fig_re.savefig('re_F.png', dpi=150)
    fig_abs.savefig('abs_F.png', dpi=150)
    plt.show()


if __name__ == '__main__':
    main()