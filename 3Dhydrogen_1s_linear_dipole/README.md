# 3D hydrogen 1s dipole in a linearly polarized laser field

The [paired CSV](H_1s_linear_dipole_fastnet_reference.csv) gives the dipole along the polarization axis for a single hydrogen atom, calculated with FastNet and with a numerical reference solution. The [comparison plot](dipole_comparison_10.png) shows both curves. All quantities are in atomic units.

## Physical setup

The proton is fixed at the origin. The electron starts in the hydrogen $1s$ state, $(n,\ell,m)=(1,0,0)$. The laser is linearly polarized along $x$. In the FastNet coordinates the interaction is $V_{\rm ext}(x,t)=xE_x(t)$. The pulse has carrier frequency $\omega=1$, amplitude parameter $E_0=0.05$, and duration $T_p=4\pi$ (two optical cycles).

$$
E_x(t)=
\begin{cases}
E_0\sin^2(\pi t/T_p)\sin(\omega t), & 0\le t\le T_p,\\
0, & \text{otherwise}.
\end{cases}
$$

The time series covers $t=0$ to $20$, including the field-free evolution after the pulse ends at $t=4\pi\approx12.57$. The interval between recorded values is $0.1$.

## Files and conventions

| File | Contents |
| --- | --- |
| [H_1s_linear_dipole_fastnet_reference.csv](H_1s_linear_dipole_fastnet_reference.csv) | One row per time point. Columns are `time_au`, `dipole_x_fastnet_au`, and `dipole_x_reference_au`. |
| [FastNet_dipole_10.csv](FastNet_dipole_10.csv) | Original FastNet output. The header is `time,dipole`. |
| [reference_dipole.dat](reference_dipole.dat) | Original numerical reference. The two whitespace-separated columns give time and dipole, with no header. |
| [dipole_comparison_10.png](dipole_comparison_10.png) | Archived comparison plot. The red solid line is FastNet and the blue dashed line is the numerical reference. |

