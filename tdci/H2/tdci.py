# TD-CI 含时模拟 H2 偶极响应
import numpy as np
import pyscf
from pyscf import gto, scf, ao2mo, fci
import matplotlib.pyplot as plt

# 使用基组
BASIS = "ccpvtz"  # 可改为其他基组，如 "cc-pVDZ"
TIME_STEP = 0.1  # 时间步长
# ========= 0) 体系与 RHF =========
mol = gto.Mole()
mol.build(
    atom="H -1.3897045926616869 0 0; H 1.3897045926616869 0 0",  # 两倍平衡位置，沿x轴（与FastNet一致）
    basis=BASIS,
    unit="bohr",
    symmetry=False,
    verbose=1
)
mf = scf.RHF(mol).run()

# 获取核-核排斥能
nuclear_repulsion = mol.energy_nuc()
print(f"Nuclear repulsion energy: {nuclear_repulsion:.8f} a.u.")

# ========= 1) 低层 API：h1、eri、FCI、H0 =========
# 处理UHF和RHF的分子轨道系数差异
if hasattr(mf.mo_coeff, '__len__') and len(mf.mo_coeff) == 2:
    # UHF情况：mo_coeff是(alpha, beta)的元组
    C_alpha, C_beta = mf.mo_coeff
    # 对于闭壳层分子，α和β轨道应该相同或非常接近，这里使用α轨道
    C = C_alpha
    print("Using UHF alpha orbitals for FCI calculation")
else:
    # RHF情况：mo_coeff是单个数组
    C = mf.mo_coeff
    print("Using RHF orbitals for FCI calculation")

h1 = C.T @ mf.get_hcore() @ C                          # MO 表象一电子
eri = ao2mo.kernel(mol, C)                             # MO 表象二电子（压缩格式）

cisolver = fci.direct_spin0.FCI(mol)                   # 闭壳层/总自旋0
# 全空间哈密顿量矩阵（小体系可用）：先用对角近似排个序，再取全空间
hdiag = cisolver.make_hdiag(h1, eri, h1.shape[1], mol.nelec, compress=False).ravel()
idx, H0 = cisolver.pspace(h1, eri, h1.shape[1], mol.nelec, hdiag, np=hdiag.size)
# H0 是在“选取的 CI 子空间基底”上的矩阵（这里即全空间）
# 目前无法使用aug-ccpvqz基组，因为cisolver.pspace不支持分子轨道数（norb）大于或等于 64

# ========= 2) 偶极算符：AO 积分 → CI 本征态表象 =========
# AO 基偶极积分（三分量）
dip_ao = mol.intor("cint1e_r_sph", comp=3)             # shape = (3, nao, nao)

# 一个函数：给定一批 CI 态（列向量），返回它们之间的跃迁偶极矩阵（x,y,z）
def dip_matrix_in_basis(ci_states):
    norb = h1.shape[1]
    ndet = ci_states.shape[0]  # CI 维度
    # 计算 (i,j) 的跃迁1-RDM（MO基）→ AO 基 → 与 AO 偶极收缩
    M = np.zeros((3, ci_states.shape[1], ci_states.shape[1]))  # (3, nst, nst)
    for j in range(ci_states.shape[1]):
        for i in range(ci_states.shape[1]):
            tdm1_mo = cisolver.trans_rdm1(ci_states[:, i], ci_states[:, j], norb, mol.nelec)
            tdm1_ao = C @ tdm1_mo @ C.T                        # 若复数，用 C.conj().T
            # 与 AO 偶极收缩，得到 (mu_x, mu_y, mu_z)
            M[:, i, j] = np.einsum("xij,ji->x", dip_ao, tdm1_ao)
    return M  # (3, nst, nst)

# 把 H0 对角化，今后在此表象里推进（对角更稳）
E0, U = np.linalg.eigh(H0)            # H0 = U diag(E0) U^†
# 在该本征态基中偶极算符矩阵（3分量）
# 先准备“CI 本征态的列向量”矩阵（列即一个 CI 本征态在原基的系数）
ci_eigvecs = U                        # U 的列是本征态在原 CI 基上的展开
mu_xyz = dip_matrix_in_basis(ci_eigvecs)  # (3, nst, nst); 与 E0 同一表象

# ========= 3) 外场（参考hamiltonian.py，震荡方向改为x轴以匹配FastNet）=========
# 基于hamiltonian.py中的外场，将震荡方向设为x轴（与分子轴一致）
# 使用时间包络的正弦脉冲
def E_field(t):
    """
    电场函数，沿x轴方向震荡（与FastNet配置一致）
    参考 hamiltonian.py 中的外场设计
    """
    E_max = 0.07      # 最大电场强度 (a.u.)
    omega = 0.1       # 角频率 (a.u.)
    T = 2 * np.pi / omega  # 周期
    
    # 确保时间为正值
    t_safe = max(t, 0.0)
    
    # 分段定义电场强度
    if t_safe < 0:
        E = 0
    elif 0 <= t_safe < T:
        E = E_max * np.sin(omega * t_safe) * (t_safe / T)
    elif T <= t_safe < 2 * T:
        E = E_max * np.sin(omega * t_safe)
    elif 2 * T <= t_safe < 3 * T:
        E = E_max * np.sin(omega * t_safe) * (3 - t_safe / T)
    else:
        E = 0
    
    # 限制电场强度范围并返回x方向分量
    E = np.clip(E, -E_max, E_max)
    return np.array([E, 0.0, 0.0])  # 沿x轴（与分子轴一致）

# ========= 4) 含时推进：提供多种数值积分选项 =========
# 在 H0 本征态表象中推进：H_eff(t) = diag(E0) - E(t)·mu_xyz
# 一次量子化: Ĥ = Ĥ₀ - E(t)·r̂
# TDCI表象:  H_eff(t) = diag(E₀) - E(t)·μ_xyz
# ⟨n|Ĥ|m⟩ = ⟨n|Ĥ₀|m⟩ - E(t)⟨n|r̂|m⟩ = E₀ᵐ δₙₘ - E(t) μₙₘ

def propagate_rk4(psi, H_func, t, dt):
    """四阶龙格-库塔方法"""
    def dpsi_dt(psi_temp, t_temp):
        H_t = H_func(t_temp)
        return -1j * H_t @ psi_temp
    
    k1 = dt * dpsi_dt(psi, t)
    k2 = dt * dpsi_dt(psi + k1/2, t + dt/2)
    k3 = dt * dpsi_dt(psi + k2/2, t + dt/2)
    k4 = dt * dpsi_dt(psi + k3, t + dt)
    
    return psi + (k1 + 2*k2 + 2*k3 + k4) / 6

def propagate_midpoint(psi, H_func, t, dt):
    """中点法（二阶精度）"""
    H_mid = H_func(t + dt/2)
    # 对厄米矩阵使用特征分解构造传播子
    w, V = np.linalg.eigh(H_mid)
    U_step = V @ np.diag(np.exp(-1j * w * dt)) @ V.conj().T
    return U_step @ psi

def propagate_euler(psi, H_func, t, dt):
    """欧拉方法（一阶精度，仅供比较）"""
    H_t = H_func(t)
    return psi + dt * (-1j * H_t @ psi)

# 选择积分方法
INTEGRATION_METHODS = {
    'rk4': propagate_rk4,
    'midpoint': propagate_midpoint, 
    'euler': propagate_euler
}

# 初态取基态（E0 最小的态）
nst = len(E0)
psi_t = np.zeros(nst, dtype=np.complex128)
psi_t[0] = 1.0  # |g>

# 设置时间参数
dt = TIME_STEP  # 按要求设置 time step
t_max = 225.0  # 增加总时间以观察完整的脉冲响应
nt = int(t_max/dt)

# 选择积分方法（可以改为 'rk4', 'midpoint', 'euler'）
method = 'midpoint'
propagator = INTEGRATION_METHODS[method]

print(f"Using integration method: {method}")
print(f"Time step: {dt} a.u.")
print(f"Total time: {t_max} a.u.")
print(f"Number of steps: {nt}")

# 定义哈密顿量函数
def H_total(t):
    Ex, Ey, Ez = E_field(t)
    # 为了和Nys的结果符号一致，H_eff(t) = diag(E0) - E(t)·mu_xyz改为加号
    return np.diag(E0) + (Ex * mu_xyz[0] + Ey * mu_xyz[1] + Ez * mu_xyz[2])

record_t = []
record_mu_x = []  # 改为x方向偶极矩（与分子轴一致）
record_pop = []  # 可选：各态占据
record_field = []  # 记录电场强度
record_energy = []  # 记录体系总能量
record_ci_coeffs = []  # 记录每个时间步的 CI 系数（在本征态表象）
record_ci_original = []  # 记录 CI 系数（在原始 CI 基）

# 设置保存间隔（每隔多少步保存一次，避免占用太多内存）
SAVE_INTERVAL = 10  # 可以调整

# ========= 保存 t=0 时刻的初始状态 =========
t_initial = 0.0
mu_x_initial = np.vdot(psi_t, mu_xyz[0] @ psi_t).real
field_x_initial = E_field(t_initial)[0]
molecular_energy_initial = np.vdot(psi_t, np.diag(E0) @ psi_t).real + nuclear_repulsion

record_t.append(t_initial)
record_mu_x.append(mu_x_initial)
record_pop.append(np.abs(psi_t)**2)
record_field.append(field_x_initial)
record_energy.append(molecular_energy_initial)
record_ci_coeffs.append(psi_t.copy())  # 本征态表象
record_ci_original.append((U @ psi_t).copy())  # 原始 CI 基

for k in range(nt):
    t_current = k * dt
    
    # 传播一步
    psi_t = propagator(psi_t, H_total, t_current, dt)
    
    # 归一化（数值误差修正）
    psi_t = psi_t / np.linalg.norm(psi_t)

    # 记录偶极期望与占据
    mu_x = np.vdot(psi_t, mu_xyz[0] @ psi_t).real    # <psi|mu_x|psi> (x方向，沿分子轴)
    field_x = E_field(t_current + dt)[0]  # 记录x方向电场
    
    # 计算分子体系本身的能量（包含核-核排斥能） <ψ|H₀|ψ> + E_nuc
    # H0是对角化后的分子哈密顿量本征能量，需要加上核-核排斥能
    molecular_energy = np.vdot(psi_t, np.diag(E0) @ psi_t).real + nuclear_repulsion
    
    record_t.append((k+1)*dt)
    record_mu_x.append(mu_x)
    record_pop.append(np.abs(psi_t)**2)
    record_field.append(field_x)
    record_energy.append(molecular_energy)
    
    # 保存 CI 系数（间隔采样以节省内存）
    if k % SAVE_INTERVAL == 0 or k == nt - 1:
        record_ci_coeffs.append(psi_t.copy())  # 本征态表象
        record_ci_original.append((U @ psi_t).copy())  # 原始 CI 基

record_t = np.array(record_t)
record_mu_x = np.array(record_mu_x)
record_pop = np.array(record_pop)  # shape (nt, nst)
record_field = np.array(record_field)
record_energy = np.array(record_energy)

# ========= 5) 结果分析和可视化 =========
print("\n========= 结果分析 =========")
print(f"核-核排斥能: {nuclear_repulsion:.8f} a.u.")
print(f"基态能量 (不含核排斥): {E0[0]:.8f} a.u.")
print(f"基态总能量 (含核排斥): {E0[0] + nuclear_repulsion:.8f} a.u.")
print(f"第一激发态能量 (不含核排斥): {E0[1]:.8f} a.u.") 
print(f"第一激发态总能量 (含核排斥): {E0[1] + nuclear_repulsion:.8f} a.u.")
print(f"能级间距: {E0[1] - E0[0]:.8f} a.u.")
print(f"初始分子总能量: {record_energy[0]:.8f} a.u.")
print(f"最终分子总能量: {record_energy[-1]:.8f} a.u.")
print(f"分子总能量变化: {record_energy[-1] - record_energy[0]:.8f} a.u.")

# ========= 保存 TDCI 演化的完整参数供后续使用 =========
import os
import pickle
script_dir = os.path.dirname(os.path.abspath(__file__))
# 处理基组名称，替换特殊字符以适合文件名
safe_basis = BASIS.replace("-", "_").replace("+", "plus").replace("(", "_").replace(")", "_").replace("*", "star")

# 创建保存目录
params_dir = os.path.join(script_dir, 'tdci_params')
os.makedirs(params_dir, exist_ok=True)

# 保存偶极矩数据
dipole_filename = os.path.join(script_dir, f'dipole_x_{safe_basis}.txt')
with open(dipole_filename, 'w') as f:
    f.write('# Time(a.u.)    Dipole_x(a.u.)\n')
    for t, mu in zip(record_t, record_mu_x):
        f.write(f'{t:.3f}    {mu:.8e}\n')
print(f"偶极矩数据已保存到: {dipole_filename}")

# 保存能量数据
energy_filename = os.path.join(script_dir, f'energy_{safe_basis}.txt')
with open(energy_filename, 'w') as f:
    f.write('# Time(a.u.)    Total_Molecular_Energy(a.u.)\n')
    for t, energy in zip(record_t, record_energy):
        f.write(f'{t:.2f}    {energy:.8e}\n')
print(f"分子总能量数据已保存到: {energy_filename}")

# 保存综合数据（时间、偶极矩、分子总能量）
combined_filename = os.path.join(script_dir, f'tdci_results_{safe_basis}.txt')
with open(combined_filename, 'w') as f:
    f.write('# Time(a.u.)    Dipole_x(a.u.)    Total_Molecular_Energy(a.u.)    Electric_Field(a.u.)\n')
    for t, mu, energy, field in zip(record_t, record_mu_x, record_energy, record_field):
        f.write(f'{t:.2f}    {mu:.8e}    {energy:.8e}    {field:.8e}\n')
print(f"综合数据已保存到: {combined_filename}")

# ========= 保存 TDCI 演化参数用于构建波函数接口 =========
print("\n========= 保存 TDCI 参数 =========")

# 收集时间快照（实际保存的时间点）
saved_times = [record_t[i] for i in range(0, len(record_t), SAVE_INTERVAL)]
if len(record_t) % SAVE_INTERVAL != 0:
    saved_times.append(record_t[-1])

# 构建完整的参数字典
tdci_params = {
    # 分子信息
    'mol_atom_coords': mol.atom_coords(),
    'mol_atom_charges': mol.atom_charges(),
    'mol_atom_string': mol.atom,
    'basis': BASIS,
    'nelec': mol.nelec,
    'nuclear_repulsion': nuclear_repulsion,
    
    # MO 系数和本征值
    'mo_coefficients': C,  # (n_ao, n_mo)
    'mo_energies': mf.mo_energy if hasattr(mf, 'mo_energy') else None,
    
    # FCI 信息
    'ci_eigenvalues': E0,  # 本征能量
    'ci_eigenvectors': U,   # 从原始 CI 基到本征态基的变换矩阵
    'h1': h1,
    'norb': h1.shape[1],
    
    # 时间演化的 CI 系数
    'times': np.array(saved_times),  # 保存的时间点
    'ci_coeffs_eigen': np.array(record_ci_coeffs),  # (n_snapshots, n_states) 本征态表象
    'ci_coeffs_original': np.array(record_ci_original),  # (n_snapshots, n_ci_basis) 原始 CI 基
    
    # 时间演化参数
    'dt': dt,
    'time_step': TIME_STEP,
    't_max': t_max,
    
    # 其他有用信息
    'dipole_data': record_mu_x,
    'energy_data': record_energy,
    'all_times': record_t,
}

# 保存为 pickle 格式
params_file = os.path.join(params_dir, f'tdci_params_{safe_basis}.pkl')
with open(params_file, 'wb') as f:
    pickle.dump(tdci_params, f, protocol=4)

print(f"TDCI 参数已保存到: {params_file}")
print(f"  保存的时间快照数: {len(saved_times)}")
print(f"  CI 系数维度: {record_ci_original[0].shape}")
print(f"  MO 系数维度: {C.shape}")
print(f"  轨道数: {h1.shape[1]}")

# 同时保存一个 numpy 格式的版本（兼容性更好）
params_file_npz = os.path.join(params_dir, f'tdci_params_{safe_basis}.npz')
np.savez(params_file_npz,
         mol_atom_coords=mol.atom_coords(),
         mol_atom_charges=mol.atom_charges(),
         basis=BASIS,
         nelec=np.array(mol.nelec),
         mo_coefficients=C,
         ci_eigenvalues=E0,
         ci_eigenvectors=U,
         h1=h1,
         times=np.array(saved_times),
         ci_coeffs_original=np.array(record_ci_original),
         all_times=record_t)

print(f"TDCI 参数(npz格式)已保存到: {params_file_npz}")

print(f"偶极矩数据已保存到: {dipole_filename}")

# 绘制结果
plt.figure(figsize=(15, 10))

# 偶极矩随时间变化
plt.subplot(2, 3, 1)
plt.plot(record_t, record_mu_x, 'b-', linewidth=1.5, label='Dipole moment (x)')
plt.xlabel('Time (a.u.)')
plt.ylabel('Dipole moment (a.u.)')
plt.title('H₂ Dipole Response to External Field')
plt.grid(True, alpha=0.3)
plt.legend()

# 电场强度
plt.subplot(2, 3, 2)
plt.plot(record_t, record_field, 'r-', linewidth=1.5, label='Electric field (z)')
plt.xlabel('Time (a.u.)')
plt.ylabel('Electric field (a.u.)')
plt.title('External Electric Field')
plt.grid(True, alpha=0.3)
plt.legend()

# 分子体系总能量随时间变化（包含核-核排斥能）
plt.subplot(2, 3, 3)
plt.plot(record_t, record_energy, 'g-', linewidth=1.5, label='Total molecular energy')
plt.axhline(y=E0[0] + nuclear_repulsion, color='k', linestyle='--', alpha=0.5, label='Ground state total energy')
plt.xlabel('Time (a.u.)')
plt.ylabel('Total molecular energy (a.u.)')
plt.title('Total Molecular Energy (with nuclear repulsion)')
plt.grid(True, alpha=0.3)
plt.legend()

# 态占据概率
plt.subplot(2, 3, 4)
for i in range(min(4, nst)):  # 只显示前4个态
    plt.plot(record_t, record_pop[:, i], label=f'State {i}', linewidth=1.5)
plt.xlabel('Time (a.u.)')
plt.ylabel('Population')
plt.title('State Populations')
plt.grid(True, alpha=0.3)
plt.legend()

# 偶极矩与电场的相位关系
# 由于相差负号，偶极矩与电场应反相，归一化比较时手动添加负号以便于观察
plt.subplot(2, 3, 5)
plt.plot(record_t, record_mu_x/np.max(np.abs(record_mu_x)), 'b-', 
         linewidth=1.5, label='Normalized dipole')
plt.plot(record_t, -record_field/np.max(np.abs(record_field)), 'r-', 
         linewidth=1.5, label='Normalized field')
plt.xlabel('Time (a.u.)')
plt.ylabel('Normalized amplitude')
plt.title('Dipole vs Field Phase Relation')
plt.grid(True, alpha=0.3)
plt.legend()

# 分子总能量变化详细视图
plt.subplot(2, 3, 6)
energy_change = record_energy - record_energy[0]
plt.plot(record_t, energy_change, 'purple', linewidth=1.5, label='Total molecular energy change')
plt.xlabel('Time (a.u.)')
plt.ylabel('Total molecular energy change (a.u.)')
plt.title('Total Molecular Energy Change from Initial')
plt.grid(True, alpha=0.3)
plt.legend()

plt.tight_layout()
png_filename = os.path.join(script_dir, f'h2_tdci_dipole_response_{safe_basis}.png')
plt.savefig(png_filename, dpi=300, bbox_inches='tight')
plt.show()

# 现在 record_mu_z(t) 就是你要的 dipole(t)（z 分量；x/y 同理换矩阵）
print(f"\n图像已保存到: {png_filename}")
print(f"使用的积分方法: {method}")
print(f"最大偶极矩响应: {np.max(np.abs(record_mu_x)):.8f} a.u.")
print(f"最大分子总能量变化: {np.max(np.abs(record_energy - record_energy[0])):.8f} a.u.")
print(f"分子总能量守恒检查: {np.std(record_energy):.2e} a.u. (标准差)")

# 检查幺正性（归一化）
norms = [np.linalg.norm(record_pop[i]) for i in range(len(record_pop))]
print(f"波函数归一化检查: 最大偏差 = {np.max(np.abs(np.array(norms) - 1.0)):.2e}")

# 能量守恒质量分析
relative_energy_error = np.std(record_energy) / np.abs(np.mean(record_energy)) * 100
print(f"分子总能量相对误差: {relative_energy_error:.6f}%")
