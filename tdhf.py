# RT-TDHF simulation of H2 dipole response to external field
import numpy as np
import pyscf
from pyscf import gto, scf, lib
import matplotlib.pyplot as plt
import time
import os

# 记录总开始时间
total_start_time = time.perf_counter()
timing_report = {}

# ================= Params Setting =================
BASIS = "ccpvdz"
TIME_STEP = 0.025  # 时间步长 (a.u.)
T_MAX = 225.0
E_MAX = 0.07  # 直接定义，避免从 tdci 导入执行脚本

# ========= 0) 体系与 RHF 基态计算 =========
stage_start = time.perf_counter()
mol = gto.Mole()
# 保持与 tdci.py 一致的坐标和基组
# 1.3897045926616869
mol.build(
    atom="H -1.3897045926616869 0 0; H 1.3897045926616869 0 0",
    basis=BASIS,
    unit="bohr",
    symmetry=False,
    verbose=1
)
mf = scf.RHF(mol).run()

h_core = mf.get_hcore()
s_mat = mf.get_ovlp()
# 初始密度矩阵 (AO basis)
d_ao = mf.make_rdm1()
nuclear_repulsion = mol.energy_nuc()

# 正交化矩阵 (Canonical Orthogonalization: X = U s^{-1/2})
s_eigval, s_eigvec = np.linalg.eigh(s_mat)
x_mat = s_eigvec @ np.diag(1.0/np.sqrt(s_eigval))
x_inv = np.diag(np.sqrt(s_eigval)) @ s_eigvec.conj().T

timing_report['0) 体系与RHF基态计算'] = time.perf_counter() - stage_start

# ========= 1) 算符准备 (AO Basis) =========
stage_start = time.perf_counter()
# 偶极算符 (3, nao, nao)
dip_ao = -mol.intor("cint1e_r_sph", comp=3)
nuclear_dipole = np.einsum('i,ix->x', mol.atom_charges(), mol.atom_coords())

# 初始轨道系数 (正交基)
# C_orth = X^{-1} C_ao
c_ao = mf.mo_coeff
c_orth = x_inv @ c_ao
# 我们只需要演化占据轨道。对于 H2, 只有 1 个占据轨道（双占）
n_occ = mol.nelectron // 2
c_occ = c_orth[:, :n_occ]

timing_report['1) 算符准备'] = time.perf_counter() - stage_start

# ========= 2) 外场定义 (保持与 tdci.py 一致) =========
def E_field(t):
    E_max = E_MAX
    omega = 0.1
    T = 2 * np.pi / omega
    t_safe = max(t, 0.0)
    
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
    return np.array([np.clip(E, -E_max, E_max), 0.0, 0.0])

# ========= 3) TDHF 演化逻辑 =========
def get_fock_orth(c_occ_current, t):
    # 1. 从正交基轨道系数计算 AO 基密度矩阵
    # D_ao = X * D_orth * X.T = X * (2 * C_occ * C_occ.H) * X.T
    c_ao_current = x_mat @ c_occ_current
    d_ao_current = 2.0 * (c_ao_current @ c_ao_current.conj().T)
    
    # 2. 构建 Fock 矩阵 (AO basis)
    # 为确保复数 DM 处理正确，显示调用 get_jk 获取 J 和 K
    # 对于 RHF, Ve = J - 0.5 * K
    vj, vk = mf.get_jk(mol, d_ao_current)
    f_ao = h_core + (vj - 0.5 * vk)
    
    # 3. 添加外场交互: H' = H + E.mu (匹配 tdci.py 的符号)
    field = E_field(t)
    f_ao += field[0] * dip_ao[0] + field[1] * dip_ao[1] + field[2] * dip_ao[2]
    
    # 4. 变换到正交基: F_orth = X.T * F_ao * X
    return x_mat.T @ f_ao @ x_mat

def propagate_midpoint(c_occ, t, dt):
    # 中点法演化
    # 1. 预估中点的 Fock 矩阵
    # 简单起见，这里使用当前时刻的 Fock 代替严格的中点自洽迭代
    f_orth = get_fock_orth(c_occ, t)
    
    # 2. 演化半步
    w, v = np.linalg.eigh(f_orth)
    u_half = v @ np.diag(np.exp(0.5j * w * dt)) @ v.conj().T
    c_mid = u_half @ c_occ
    
    # 3. 使用中点轨道计算中点 Fock
    f_mid = get_fock_orth(c_mid, t + 0.5 * dt)
    
    # 4. 演化全步
    w, v = np.linalg.eigh(f_mid)
    u_full = v @ np.diag(np.exp(1j * w * dt)) @ v.conj().T
    return u_full @ c_occ

# ========= 4) 主循环 =========
stage_start = time.perf_counter()
dt = TIME_STEP
nt = int(T_MAX / dt)

record_t = []
record_mu_x = []
record_energy = []
record_field = []

c_occ_t = c_occ.astype(np.complex128)

print(f"Starting RT-TDHF evolution: {nt} steps...")

for k in range(nt + 1):
    t_curr = k * dt
    
    # 计算当前物理量
    c_ao_curr = x_mat @ c_occ_t
    d_ao_curr = 2.0 * (c_ao_curr @ c_ao_curr.conj().T)
    
    # 偶极矩 <mu> = Tr(D * mu)
    mu_x = np.einsum('ij,ji->', d_ao_curr, dip_ao[0]).real + nuclear_dipole[0]
    
    # 能量计算
    vj, vk = mf.get_jk(mol, d_ao_curr)
    veff = vj - 0.5 * vk
    energy = np.einsum('ij,ji->', d_ao_curr, h_core + 0.5 * veff).real + nuclear_repulsion
    
    record_t.append(t_curr)
    record_mu_x.append(mu_x)
    record_energy.append(energy)
    record_field.append(E_field(t_curr)[0])
    
    if k < nt:
        c_occ_t = propagate_midpoint(c_occ_t, t_curr, dt)
    
    if k % 100 == 0:
        print(f"Step {k}/{nt}, t={t_curr:.1f}, mu_x={mu_x:.6f}, E={energy:.6f}")

record_t = np.array(record_t)
record_mu_x = np.array(record_mu_x)
record_energy = np.array(record_energy)
record_field = np.array(record_field)

timing_report['2) TDHF 演化主循环'] = time.perf_counter() - stage_start

# ========= 5) 数据保存与可视化 =========
stage_start = time.perf_counter()
script_dir = os.path.dirname(os.path.abspath(__file__))
safe_basis = BASIS.replace("-", "_")

# 保存结果文件
res_filename = os.path.join(script_dir, f'tdhf_results_{safe_basis}.txt')
with open(res_filename, 'w') as f:
    f.write('# Time(a.u.)    Dipole_x(a.u.)    Total_Energy(a.u.)    Field_x(a.u.)\n')
    for i in range(len(record_t)):
        f.write(f'{record_t[i]:.2f}    {record_mu_x[i]:.8e}    {record_energy[i]:.8e}    {record_field[i]:.8e}\n')

print(f"Results saved to: {res_filename}")

# 绘图
plt.figure(figsize=(12, 8))
plt.subplot(2, 1, 1)
plt.plot(record_t, record_mu_x, label='TDHF Dipole X')
plt.ylabel('Dipole (a.u.)')
plt.legend()
plt.title(f'H2 RT-TDHF Response ({BASIS})')

plt.subplot(2, 1, 2)
plt.plot(record_t, record_energy, color='g', label='Total Energy')
plt.ylabel('Energy (a.u.)')
plt.xlabel('Time (a.u.)')
plt.legend()

plt.tight_layout()
plt.savefig(os.path.join(script_dir, f'h2_tdhf_response_{safe_basis}.png'))
timing_report['3) 保存与绘图'] = time.perf_counter() - stage_start

# 统计
total_elapsed = time.perf_counter() - total_start_time
print("\nTiming Report:")
for k, v in timing_report.items():
    print(f"  {k}: {v:.2f}s")
print(f"Total time: {total_elapsed:.2f}s")
