import math
import traceback
import matplotlib.pyplot as plt
import numpy as np

class ProblemConfig:
    """
    Kelas untuk membuat dan menyimpan semua parameter problem secara dinamis
    berdasarkan 2 digit NIM yang dimasukkan pengguna.
    """
    def __init__(self, nim_str: str):
        if not (nim_str.isdigit() and len(nim_str) == 2):
            raise ValueError("NIM harus terdiri dari 2 digit angka.")
        
        self.nim_str = nim_str
        C = int(nim_str[0])  # Digit pertama
        D = int(nim_str[1])  # Digit kedua

        # ====== Aturan untuk Membuat Problem Unik ======
        # 1. Mengubah konstanta pada persamaan f2
        self.F2_CONSTANT = 57 + C
        
        # 2. Mengubah koefisien xy² pada persamaan f2
        # Jika digit terakhir 0, gunakan 1 agar persamaan tidak terlalu sederhana
        self.NIMx_MULTIPLIER = D if D > 0 else 1
        
        # 3. Menghasilkan tebakan awal (x0, y0) secara otomatis
        self.INITIAL_X = 1.5 + (C / 10.0)
        self.INITIAL_Y = 3.5 - (D / 20.0)

        # ====== Parameter Solver Tetap ======
        self.TOLERANCE = 1e-6
        self.MAX_ITERATIONS = 100

        # String persamaan untuk ditampilkan
        self.EQ1_STR = "f1(x,y) = x² + xy - 10 = 0"
        self.EQ2_STR = f"f2(x,y) = y + {self.NIMx_MULTIPLIER}xy² - {self.F2_CONSTANT} = 0"

class NonlinearSolver:
    """Kelas yang menampung semua metode penyelesaian, fungsi, dan plotting."""
    def __init__(self, config: ProblemConfig):
        self.config = config

    # ====== FUNGSI PERSAMAAN (DINAMIS) ======
    def f1(self, x, y):
        return x**2 + x*y - 10

    def f2(self, x, y):
        return y + self.config.NIMx_MULTIPLIER * x * y**2 - self.config.F2_CONSTANT

    # ====== FUNGSI ITERASI (DINAMIS) ======
    def g1_convergent(self, x, y):
        val = 10 - x * y
        return math.sqrt(val) if val >= 0 else None

    def g2_convergent(self, x, y):
        if x == 0 or self.config.NIMx_MULTIPLIER == 0: return None
        val = (self.config.F2_CONSTANT - y) / (self.config.NIMx_MULTIPLIER * x)
        return math.sqrt(val) if val >= 0 else None

    # ====== TURUNAN PARSIAL (DINAMIS) - Untuk Newton-Raphson ======
    def df1_dx(self, x, y): return 2*x + y
    def df1_dy(self, x, y): return x
    def df2_dx(self, x, y): return self.config.NIMx_MULTIPLIER * y**2
    def df2_dy(self, x, y): return 1 + 2 * self.config.NIMx_MULTIPLIER * x * y
        
    # ====== FUNGSI TAMPILAN ======
    def print_iteration_header(self):
        header = f"{'Iterasi':^7} | {'x':^14} | {'y':^14} | {'Error':^12} | {'f1(x,y)':^15} | {'f2(x,y)':^15}"
        print("-" * len(header))
        print(header)
        print("-" * len(header))

    def print_iteration_row(self, i, x, y, error, f1_val, f2_val):
        print(f"{i:^7} | {x:^14.7f} | {y:^14.7f} | {error:^12.4e} | {f1_val:^15.4e} | {f2_val:^15.4e}")

    # ====== FUNGSI PLOTTING DENGAN CONTOUR ======
    def plot_convergence_with_contours(self, x_history, y_history, method_name):
        print(f"\n📈 Menampilkan plot konvergensi untuk Metode {method_name}...")
        
        x_min, x_max = min(x_history) - 1, max(x_history) + 1
        y_min, y_max = min(y_history) - 1, max(y_history) + 1
        
        x_range = np.linspace(x_min, x_max, 400)
        y_range = np.linspace(y_min, y_max, 400)
        X, Y = np.meshgrid(x_range, y_range)
        Z1 = self.f1(X, Y)
        Z2 = self.f2(X, Y)

        plt.figure(figsize=(12, 10))
        
        plt.contour(X, Y, Z1, levels=[0], colors='red', linestyles='dashed')
        plt.contour(X, Y, Z2, levels=[0], colors='blue', linestyles='dashed')

        plt.plot(x_history, y_history, 'o-', color='purple', label='Jalur Iterasi', markersize=4, linewidth=1.5)
        plt.plot(x_history[0], y_history[0], 'gP', markersize=12, label=f'Titik Awal ({x_history[0]:.2f}, {y_history[0]:.2f})')
        plt.plot(x_history[-1], y_history[-1], 'r*', markersize=15, label=f'Solusi Ditemukan ({x_history[-1]:.2f}, {y_history[-1]:.2f})')
        
        plt.plot([], [], color='red', linestyle='dashed', label='Kontur f1(x,y) = 0')
        plt.plot([], [], color='blue', linestyle='dashed', label='Kontur f2(x,y) = 0')

        plt.title(f'Visualisasi Konvergensi (NIM: {self.config.nim_str}) - Metode {method_name}', fontsize=16)
        plt.xlabel('Nilai x', fontsize=12)
        plt.ylabel('Nilai y', fontsize=12)
        plt.legend(fontsize=10)
        plt.grid(True, linestyle=':', alpha=0.7)
        plt.axis('equal')
        plt.show()

    # ====== GENERIC SOLVER ENGINE ======
    def run_solver(self, method_logic, method_name):
        print("\n" + "="*85)
        print(f" MENJALANKAN METODE: {method_name.upper()} ".center(85, "="))
        print("="*85)
        
        x, y = self.config.INITIAL_X, self.config.INITIAL_Y
        x_history, y_history = [x], [y]
        
        self.print_iteration_header()
        self.print_iteration_row(0, x, y, 0, self.f1(x, y), self.f2(x, y))
        final_iterations, error = 0, float('inf')

        for i in range(1, self.config.MAX_ITERATIONS + 1):
            result = method_logic(x, y)
            if result is None:
                print("\n✗ Proses dihentikan karena error matematis (misal: akar negatif atau determinan nol).")
                return

            x_new, y_new = result
            error = max(abs(x_new - x), abs(y_new - y))
            x_history.append(x_new); y_history.append(y_new)
            self.print_iteration_row(i, x_new, y_new, error, self.f1(x_new, y_new), self.f2(x_new, y_new))
            
            x, y = x_new, y_new
            final_iterations = i
            if error < self.config.TOLERANCE: break
        
        # ====== LAPORAN HASIL AKHIR ======
        print("-" * 85)
        print(" LAPORAN HASIL AKHIR ".center(85, "-"))
        status = "✓ KONVERGEN TERCAPAI" if error < self.config.TOLERANCE else "✗ GAGAL KONVERGEN"
        print(f"Status             : {status}")
        print(f"Total Iterasi      : {final_iterations}")
        print(f"Solusi Ditemukan   : x = {x:.7f}, y = {y:.7f}")
        print(f"Error Terakhir     : {error:.4e}")
        print(f"Nilai f1 pada Solusi: {self.f1(x, y):.4e}")
        print(f"Nilai f2 pada Solusi: {self.f2(x, y):.4e}")
        print("-" * 85)
        
        self.plot_convergence_with_contours(x_history, y_history, method_name)

    # ====== LOGIKA UNTUK SETIAP METODE ======
    def jacobi_logic(self, x, y):
        x_new = self.g1_convergent(x, y)
        y_new = self.g2_convergent(x, y)
        return (x_new, y_new) if x_new is not None and y_new is not None else None

    def seidel_logic(self, x, y):
        x_new = self.g1_convergent(x, y)
        if x_new is None: return None
        y_new = self.g2_convergent(x_new, y)
        return (x_new, y_new) if y_new is not None else None

    def newton_raphson_logic(self, x, y):
        f1_val, f2_val = self.f1(x, y), self.f2(x, y)
        j11,j12,j21,j22 = self.df1_dx(x,y), self.df1_dy(x,y), self.df2_dx(x,y), self.df2_dy(x,y)
        determinant = j11 * j22 - j12 * j21
        if abs(determinant) < 1e-12: return None
        delta_x = (f1_val * j22 - f2_val * j12) / determinant
        delta_y = (f2_val * j11 - f1_val * j21) / determinant
        return x - delta_x, y - delta_y
    
    def secant_logic(self, x, y):
        f1_val, f2_val = self.f1(x, y), self.f2(x, y)
        h = 1e-7 # Perturbasi kecil untuk beda hingga

        # Aproksimasi turunan parsial (elemen matriks Jacobian)
        j11 = (self.f1(x + h, y) - f1_val) / h
        j12 = (self.f1(x, y + h) - f1_val) / h
        j21 = (self.f2(x + h, y) - f2_val) / h
        j22 = (self.f2(x, y + h) - f2_val) / h
        
        determinant = j11 * j22 - j12 * j21
        if abs(determinant) < 1e-12: return None
        delta_x = (f1_val * j22 - f2_val * j12) / determinant
        delta_y = (f2_val * j11 - f1_val * j21) / determinant
        return x - delta_x, y - delta_y

# ====== FUNGSI UTAMA UNTUK MENJALANKAN PROGRAM ======
def main():
    print("="*85)
    print(" PROGRAM SOLVER SISTEM PERSAMAAN NON-LINEAR OTOMATIS ".center(85, "="))
    print("="*85)
    
    try:
        nim_input = input("\nMasukkan 2 digit terakhir NIM Anda: ").strip()
        config = ProblemConfig(nim_input)
    except ValueError as e:
        print(f"\n✗ Error: {e}. Program berhenti.")
        return

    print("\n--- Konfigurasi Problem Dibuat Berdasarkan NIM ---")
    print(f"NIM Anda             : {config.nim_str}")
    print(f"Persamaan f1(x,y)    : {config.EQ1_STR}")
    print(f"Persamaan f2(x,y)    : {config.EQ2_STR}")
    print(f"Tebakan Awal Otomatis: x₀ = {config.INITIAL_X:.2f}, y₀ = {config.INITIAL_Y:.2f}")
    print("--------------------------------------------------")

    solver = NonlinearSolver(config)
    
    menu_actions = {
        '1': ("Metode Jacobi", solver.jacobi_logic),
        '2': ("Metode Gauss-Seidel", solver.seidel_logic),
        '3': ("Metode Newton-Raphson", solver.newton_raphson_logic),
        '4': ("Metode Secant", solver.secant_logic),
    }

    print("\nPilih Metode yang Ingin Digunakan:")
    for key, (description, _) in menu_actions.items():
        print(f"  {key}. {description}")
    
    choice = input("\nMasukkan pilihan Anda (1-4): ").strip()
    action = menu_actions.get(choice)
    
    if action:
        method_name, method_logic = action
        solver.run_solver(method_logic, method_name)
    else:
        print("\n✗ Pilihan tidak valid. Program berhenti.")
        
    print("\nProgram Selesai. Terima kasih!")

if __name__ == "__main__":
    main()