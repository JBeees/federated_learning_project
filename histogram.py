import matplotlib.pyplot as plt
import pandas as pd
import os

# Load dataset client 1
df = pd.read_csv('data/client_1/student_data.csv')

# Hitung distribusi pass
pass_counts = df['pass'].value_counts().sort_index()

# Label
labels = ['Gagal (Pass=0)', 'Lulus (Pass=1)']
values = [pass_counts[0], pass_counts[1]]

# Membuat grafik
plt.figure(figsize=(8, 6))
bars = plt.bar(labels, values, color=['#F44336', '#4CAF50'])

# Tambahkan angka di atas batang
for bar in bars:
    yval = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width()/2,
        yval + 3,
        int(yval),
        ha='center',
        va='bottom',
        fontweight='bold'
    )

plt.title(
    'Distribusi Kelulusan Siswa - Client 1\n(Sekolah Performa Tinggi)',
    fontsize=14
)

plt.ylabel('Jumlah Siswa')
plt.ylim(0, max(values) + 30)

plt.grid(axis='y', linestyle='--', alpha=0.7)

# Pastikan folder results ada
os.makedirs('results', exist_ok=True)

# Simpan gambar
output_path = 'results/client_1_distribution.png'
plt.savefig(output_path, dpi=150, bbox_inches='tight')

print(f"Grafik berhasil disimpan di: {output_path}")
