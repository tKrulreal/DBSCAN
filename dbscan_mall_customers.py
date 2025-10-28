# dbscan_mall_customers.py
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA

# --- CẤU HÌNH ---
DATA_URL = "https://raw.githubusercontent.com/sharmaroshan/Clustering-of-Mall-Customers/refs/heads/master/Mall_Customers.csv"
OUTPUT_DIR = "dbscan_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- 1. Tải dữ liệu ---
def load_data(url=DATA_URL):
    try:
        df = pd.read_csv(url)
        print(f"[i] Đã tải dữ liệu từ {url}")
    except Exception as e:
        print("[!] Không thể tải trực tiếp từ URL. Vui lòng đặt file 'Mall_Customers.csv' trong cùng thư mục.")
        df = pd.read_csv("Mall_Customers.csv")
    return df

df = load_data()

# --- 2. Tiền xử lý ---
# Hiển thị cấu trúc
print(df.head())
# Chọn các trường số
features = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
X = df[features].values.astype(float)

# Chuẩn hóa
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- 3. k-distance plot (k = min_samples - 1)
def plot_k_distance(X, k=10, outpath=None):
    neigh = NearestNeighbors(n_neighbors=k)
    neigh.fit(X)
    distances, indices = neigh.kneighbors(X)
    # lấy khoảng cách đến k-th neighbor
    kth_dist = np.sort(distances[:, k-1])
    plt.figure(figsize=(8,5))
    plt.plot(kth_dist)
    plt.xlabel(f"Points sorted by distance to {k}-th NN")
    plt.ylabel(f"{k}-th nearest neighbor distance")
    plt.title(f"k-distance plot (k={k})")
    if outpath:
        plt.savefig(outpath, bbox_inches='tight', dpi=150)
    plt.close()
    return kth_dist

k = 10  # min_samples - 1 => min_samples = k+1
kth = plot_k_distance(X_scaled, k=k, outpath=os.path.join(OUTPUT_DIR, "k_distance_plot.png"))
print("[i] k-distance plot saved to", os.path.join(OUTPUT_DIR, "k_distance_plot.png"))


# --- 4. Thử một vài giá trị eps dựa trên k-distance elbow
# Gợi ý: chọn eps ở vị trí "knee" của kth (bạn có thể mở ảnh k_distance_plot.png để chọn chính xác)
# Ở đây ta sẽ thử một dải eps
eps_values = np.linspace(kth.min(), kth.max(), 10)  # trên dữ liệu đã chuẩn hóa
min_samples = k + 1

results = []

for eps in eps_values:
    db = DBSCAN(eps=eps, min_samples=min_samples, metric='euclidean')
    labels = db.fit_predict(X_scaled)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)
    results.append({
        "eps": float(eps),
        "min_samples": int(min_samples),
        "n_clusters": int(n_clusters),
        "n_noise": int(n_noise)
    })

res_df = pd.DataFrame(results)
res_df.to_csv(os.path.join(OUTPUT_DIR, "eps_scan_results.csv"), index=False)
print("[i] eps scan results saved to", os.path.join(OUTPUT_DIR, "eps_scan_results.csv"))
print(res_df)

# --- 5. Chọn eps tốt nhất (ví dụ: eps với nhiều cluster hợp lý và noise không quá lớn)
# Ở đây đơn giản chọn eps có số cluster lớn nhất, nếu có tie chọn ít noise
best = res_df.sort_values(["n_clusters", "n_noise"], ascending=[False, True]).iloc[0]
best_eps = best['eps']
print(f"[i] Chọn eps={best_eps}, min_samples={min_samples} (tự động)")

# --- 6. Chạy DBSCAN final
db = DBSCAN(eps=float(best_eps), min_samples=int(min_samples))
labels = db.fit_predict(X_scaled)
df['dbscan_label'] = labels

n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = list(labels).count(-1)
summary = {
    "n_samples": len(df),
    "n_clusters": int(n_clusters),
    "n_noise": int(n_noise),
    "best_eps": float(best_eps),
    "min_samples": int(min_samples)
}
print("[i] Summary:", summary)

# --- 7. Lưu bảng phân bố cluster
cluster_counts = df['dbscan_label'].value_counts().sort_index()
cluster_counts.to_csv(os.path.join(OUTPUT_DIR, "clusters_counts.csv"), header=["count"])
df.to_csv(os.path.join(OUTPUT_DIR, "mall_with_dbscan_labels.csv"), index=False)
print("[i] Saved cluster counts and full labeled CSV to", OUTPUT_DIR)

#vẽ biểu đồ PCA 2D
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
plt.figure(figsize=(8,6))
scatter = plt.scatter(X_pca[:,0], X_pca[:,1], c=labels, cmap='viridis', s=50)
plt.colorbar(scatter)
plt.title(f"DBSCAN Clustering (eps={best_eps:.3f}, min_samples={min_samples})")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.savefig(os.path.join(OUTPUT_DIR, "dbscan_pca_plot.png"), bbox_inches='tight', dpi=150)
plt.close()
print("[i] PCA plot saved to", os.path.join(OUTPUT_DIR, "dbscan_pca_plot.png"))
