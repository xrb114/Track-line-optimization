import json
import numpy as np
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt

from shapely.geometry import shape
from pyproj import Transformer
import cvxpy as cp

# ===== 中文支持 =====
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# ===============================
# 工具
# ===============================
def ms_to_kmh(v):
    return v * 3.6

# ===============================
# 路径读取
# ===============================
def load_path(file):
    with open(file, encoding="utf-8") as f:
        data = json.load(f)

    coords = []
    for feat in data["features"]:
        geom = shape(feat["geometry"])
        if geom.geom_type == "LineString":
            coords.extend(list(geom.coords))
        elif geom.geom_type == "MultiLineString":
            for line in geom:
                coords.extend(list(line.coords))

    coords = np.array(coords)

    transformer = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    x, y = transformer.transform(coords[:,0], coords[:,1])

    return np.column_stack((x, y))

# ===============================
# 重采样
# ===============================
def resample(points, step=1.0):
    dist = np.linalg.norm(np.diff(points, axis=0), axis=1)
    s = np.insert(np.cumsum(dist), 0, 0)

    new_s = np.arange(0, s[-1], step)

    x = np.interp(new_s, s, points[:,0])
    y = np.interp(new_s, s, points[:,1])

    return np.column_stack((x, y))

# ===============================
# 曲率
# ===============================
def curvature(points):
    dx = np.gradient(points[:,0])
    dy = np.gradient(points[:,1])
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)

    return np.abs(dx*ddy - dy*ddx) / (dx**2 + dy**2 + 1e-6)**1.5

# ===============================
# 法线
# ===============================
def normals(points):
    dx = np.gradient(points[:,0])
    dy = np.gradient(points[:,1])

    t = np.vstack((dx, dy)).T
    t /= (np.linalg.norm(t, axis=1, keepdims=True) + 1e-6)

    return np.column_stack((-t[:,1], t[:,0]))

# ===============================
# 路径优化（QP）
# ===============================
def optimize_racing_line(center, width):
    N = len(center)
    n = normals(center)

    alpha = cp.Variable(N)

    cost = cp.sum_squares(alpha[2:] - 2*alpha[1:-1] + alpha[:-2])
    constraints = [alpha <= width/2, alpha >= -width/2]

    prob = cp.Problem(cp.Minimize(cost), constraints)
    prob.solve(solver=cp.OSQP)

    return center + n * alpha.value[:,None]

# ===============================
# 车辆模型
# ===============================
class Vehicle:
    def __init__(self):
        self.mass = 1400
        self.mu = 1.1

    def engine_force(self, v):
        return 4000

    def drag(self, v):
        return 0.3 * v * v

# ===============================
# 速度规划
# ===============================
def speed_profile(points, veh):
    k = curvature(points)
    v = np.sqrt((veh.mu * 9.81) / (k + 1e-6))

    dist = np.linalg.norm(np.diff(points, axis=0), axis=1)

    # 前向
    for i in range(1, len(v)):
        a = (veh.engine_force(v[i-1]) - veh.drag(v[i-1])) / veh.mass
        v[i] = min(v[i], np.sqrt(v[i-1]**2 + 2*a*dist[i-1]))

    # 反向
    for i in range(len(v)-2, -1, -1):
        v[i] = min(v[i], np.sqrt(v[i+1]**2 + 2*5*dist[i]))

    return np.minimum(v, 80)

# ===============================
# 圈速
# ===============================
def laptime(v, pts):
    dist = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return np.sum(dist / (v[:-1] + 1e-6))

# ===============================
# 刹车点 & 弯心
# ===============================
def find_brake_points(v):
    return np.where(np.diff(v) < -2)[0]

def find_apex(points):
    k = curvature(points)
    return np.where(k > np.percentile(k, 95))[0]

# ===============================
# 交互图
# ===============================
def interactive_plot(center, opt, v):

    dist = np.cumsum(np.linalg.norm(np.diff(opt, axis=0), axis=1))
    dist = np.insert(dist, 0, 0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12,6))

    # ===== 赛道 =====
    ax1.plot(center[:,0], center[:,1], '--', label='中心线')
    ax1.plot(opt[:,0], opt[:,1], label='最优走线')

    brake_idx = find_brake_points(v)
    apex_idx = find_apex(opt)

    ax1.scatter(opt[brake_idx,0], opt[brake_idx,1], c='red', label='刹车点')
    ax1.scatter(opt[apex_idx,0], opt[apex_idx,1], c='green', label='弯心')

    ax1.set_title("赛道轨迹")
    ax1.axis("equal")
    ax1.legend()

    # ===== 速度 =====
    ax2.plot(dist, ms_to_kmh(v))
    ax2.set_title("速度曲线")
    ax2.set_xlabel("距离 (m)")
    ax2.set_ylabel("速度 (km/h)")
    ax2.grid()

    # ===== hover =====
    annot = ax2.annotate("", xy=(0,0), xytext=(20,20),
                         textcoords="offset points",
                         bbox=dict(boxstyle="round", fc="w"))

    def hover(event):
        if event.inaxes == ax2 and event.xdata is not None:
            x = event.xdata
            idx = np.searchsorted(dist, x)

            if 0 <= idx < len(v):
                annot.xy = (dist[idx], ms_to_kmh(v[idx]))
                annot.set_text(f"速度: {ms_to_kmh(v[idx]):.1f} km/h")
                annot.set_visible(True)
            else:
                annot.set_visible(False)
        else:
            annot.set_visible(False)

        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", hover)

    plt.show()

# ===============================
# 主程序
# ===============================
if __name__ == "__main__":
    pts = load_path("安四路.geojson")

    pts = resample(pts, 1.0)

    opt = optimize_racing_line(pts, 7.2)

    veh = Vehicle()

    # 正确顺序
    v = speed_profile(opt, veh)
    t = laptime(v, opt)

    print(f"Lap Time: {t:.2f} s")
    print(f"Lap Time: {t/60:.2f} min")
    print(f"Max Speed: {ms_to_kmh(np.max(v)):.1f} km/h")
    print(f"Avg Speed: {ms_to_kmh(np.mean(v)):.1f} km/h")

    interactive_plot(pts, opt, v)