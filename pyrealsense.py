import cv2
import numpy as np
import glob
import os
import pyrealsense2 as rs

calib_dir = "realsense435calib"
test_dir = "realsense435test"
undist_out_dir = "undist_results"
os.makedirs(undist_out_dir, exist_ok=True)

# 棋盤格參數
pattern_size = (6, 9)   # 內角點數
square_size = 0.02       # 每格 0.02m (2cm)

# === 建立棋盤格 3D 世界座標 (Z=0) ===
objp = np.zeros((pattern_size[0]*pattern_size[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:pattern_size[0],
                       0:pattern_size[1]].T.reshape(-1, 2)
objp *= square_size

# -----------------------------------------------------
# Step 1: OpenCV 標定 (對 realsense435calib/ 的 15 張)
# -----------------------------------------------------
calib_imgs = sorted(glob.glob(os.path.join(calib_dir, "*.png")))
if len(calib_imgs) < 10:
    raise RuntimeError("calib_images 太少，請至少放 10-15 張！")

objpoints = []
imgpoints = []

print("\n=== 開始 OpenCV 標定 ===")
for fname in calib_imgs:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    ret, corners = cv2.findChessboardCorners(gray, pattern_size, None)
    if ret:
        corners2 = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1),
            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                      30, 0.001)
        )
        objpoints.append(objp)
        imgpoints.append(corners2)
    else:
        print(f"[WARN] 找不到棋盤格: {fname}")

h, w = gray.shape[:2]
ret_rms, K_cv, dist_cv, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, (w, h), None, None
)

print("\n=== OpenCV 標定結果（方案 B）===")
print("RMS reprojection error =", ret_rms)
print("K_cv =\n", K_cv)
print("dist_cv =", dist_cv.ravel())

# -----------------------------------------------------
# 👉 新增：印出 OpenCV 的 fx, fy, cx, cy
# -----------------------------------------------------
fx_cv = K_cv[0, 0]
fy_cv = K_cv[1, 1]
cx_cv = K_cv[0, 2]
cy_cv = K_cv[1, 2]

print("\n--- OpenCV 內參矩陣元素 ---")
print("fx_cv =", fx_cv)
print("fy_cv =", fy_cv)
print("cx_cv =", cx_cv)
print("cy_cv =", cy_cv)

print("\n--- dist_cv 畸變係數 [k1, k2, p1, p2, k3] ---")
print(dist_cv.ravel())

# -----------------------------------------------------
# 👉 新增：方法 A（存成 npz 檔）
# -----------------------------------------------------
np.savez("opencv_intrinsics_1280x720.npz",
         K_cv=K_cv,
         dist_cv=dist_cv,
         fx_cv=fx_cv,
         fy_cv=fy_cv,
         cx_cv=cx_cv,
         cy_cv=cy_cv)

print("\n已將 OpenCV 內參儲存到 opencv_intrinsics_1280x720.npz")

# -----------------------------------------------------
# Step 2: 讀取 RealSense 官方內參
# -----------------------------------------------------
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
profile = pipeline.start(config)

color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
intr = color_stream.get_intrinsics()
pipeline.stop()

fx, fy = intr.fx, intr.fy
cx, cy = intr.ppx, intr.ppy
coeffs = intr.coeffs[:5]

K_rs = np.array([[fx, 0, cx],
                 [0, fy, cy],
                 [0, 0, 1]], dtype=np.float64)
dist_rs = np.array(coeffs, dtype=np.float64)

print("\n=== RealSense 工廠內參（方案 A）===")
print("K_rs =\n", K_rs)
print("dist_rs =", dist_rs)

# -----------------------------------------------------
# Step 3: 測試 5 張 test_images
# -----------------------------------------------------
test_imgs = sorted(glob.glob(os.path.join(test_dir, "*.png")))
errors_rs = []
errors_cv = []

print("\n=== 開始測試圖片對比實驗 ===")
for fname in test_imgs:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    ret, corners = cv2.findChessboardCorners(gray, pattern_size, None)
    if not ret:
        print(f"[WARN] 測試圖片找不到棋盤格: {fname}")
        continue

    corners2 = cv2.cornerSubPix(
        gray, corners, (11, 11), (-1, -1),
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    )

    # ---- RealSense 誤差 ----
    ok_rs, rvec_rs, tvec_rs = cv2.solvePnP(objp, corners2, K_rs, dist_rs)
    proj_rs, _ = cv2.projectPoints(objp, rvec_rs, tvec_rs, K_rs, dist_rs)
    err_rs = cv2.norm(corners2, proj_rs, cv2.NORM_L2) / len(proj_rs)
    errors_rs.append(err_rs)

    # ---- OpenCV 誤差 ----
    ok_cv, rvec_cv, tvec_cv = cv2.solvePnP(objp, corners2, K_cv, dist_cv)
    proj_cv, _ = cv2.projectPoints(objp, rvec_cv, tvec_cv, K_cv, dist_cv)
    err_cv = cv2.norm(corners2, proj_cv, cv2.NORM_L2) / len(proj_cv)
    errors_cv.append(err_cv)

    print(f"{os.path.basename(fname)}:")
    print(f"  RealSense reproj = {err_rs:.4f} px")
    print(f"  OpenCV    reproj = {err_cv:.4f} px")

    # ---- 視覺比較 undistort ----
    newK_rs, _ = cv2.getOptimalNewCameraMatrix(K_rs, dist_rs, (w, h), 1)
    newK_cv, _ = cv2.getOptimalNewCameraMatrix(K_cv, dist_cv, (w, h), 1)

    undist_rs = cv2.undistort(img, K_rs, dist_rs, None, newK_rs)
    undist_cv = cv2.undistort(img, K_cv, dist_cv, None, newK_cv)

    combined = np.hstack([
        cv2.resize(img, (640, 360)),
        cv2.resize(undist_rs, (640, 360)),
        cv2.resize(undist_cv, (640, 360)),
    ])

    out_name = os.path.join(undist_out_dir, "cmp_" + os.path.basename(fname))
    cv2.imwrite(out_name, combined)

# -----------------------------------------------------
# Step 4: 總平均結果
# -----------------------------------------------------
print("\n=== Summary ===")
print("Avg RealSense reprojection:", np.mean(errors_rs))
print("Avg OpenCV reprojection   :", np.mean(errors_cv))
print("\n比較圖已輸出至 undist_results/")
