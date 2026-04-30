"""
Task 1: GPS Journey Analysis
- Read GPS data from Google Maps screen recording (or CSV)
- Plot: speed vs time, time-to-10km vs time, sliding window distance,
         instantaneous acceleration, instantaneous jerk
- Error analysis: distance integration error, speed RMSE

HOW TO GET YOUR DATA:
  Option A (recommended): Export Google Maps Timeline as KML/GPX, parse lat/lon/time
  Option B: Manually note speed from screen recording every ~5 seconds
  Option C: Use this script's synthetic demo data as a template

This script works with a CSV file: time_s, lat, lon, speed_kmh
(speed_kmh is from screen recording; lat/lon used to compute derived speed)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.signal import savgol_filter
import os

# ─────────────────────────────────────────────
# 0. CONFIG
# ─────────────────────────────────────────────
DATA_FILE = "journey_data.csv"   # ← replace with your CSV
WINDOW_MIN = 2                   # sliding window size in minutes
OUTPUT_DIR = "task1_plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 120,
    "font.family": "DejaVu Sans",
    "axes.grid": True,
    "grid.alpha": 0.35,
})


# ─────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────
def haversine_m(lat1, lon1, lat2, lon2):
    """Haversine distance between two GPS points in metres."""
    R = 6_371_000
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlambda/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))


def generate_synthetic_data(duration_min=35, hz=0.2):
    """
    Synthetic urban journey (~12 km, 35 min).
    Replace this with your real GPS CSV if available.
    """
    np.random.seed(42)
    dt = 1 / hz                        # seconds between samples
    n  = int(duration_min * 60 * hz)
    t  = np.arange(n) / hz             # seconds

    # Build a realistic urban speed profile (km/h)
    speed = np.zeros(n)
    segments = [
        (0,   60,  0,  30),    # accelerate from stop
        (60,  300, 30, 45),    # city road
        (300, 360, 45, 0),     # red light
        (360, 420, 0,  35),    # restart
        (420, 600, 35, 60),    # highway on-ramp
        (600, 900, 60, 70),    # highway cruise
        (900, 960, 70, 50),    # traffic
        (960, 1100,50, 65),    # cruise
        (1100,1200,65, 0),     # slow down
        (1200,1260,0,  25),    # city again
        (1260,1500,25, 40),    # mixed
        (1500,1560,40, 0),     # red light
        (1560,1650,0,  30),    # restart
        (1650,1800,30, 0),     # end
        (1800,2100,0,  0),     # parked
    ]
    for s0, s1, v0, v1 in segments:
        i0, i1 = int(s0*hz), int(s1*hz)
        i1 = min(i1, n)
        speed[i0:i1] = np.linspace(v0, v1, i1 - i0)
    # Add Gaussian noise
    speed += np.random.normal(0, 1.5, n)
    speed = np.clip(speed, 0, 120)

    # Smooth for GPS-derived speed (with more noise)
    speed_gps = savgol_filter(speed, 11, 2) + np.random.normal(0, 2, n)
    speed_gps = np.clip(speed_gps, 0, 120)

    # Fake lat/lon (straight road approximation, fine for demo)
    dist_m = np.cumsum(speed_gps / 3.6 * dt)
    lat = 18.5204 + dist_m / 111_320
    lon = np.full(n, 73.8567)

    df = pd.DataFrame({
        "time_s":    t,
        "lat":       lat,
        "lon":       lon,
        "speed_kmh": speed,          # from screen recording
        "speed_gps": speed_gps,      # computed from GPS
    })
    return df


def load_data():
    if os.path.exists(DATA_FILE):
        df = pd.read_csv(DATA_FILE)
        print(f"[Data] Loaded {len(df)} rows from {DATA_FILE}")
        # Compute GPS speed if not present
        if "speed_gps" not in df.columns:
            dists = [0]
            for i in range(1, len(df)):
                dists.append(haversine_m(df.lat[i-1], df.lon[i-1], df.lat[i], df.lon[i]))
            df["dist_step_m"] = dists
            dt = np.diff(df.time_s.values, prepend=df.time_s.values[0])
            dt[dt == 0] = 1e-6
            df["speed_gps"] = df["dist_step_m"] / dt * 3.6   # km/h
            df["speed_gps"] = savgol_filter(df["speed_gps"], 11, 2)
    else:
        print("[Data] No CSV found — using synthetic data (demo mode)")
        df = generate_synthetic_data()
    return df


# ─────────────────────────────────────────────
# 2. DERIVED QUANTITIES
# ─────────────────────────────────────────────
def compute_kinematics(df):
    """Add distance, accel, jerk columns."""
    dt_arr = np.diff(df.time_s.values, prepend=df.time_s.values[0])
    dt_arr[dt_arr == 0] = 1e-6

    v_ms = df.speed_gps.values / 3.6               # m/s
    df["dist_step_m"] = v_ms * dt_arr              # incremental distance
    df["dist_cum_m"]  = df["dist_step_m"].cumsum() # cumulative distance

    # Acceleration (m/s²) — savgol for noise
    df["accel_ms2"] = np.gradient(v_ms, df.time_s.values)
    df["accel_ms2"] = savgol_filter(df["accel_ms2"], 15, 3)

    # Jerk (m/s³)
    df["jerk_ms3"] = np.gradient(df["accel_ms2"].values, df.time_s.values)
    df["jerk_ms3"]  = savgol_filter(df["jerk_ms3"], 15, 3)

    # Time-to-10km: 10000 / current_speed (m/s) → seconds (∞ when stopped)
    with np.errstate(divide='ignore', invalid='ignore'):
        df["time_to_10km_s"] = np.where(v_ms > 0.5, 10_000 / v_ms, np.nan)

    return df


def sliding_window_distance(df, window_min=2):
    """
    For each centre timestamp t_c (every minute from 1 min onward),
    compute distance covered in [t_c - window_min/2, t_c + window_min/2].
    Returns DataFrame with columns: centre_min, dist_m
    """
    t   = df.time_s.values
    dist_step = df.dist_step_m.values
    total_min = t[-1] / 60
    window_s  = window_min * 60
    centres   = np.arange(1, int(total_min) + 1)   # 1, 2, 3, ... min marks

    rows = []
    for c in centres:
        tc = c * 60
        mask = (t >= tc - window_s/2) & (t < tc + window_s/2)
        rows.append({"centre_min": c, "dist_m": dist_step[mask].sum()})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# 3. ERROR ANALYSIS
# ─────────────────────────────────────────────
def error_analysis(df, window_df):
    # c2: total distance from sliding window vs GPS
    total_gps_km = df["dist_cum_m"].iloc[-1] / 1000
    # Trapezoidal sum of window distances (each window = 2 min, step = 1 min → overlap)
    # True: sum of all steps / 1 (each centre covers 2 min, step 1 min → divide by 2)
    total_window_m = window_df["dist_m"].sum() / 2   # de-duplicate overlap
    total_window_km = total_window_m / 1000
    pct_error_dist = abs(total_window_km - total_gps_km) / total_gps_km * 100

    # c3: speed error between screen-recording speed and GPS-derived speed
    v_screen = df["speed_kmh"].values
    v_gps    = df["speed_gps"].values
    abs_err  = np.abs(v_screen - v_gps)
    mean_err = abs_err.mean()
    rmse     = np.sqrt(np.mean((v_screen - v_gps)**2))

    print("\n" + "═"*55)
    print("  ERROR ANALYSIS SUMMARY")
    print("═"*55)
    print(f"  GPS cumulative distance      : {total_gps_km:.3f} km")
    print(f"  Window-integration distance  : {total_window_km:.3f} km")
    print(f"  Percentage error (distance)  : {pct_error_dist:.2f} %")
    print(f"  Mean absolute speed error    : {mean_err:.2f} km/h")
    print(f"  RMSE (speed)                 : {rmse:.2f} km/h")
    print("═"*55)
    return pct_error_dist, mean_err, rmse


# ─────────────────────────────────────────────
# 4. PLOTTING
# ─────────────────────────────────────────────
def plot_speed_vs_time(df):
    fig, ax = plt.subplots(figsize=(14, 5))
    t_min = df.time_s / 60
    ax.plot(t_min, df.speed_kmh,  label="Screen recording (displayed speed)", lw=1.5, color="#1f77b4", alpha=0.8)
    ax.plot(t_min, df.speed_gps,  label="GPS-derived speed",                  lw=1.5, color="#ff7f0e", alpha=0.8, ls="--")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Speed (km/h)")
    ax.set_title("Task 1a — Instantaneous Speed vs Time")
    ax.legend()
    ax.set_xlim(0, t_min.max())
    ax.set_ylim(0)
    plt.tight_layout()
    path = f"{OUTPUT_DIR}/1a_speed_vs_time.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"[Saved] {path}")


def plot_time_to_10km(df):
    fig, ax = plt.subplots(figsize=(14, 5))
    t_min = df.time_s / 60
    tt10  = df.time_to_10km_s / 60   # convert to minutes
    ax.plot(t_min, tt10, color="#2ca02c", lw=1.5)
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Time to travel 10 km at current speed (min)")
    ax.set_title("Task 1b — Instantaneous Time-to-10km vs Time")
    ax.set_ylim(0, min(120, np.nanpercentile(tt10, 98)))
    ax.set_xlim(0, t_min.max())
    plt.tight_layout()
    path = f"{OUTPUT_DIR}/1b_time_to_10km.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"[Saved] {path}")


def plot_sliding_window(df, window_df):
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=False)

    # c1: bar chart of distance per 2-min window
    ax = axes[0]
    ax.bar(window_df.centre_min, window_df.dist_m / 1000, width=0.8, color="#9467bd", alpha=0.8, edgecolor="white")
    ax.set_xlabel("Time mark (min)  [centre of 2-min sliding window]")
    ax.set_ylabel("Distance covered in 2 min (km)")
    ax.set_title("Task 1c1 — Distance Covered Every 2-Minute Sliding Window")
    ax.set_xlim(0)

    # c2: cumulative comparison
    ax2 = axes[1]
    t_min = df.time_s / 60
    ax2.plot(t_min, df.dist_cum_m / 1000, label="GPS cumulative distance", color="#d62728", lw=2)
    # Reconstruct cumulative from window
    cum_win = np.cumsum(window_df.dist_m.values) / 2 / 1000
    ax2.plot(window_df.centre_min, cum_win, label="Window-integration cumulative", color="#bcbd22", lw=2, ls="--", marker="o", ms=4)
    ax2.set_xlabel("Time (min)")
    ax2.set_ylabel("Cumulative Distance (km)")
    ax2.set_title("Task 1c2 — Cumulative Distance: GPS vs Window Integration")
    ax2.legend()

    plt.tight_layout()
    path = f"{OUTPUT_DIR}/1c_sliding_window_distance.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"[Saved] {path}")


def plot_speed_comparison(df, mean_err, rmse):
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    t_min = df.time_s / 60
    ax = axes[0]
    ax.plot(t_min, df.speed_kmh, label="Screen recording", lw=1.5, color="#1f77b4")
    ax.plot(t_min, df.speed_gps, label="GPS-derived",      lw=1.5, color="#ff7f0e", ls="--")
    ax.set_ylabel("Speed (km/h)")
    ax.set_title(f"Task 1c3 — Speed Comparison  |  Mean Abs Error: {mean_err:.2f} km/h  |  RMSE: {rmse:.2f} km/h")
    ax.legend()

    ax2 = axes[1]
    err = df.speed_kmh.values - df.speed_gps.values
    ax2.fill_between(t_min, err, 0, where=err >= 0, color="#2ca02c", alpha=0.6, label="Screen > GPS")
    ax2.fill_between(t_min, err, 0, where=err < 0,  color="#d62728", alpha=0.6, label="GPS > Screen")
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_xlabel("Time (min)")
    ax2.set_ylabel("Speed Error (km/h)")
    ax2.set_title("Absolute Error: Screen Recording − GPS Derived")
    ax2.legend()

    plt.tight_layout()
    path = f"{OUTPUT_DIR}/1c3_speed_error.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"[Saved] {path}")


def plot_acceleration(df):
    fig, ax = plt.subplots(figsize=(14, 5))
    t_min = df.time_s / 60
    ax.plot(t_min, df.accel_ms2, color="#8c564b", lw=1.5)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Acceleration (m/s²)")
    ax.set_title("Task 1d — Instantaneous Acceleration vs Time")
    ax.set_xlim(0, t_min.max())
    plt.tight_layout()
    path = f"{OUTPUT_DIR}/1d_acceleration.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"[Saved] {path}")


def plot_jerk(df):
    fig, ax = plt.subplots(figsize=(14, 5))
    t_min = df.time_s / 60
    ax.plot(t_min, df.jerk_ms3, color="#e377c2", lw=1.5)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Jerk (m/s³)")
    ax.set_title("Task 1e — Instantaneous Jerk vs Time")
    ax.set_xlim(0, t_min.max())
    plt.tight_layout()
    path = f"{OUTPUT_DIR}/1e_jerk.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"[Saved] {path}")


def plot_summary_dashboard(df, window_df, pct_err, mean_err, rmse):
    fig = plt.figure(figsize=(18, 14))
    gs  = gridspec.GridSpec(4, 2, figure=fig, hspace=0.45, wspace=0.3)
    t   = df.time_s / 60

    # Speed
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(t, df.speed_kmh, label="Screen recording", lw=1.5)
    ax1.plot(t, df.speed_gps, label="GPS-derived", lw=1.5, ls="--")
    ax1.set(xlabel="Time (min)", ylabel="Speed (km/h)", title="(a) Speed vs Time")
    ax1.legend(fontsize=9)

    # Time to 10km
    ax2 = fig.add_subplot(gs[1, 0])
    tt10 = df.time_to_10km_s / 60
    ax2.plot(t, tt10, color="green", lw=1.5)
    ax2.set(xlabel="Time (min)", ylabel="Min to travel 10km",
            title="(b) Time-to-10km", ylim=(0, min(120, np.nanpercentile(tt10, 98))))

    # Window distances
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.bar(window_df.centre_min, window_df.dist_m/1000, width=0.8, color="purple", alpha=0.7)
    ax3.set(xlabel="Time mark (min)", ylabel="Distance (km)", title="(c1) Sliding Window Distance")

    # Cumulative distance
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.plot(t, df.dist_cum_m/1000, label="GPS", color="red", lw=2)
    cum_w = np.cumsum(window_df.dist_m.values)/2/1000
    ax4.plot(window_df.centre_min, cum_w, label="Window", color="gold", lw=2, ls="--")
    ax4.set(xlabel="Time (min)", ylabel="Cumulative km",
            title=f"(c2) Cumulative Distance | Err: {pct_err:.2f}%")
    ax4.legend(fontsize=9)

    # Speed error
    ax5 = fig.add_subplot(gs[2, 1])
    err = df.speed_kmh.values - df.speed_gps.values
    ax5.fill_between(t, err, 0, where=err>=0, color="green", alpha=0.6)
    ax5.fill_between(t, err, 0, where=err<0,  color="red",   alpha=0.6)
    ax5.axhline(0, color="k", lw=0.8)
    ax5.set(xlabel="Time (min)", ylabel="Error (km/h)",
            title=f"(c3) Speed Error | RMSE: {rmse:.2f} km/h | Mean: {mean_err:.2f} km/h")

    # Acceleration
    ax6 = fig.add_subplot(gs[3, 0])
    ax6.plot(t, df.accel_ms2, color="#8c564b", lw=1.5)
    ax6.axhline(0, color="k", lw=0.8)
    ax6.set(xlabel="Time (min)", ylabel="Accel (m/s²)", title="(d) Acceleration vs Time")

    # Jerk
    ax7 = fig.add_subplot(gs[3, 1])
    ax7.plot(t, df.jerk_ms3, color="#e377c2", lw=1.5)
    ax7.axhline(0, color="k", lw=0.8)
    ax7.set(xlabel="Time (min)", ylabel="Jerk (m/s³)", title="(e) Jerk vs Time")

    fig.suptitle("Task 1 — GPS Journey Analysis Dashboard", fontsize=16, fontweight="bold", y=0.98)
    path = f"{OUTPUT_DIR}/1_dashboard.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("TASK 1: GPS Journey Analysis")
    print("=" * 60)

    df = load_data()
    df = compute_kinematics(df)
    window_df = sliding_window_distance(df, WINDOW_MIN)

    pct_err, mean_err, rmse = error_analysis(df, window_df)

    print("\nGenerating plots...")
    plot_speed_vs_time(df)
    plot_time_to_10km(df)
    plot_sliding_window(df, window_df)
    plot_speed_comparison(df, mean_err, rmse)
    plot_acceleration(df)
    plot_jerk(df)
    plot_summary_dashboard(df, window_df, pct_err, mean_err, rmse)

    print(f"\n[Done] All plots saved in: ./{OUTPUT_DIR}/")
    print("\nTo use YOUR data:")
    print("  1. Create journey_data.csv with columns: time_s, lat, lon, speed_kmh")
    print("  2. Set DATA_FILE = 'journey_data.csv' at the top of this script")
    print("  3. Re-run: python task1_journey_analysis.py")
