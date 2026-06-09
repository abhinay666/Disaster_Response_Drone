r"""
=============================================================
  DISASTER RELIEF DRONE -- Phase 1: First Autonomous Flight
  Connects to Mission Planner SITL on secondary TCP port
=============================================================

HOW TO RUN:
  1. Make sure Mission Planner SITL is running (Simulation > Multirotor)
  2. Open PowerShell in this folder and run:
     & "C:\Users\Dell\AppData\Local\Programs\Python\Python310\python.exe" flight_test.py

  NOTE: Mission Planner's SITL uses port 5760.
        We connect to port 5762 (SITL's secondary output) so both
        Mission Planner AND this script can talk to the same drone.
"""

from dronekit import connect, VehicleMode, LocationGlobalRelative
import time
import sys

# ─── CONNECTION ───────────────────────────────────────────────
# Mission Planner SITL exposes multiple ports:
#   5760 -> Mission Planner is connected here (don't use this)
#   5762 -> Secondary TCP output -- WE connect here
CONNECTION_STRING = 'tcp:127.0.0.1:5762'

print(f"[1/5] Connecting to vehicle on {CONNECTION_STRING}...")
try:
    vehicle = connect(CONNECTION_STRING, wait_ready=True, timeout=60)
except Exception as e:
    print(f"[FAIL] Connection FAILED: {e}")
    print("\n[TIP] Make sure Mission Planner's SITL is running!")
    print("   In Mission Planner: Simulation > Multirotor")
    print("   Or try connecting to port 5763 instead of 5762")
    sys.exit(1)

print("[OK] Connected!")
print(f"   GPS: {vehicle.gps_0}")
print(f"   Battery: {vehicle.battery}")
print(f"   Mode: {vehicle.mode.name}")
print(f"   Armed: {vehicle.armed}")


# ─── ARM AND TAKEOFF ─────────────────────────────────────────
def arm_and_takeoff(target_altitude):
    """Arms vehicle and flies to target_altitude (meters)."""

    print(f"\n[2/5] Waiting for vehicle to be armable...")
    while not vehicle.is_armable:
        time.sleep(1)
    print("[OK] Vehicle is armable!")

    print(f"\n[3/5] Arming and taking off to {target_altitude}m...")
    vehicle.mode = VehicleMode("GUIDED")
    vehicle.armed = True

    while not vehicle.armed:
        print("   ... Waiting for arming...")
        time.sleep(1)
    print("[OK] ARMED!")

    vehicle.simple_takeoff(target_altitude)

    # Wait until we reach target altitude
    while True:
        current_alt = vehicle.location.global_relative_frame.alt
        print(f"   [UP] Altitude: {current_alt:.1f}m / {target_altitude}m")
        if current_alt >= target_altitude * 0.95:
            print("[OK] Reached target altitude!")
            break
        time.sleep(1)


# ─── MAIN FLIGHT ─────────────────────────────────────────────
arm_and_takeoff(10)

# Fly to waypoint (Hyderabad area coordinates)
print(f"\n[4/5] Flying to target waypoint...")
target = LocationGlobalRelative(17.3955, 78.373972, 10)
vehicle.simple_goto(target)

# Let the drone fly for 15 seconds
for i in range(15):
    loc = vehicle.location.global_relative_frame
    print(f"   [POS] lat={loc.lat:.6f}, lon={loc.lon:.6f}, alt={loc.alt:.1f}m")
    time.sleep(1)

# Return to Launch
print(f"\n[5/5] Returning to launch point (RTL)...")
vehicle.mode = VehicleMode("RTL")

# Wait for RTL to bring the drone down
while vehicle.armed:
    loc = vehicle.location.global_relative_frame
    print(f"   [RTL] Returning... alt={loc.alt:.1f}m")
    time.sleep(2)

print("\n=== MISSION COMPLETE! Drone has landed. ===")
vehicle.close()
print("Connection closed.")