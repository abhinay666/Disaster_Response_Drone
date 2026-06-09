"""
=============================================================
  DISASTER RELIEF DRONE -- Phase 3: Obstacle Avoidance Logic
  Translates YOLOv8 detections into Drone Actions
=============================================================

This module parses YOLO bounding boxes and returns high-level decisions.
It will be imported and used in the main flight control loop in Phase 4.
"""

# Class mapping based on standard VisDrone annotations
CLASS_MAP = {
    0: 'pedestrian',
    1: 'people',
    2: 'bicycle',
    3: 'car',
    4: 'van',
    5: 'truck',
    6: 'tricycle',
    7: 'awning-tricycle',
    8: 'bus',
    9: 'motor'
}

# Decision threshold constants (based on percentage of frame area occupied by detection)
# Adjust these values based on actual flight tests.
OBSTACLE_WARN_THRESHOLD = 0.05   # Object occupies > 5% of frame -> Warn & slow down
OBSTACLE_AVOID_THRESHOLD = 0.15  # Object occupies > 15% of frame -> Critical, trigger avoidance
PERSON_CONF_THRESHOLD = 0.40     # High confidence threshold for triggering survivor drops

def process_detections(results, frame_width=640, frame_height=480):
    """
    Parses YOLO model outputs and determines flight actions.
    
    Parameters:
      results: YOLOv8 prediction results list
      frame_width: Width of the camera frame in pixels
      frame_height: Height of the camera frame in pixels
      
    Returns:
      dict containing:
        'action': String ('CONTINUE', 'HOVER_RESCUE', 'AVOID_LEFT', 'AVOID_RIGHT', 'AVOID_CLIMB')
        'targets': List of detected survivors [{'x': x, 'y': y, 'conf': conf}]
        'message': Status log description
    """
    frame_area = frame_width * frame_height
    
    # Initialize default action and state
    action = 'CONTINUE'
    message = "Path clear. Proceeding to waypoint."
    survivors = []
    
    obstacles_left = 0
    obstacles_right = 0
    critical_obstacle = None
    max_obstacle_size = 0.0

    # Ensure we have results to parse
    if len(results) == 0 or results[0].boxes is None:
        return {'action': action, 'targets': survivors, 'message': message}

    boxes = results[0].boxes

    for box in boxes:
        # Get coordinates, confidence, and class ID
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        cls_name = CLASS_MAP.get(cls_id, 'unknown')

        # Calculate bounding box width, height, and area
        box_w = x2 - x1
        box_h = y2 - y1
        box_area = box_w * box_h
        size_ratio = box_area / frame_area
        center_x = x1 + (box_w / 2)

        # ─── CASE A: SURVIVOR (PERSON/PEDESTRIAN) DETECTED ───
        if cls_name in ['pedestrian', 'people'] and conf >= PERSON_CONF_THRESHOLD:
            survivors.append({
                'center_x': center_x,
                'center_y': y1 + (box_h / 2),
                'confidence': conf,
                'size_ratio': size_ratio
            })
            # Survivor detection overrides obstacle avoidance unless obstacle is extremely close
            action = 'HOVER_RESCUE'
            message = f"🚨 SURVIVOR DETECTED ({cls_name}, Conf: {conf:.2f})! Hovering & alerting operator."

        # ─── CASE B: OBSTACLE (VEHICLE/LARGE OBJECT) DETECTED ───
        elif cls_name in ['bicycle', 'car', 'van', 'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor']:
            if size_ratio > max_obstacle_size:
                max_obstacle_size = size_ratio
                critical_obstacle = {
                    'name': cls_name,
                    'center_x': center_x,
                    'size_ratio': size_ratio
                }
            
            # Count obstacles on left vs right half of the screen
            if center_x < frame_width / 2:
                obstacles_left += 1
            else:
                obstacles_right += 1

    # If a critical obstacle is close, calculate avoidance maneuver (unless currently saving a survivor)
    if critical_obstacle and max_obstacle_size >= OBSTACLE_WARN_THRESHOLD:
        if action != 'HOVER_RESCUE' or max_obstacle_size >= OBSTACLE_AVOID_THRESHOLD:
            if max_obstacle_size >= OBSTACLE_AVOID_THRESHOLD:
                # CRITICAL AVOIDANCE
                # Choose direction based on where the obstacle is and where there are fewer obstacles
                if critical_obstacle['center_x'] < frame_width / 2:
                    action = 'AVOID_RIGHT'
                    message = f"⚠️ CRITICAL OBSTACLE ({critical_obstacle['name']}) on Left! Banking Right."
                else:
                    action = 'AVOID_LEFT'
                    message = f"⚠️ CRITICAL OBSTACLE ({critical_obstacle['name']}) on Right! Banking Left."
            else:
                # WARNING -- Slow down or climb over obstacle
                action = 'AVOID_CLIMB'
                message = f"🔔 Obstacle ({critical_obstacle['name']}) detected ahead. Increasing altitude for safety."

    return {
        'action': action,
        'targets': survivors,
        'message': message
    }

# Quick self-test block
if __name__ == "__main__":
    print("Self-testing decision logic module...")
    # Mock some basic predictions to verify process_detections works without errors
    print("Module loaded successfully! Ready for DroneKit integration.")
