# TODO: Save entry and exit region, maybe in json
# TODO: Load entry and exit regions from saved file

# Imports
import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

# -------------------------------
# Global state and configurations
# -------------------------------

drawing_mode = None             # Current drawing mode ('entry' or 'exit')
entry_points = []               # Polygon points for entry region
exit_points = []                # Polygon points for exit region
object_states = {}              # Tracks object IDs, last position, and entry/exit status
entry_counter = 0               # Total people that entered
exit_counter = 0                # Total people that exited

# -------------------------------
# Helper: Handle mouse clicks to draw regions
# -------------------------------
def draw_point(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        if drawing_mode == 'entry':
            entry_points.append((x, y))
        elif drawing_mode == 'exit':
            exit_points.append((x, y))

# -------------------------------
# Check if a point is inside a polygon (entry or exit region)
# -------------------------------
def is_inside(point, polygon):
    if len(polygon) < 3:
        return False
    return cv2.pointPolygonTest(np.array(polygon, dtype=np.int32), point, False) >= 0

# -------------------------------
# Main function: detection, classification, and status labeling
# -------------------------------
def detect_and_classify(frame):
    # Run YOLO tracking model
    result = model.track(frame, verbose=False, persist=True, tracker='bytetrack.yaml', conf=0.2)[0]

    for box in result.boxes:
        cls_id = int(box.cls.item())
        label = model.names[cls_id]

        if label not in allowed_labels:
            continue 

        # Get bounding box and center point of object
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        center = ((x1 + x2) // 2, (y1 + y2) // 2)

        # Use track_id to uniquely identify objects
        track_id = int(box.id.item()) if box.id is not None else None
        if track_id is None:
            continue

        # Get previous center point
        prev_state = object_states.get(track_id, {}).get("prev")
        object_states.setdefault(track_id, {})["prev"] = center

        # Check for entry/exit transitions
        if prev_state is not None:
            if not is_inside(prev_state, entry_points) and is_inside(center, entry_points):
                if not object_states[track_id].get("entered"):
                    object_states[track_id]["status"] = "in"
                    object_states[track_id]["entered"] = True
                    global entry_counter
                    entry_counter += 1
                    print(f"Object {track_id} ENTERED entry region")

            if not is_inside(prev_state, exit_points) and is_inside(center, exit_points):
                if not object_states[track_id].get("exited"):
                    object_states[track_id]["status"] = "out"
                    object_states[track_id]["exited"] = True
                    global exit_counter
                    exit_counter += 1
                    print(f"Object {track_id} EXITED via exit region")

        # Skip gender classification for non-persons
        if label != 'person':
            continue

        # Crop detected person region from frame
        cropped_obj = frame[y1:y2, x1:x2]

        # Convert cropped region to PIL Image and preprocess
        cropped_pil = Image.fromarray(cv2.cvtColor(cropped_obj, cv2.COLOR_BGR2RGB))
        input_tensor = transform(cropped_pil).unsqueeze(0).to(device)

        # Predict gender
        with torch.no_grad():
            output = classifier(input_tensor)
            pred_class = output.argmax(dim=1).item()
        label = 'female' if pred_class == 0 else 'male'

        # Display status label "in" / "out" below object
        status = object_states.get(track_id, {}).get("status")
        if status:
            cv2.putText(frame, status, (x1, y2 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        # Draw bounding box and gender label
        color = (0, 255, 0) if label == 'male' else (255, 0, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{label}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        
        current_count = len(object_states)
        text_lines = [
            f"Entered: {entry_counter}",
            f"Exited: {exit_counter}",
            "Press \'E\' to start drawing \'Entry\' region",
            "Press \'X\' to start drawing \'Exit\' region",
            "Press \'Enter\' to confirm"
        ]

        # Calculate dynamic height for box
        box_width = 500
        box_height = 25 * len(text_lines) + 10
        cv2.rectangle(frame, (10, 10), (10 + box_width, 10 + box_height), (255, 255, 255), -1)

        # Draw each line of text
        for i, line in enumerate(text_lines):
            y = 35 + i * 25
            cv2.putText(frame, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    return frame

# -------------------------------
# Load models and configurations
# -------------------------------
model = YOLO('yolov8s.pt')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Gender classification model (e.g., fine-tuned ResNet)
classifier = torch.load('finetuned_resnet_model.pt', weights_only=False, map_location=device)

# Only detect persons and cars
allowed_labels = ['person', 'car']
model_labels = model.names

# Transform input image for gender classification
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],  # Mean for ImageNet
                         [0.229, 0.224, 0.225])  # Std for ImageNet
])

# -------------------------------
# Main video loop
# -------------------------------
cv2.namedWindow('Video Feed', cv2.WINDOW_NORMAL)
cv2.setMouseCallback('Video Feed', draw_point)
cv2.resizeWindow('Video Feed', 1280, 720)
cap = cv2.VideoCapture('Footage2.mp4')

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break  # End of video

    # Detect objects, classify gender, and label status
    frame = detect_and_classify(frame)

    # Prepare overlay for filled regions
    overlay = frame.copy()

    # Draw ENTRY region with filled polygon and label
    if len(entry_points) >= 3:
        entry_np = np.array([entry_points], dtype=np.int32)
        cv2.fillPoly(overlay, entry_np, color=(0, 255, 100))  # Greenish fill
        cx = int(sum(p[0] for p in entry_points) / len(entry_points))
        cy = int(sum(p[1] for p in entry_points) / len(entry_points))
        cv2.putText(overlay, "ENTRY", (cx - 30, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Draw EXIT region with filled polygon and label
    if len(exit_points) >= 3:
        exit_np = np.array([exit_points], dtype=np.int32)
        cv2.fillPoly(overlay, exit_np, color=(0, 100, 255))  # Bluish fill
        cx = int(sum(p[0] for p in exit_points) / len(exit_points))
        cy = int(sum(p[1] for p in exit_points) / len(exit_points))
        cv2.putText(overlay, "EXIT", (cx - 30, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Blend overlay with frame for transparency
    alpha = 0.3
    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

    # Draw entry region points and lines
    for p in entry_points:
        cv2.circle(frame, p, 5, (0, 255, 0), -1)
    if len(entry_points) > 1:
        for i in range(len(entry_points) - 1):
            cv2.line(frame, entry_points[i], entry_points[i + 1], (0, 255, 0), 2)
        if len(entry_points) > 2:
            cv2.line(frame, entry_points[-1], entry_points[0], (0, 255, 0), 2)

    # Draw exit region points and lines
    for p in exit_points:
        cv2.circle(frame, p, 5, (0, 0, 255), -1)
    if len(exit_points) > 1:
        for i in range(len(exit_points) - 1):
            cv2.line(frame, exit_points[i], exit_points[i + 1], (0, 0, 255), 2)
        if len(exit_points) > 2:
            cv2.line(frame, exit_points[-1], exit_points[0], (0, 0, 255), 2)

    # Show which region is being drawn
    if drawing_mode:
        cv2.putText(frame, f"Drawing: {drawing_mode.upper()} (press 'c' to cancel)",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)

    # Show frame
    cv2.imshow('Video Feed', frame)

    # Key press handling
    key = cv2.waitKey(1) & 0xFF
    # 'e' to start drawing entry region
    if key == ord('e'):
        drawing_mode = 'entry'
        print('Drawing entry region.')
    # 'x' to start drawing exit region
    if key == ord('x'):
        drawing_mode = 'exit'
        print('Drawing exit region.')
    # 'c' to cancel current drawing
    if key == ord('c'):
        if drawing_mode == 'entry':
            entry_points = []
            print('Entry region canceled.')
        if drawing_mode == 'exit':
            exit_points = []
            print('Exit region canceled.')
        drawing_mode = None
    # 'Enter' to confirm drawing
    if key == 13:
        if drawing_mode:
            drawing_mode = None
            print("Drawing completed.")
    # 'q' to quit
    if key == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()

# Show final regions in console
print('Final entry points:', entry_points)
print('Final exit points:', exit_points)
